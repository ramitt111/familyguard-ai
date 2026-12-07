import os
import base64
import hashlib
import math
from firebase_transport import Firebase, load_config
import threading
import time
import json
import sqlite3
from pathlib import Path
from collections import deque
from datetime import datetime

import cv2
import numpy as np
from fastapi import FastAPI, File, Header, HTTPException, UploadFile, Body, Form
from fastapi.responses import HTMLResponse, Response, StreamingResponse
import csv
import io
import re

app = FastAPI(title='FamilyGuard AI')
# AI inference runs on the Raspberry Pi. This PC server only receives results.
inference_lock = threading.Lock()
DB_PATH = Path(__file__).with_name('familyguard_faces.sqlite3')
DASHBOARD = Path(__file__).with_name('dashboard.html').read_text(encoding='utf-8')
SIMILARITY_THRESHOLD = float(os.getenv('FAMILYGUARD_MATCH_THRESHOLD', '0.45'))
MIN_SAMPLES = 5
MAX_SAMPLES = 20

def db_connect():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.execute('CREATE TABLE IF NOT EXISTS profiles (name TEXT PRIMARY KEY, samples TEXT NOT NULL)')
    conn.execute('CREATE TABLE IF NOT EXISTS activity (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, kind TEXT, person TEXT, detail TEXT)')
    conn.execute('CREATE TABLE IF NOT EXISTS schedules (person TEXT PRIMARY KEY, return_time TEXT NOT NULL, enabled INTEGER NOT NULL DEFAULT 1)')
    conn.execute('CREATE TABLE IF NOT EXISTS weekly_rules (id INTEGER PRIMARY KEY AUTOINCREMENT, person TEXT NOT NULL, label TEXT NOT NULL, days TEXT NOT NULL, start_time TEXT NOT NULL, end_time TEXT NOT NULL, enabled INTEGER NOT NULL DEFAULT 1)')
    conn.execute('CREATE TABLE IF NOT EXISTS rule_alerts (rule_id INTEGER NOT NULL, local_day TEXT NOT NULL, PRIMARY KEY(rule_id,local_day))')
    return conn

with db_connect() as conn:
    conn.commit()

def load_profiles():
    with db_connect() as conn:
        return {name: [np.array(v, dtype=np.float32).reshape(1, -1) for v in json.loads(samples)]
                for name, samples in conn.execute('SELECT name, samples FROM profiles')}

profiles = load_profiles()
pending = {}  # temporary enrollment samples; never written until confirmation
raw_latest_frame = None
frame_sequence = 0
last_seen = {}
last_logged = {}
last_unknown_alert = 0
last_schedule_alert = {}
unknown_streak = 0
rule_streaks = {}
unknown_enabled = True


lock = threading.Lock()
latest_frame = None
frame_received_at = None
frame_timestamp = None
latest_result = {'faces_detected': 0, 'timestamp': None, 'received_at': None, 'inference_ms': 0, 'confidence': [], 'people': []}
events = deque(maxlen=20)




@app.get('/', response_class=HTMLResponse)
def dashboard():
    return HTMLResponse(DASHBOARD)


@app.get('/health')
def health():
    return {'status': 'online', 'service': 'FamilyGuard AI'}


def process_detection(people, scores, inference_ms):
    """Process authenticated Firebase recognition data with the original alert logic."""
    now = datetime.now().astimezone()
    result = {'faces_detected': len(people), 'timestamp': now.isoformat(timespec='seconds'),
              'received_at': time.time(), 'inference_ms': round(float(inference_ms), 1),
              'confidence': scores, 'people': people}
    global latest_result
    with lock:
        latest_result = result
        if people:
            names = ', '.join(str(p.get('name', 'Unknown')) for p in people)
            if not events or events[0].get('message') != names or time.time() - events[0].get('at', 0) > 30:
                events.appendleft({'timestamp': result['timestamp'], 'message': names, 'at': time.time()})
    global last_unknown_alert, unknown_streak
    with lock:
        recognized = {p.get('name') for p in people if p.get('name') != 'Unknown'}
        has_unknown = any(p.get('name') == 'Unknown' for p in people)
        unknown_streak = unknown_streak + 1 if has_unknown else 0
        writes = []
        for person in recognized:
            last_seen[person] = time.time()
            if time.time() - last_logged.get(person, 0) >= 120:
                writes.append((result['timestamp'], 'recognized', person, 'Recognized by Raspberry Pi AI'))
                last_logged[person] = time.time()
        if unknown_enabled and unknown_streak >= 3 and time.time() - last_unknown_alert >= 90:
            writes.append((result['timestamp'], 'unknown', 'Unknown', 'Unregistered face detected'))
            last_unknown_alert = time.time()
    now_local = datetime.now().astimezone()
    current_hhmm = now_local.strftime('%H:%M')
    weekday = now_local.weekday()
    with db_connect() as conn:
        rules = conn.execute('SELECT id,person,label,days,start_time,end_time FROM weekly_rules WHERE enabled=1').fetchall()
        active_ids = set()
        for rid, person, label, days_json, start, end in rules:
            try: active = weekday in json.loads(days_json) and start <= current_hhmm < end
            except (ValueError, TypeError): active = False
            if not active:
                rule_streaks.pop(rid, None); continue
            active_ids.add(rid)
            rule_streaks[rid] = rule_streaks.get(rid, 0) + 1 if person in recognized else 0
            if rule_streaks[rid] >= 3:
                inserted = conn.execute('INSERT OR IGNORE INTO rule_alerts(rule_id,local_day) VALUES (?,?)', (rid, now_local.date().isoformat())).rowcount
                if inserted: writes.append((result['timestamp'], 'schedule_violation', person, f'{person} est censé être à {label} ({start}–{end})'))
        for rid in list(rule_streaks):
            if rid not in active_ids: rule_streaks.pop(rid, None)
        conn.commit()
    if writes:
        with db_connect() as conn:
            conn.executemany('INSERT INTO activity (timestamp,kind,person,detail) VALUES (?,?,?,?)', writes)
            conn.execute('DELETE FROM activity WHERE id NOT IN (SELECT id FROM activity ORDER BY id DESC LIMIT 5000)')
            conn.commit()
    print(f"[{result['timestamp']}] Pi AI faces: {len(people)}", flush=True)
    return {'faces_detected': len(people), 'timestamp': result['timestamp'], 'inference_ms': result['inference_ms']}


@app.get('/profiles')
def export_profiles():
    # Export local templates for the authenticated Firebase Pi sync.
    with db_connect() as conn:
        rows = conn.execute('SELECT name, samples FROM profiles').fetchall()
    return {'profiles': [{'name': name, 'samples': json.loads(samples)} for name, samples in rows],
            'threshold': SIMILARITY_THRESHOLD}


def publish_profiles(firebase, last_revision=None):
    payload = json.dumps(export_profiles(), ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    revision = hashlib.sha256(payload.encode('utf-8')).hexdigest()
    if revision != last_revision:
        firebase.put('familyguard/profiles', {'revision': revision, 'payload_json': payload})
        print('Firebase profiles published', flush=True)
    return revision


def read_detection(data):
    people = data.get('people') or []
    scores = data.get('confidence') or []
    if not isinstance(people, list) or not isinstance(scores, list):
        raise ValueError('Invalid Firebase detection arrays')
    if any(not isinstance(p, dict) or not isinstance(p.get('name'), str) for p in people):
        raise ValueError('Invalid Firebase person')
    inference_ms = float(data.get('inference_ms', 0))
    if not math.isfinite(inference_ms):
        raise ValueError('Invalid inference time')
    return people, scores, inference_ms


def update_snapshot(data, expected_id):
    global latest_frame, frame_received_at, frame_timestamp, frame_sequence
    if not isinstance(data, dict) or data.get('id') != expected_id:
        return False
    jpeg = base64.b64decode(data['jpeg_base64'], validate=True)
    if len(jpeg) > 2_000_000 or not jpeg.startswith(b'\xff\xd8'):
        raise ValueError('Invalid Firebase JPEG')
    captured = datetime.fromtimestamp(float(data['timestamp_ms']) / 1000).astimezone().isoformat(timespec='seconds')
    with lock:
        latest_frame = jpeg
        frame_received_at = time.time()
        frame_timestamp = captured
        frame_sequence += 1
    return True


class FirebaseWorker:
    def __init__(self, cfg):
        self.firebase = Firebase(cfg)
        self.interval = max(0.33, min(3.0, float(cfg.get('poll_interval_seconds', 1))))
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.revision = None
        self.last_id = None
        self.last_frame_id = None
        self.last_sample_at = 0.0

    def poll(self):
        global unknown_streak
        data = self.firebase.get('familyguard/camera/latest')
        if not isinstance(data, dict) or not data.get('id'):
            return
        age = time.time() - float(data.get('timestamp_ms', 0)) / 1000
        if age > 10 or age < -10:
            return  # old cloud state must not trigger new alerts on restart
        if data['id'] != self.last_id:
            people, scores, inference_ms = read_detection(data)
            if time.monotonic() - self.last_sample_at > 5:
                with lock:
                    unknown_streak = 0
                    rule_streaks.clear()
            process_detection(people, scores, inference_ms)
            self.last_id = data['id']
            self.last_sample_at = time.monotonic()
        frame_id = data.get('frame_id')
        if frame_id and frame_id != self.last_frame_id:
            snapshot = self.firebase.get('familyguard/camera/frame')
            if update_snapshot(snapshot, frame_id):
                self.last_frame_id = frame_id

    def run(self):
        next_profiles = 0
        try:
            while not self.stop.is_set():
                try:
                    if time.monotonic() >= next_profiles:
                        self.revision = publish_profiles(self.firebase, self.revision)
                        next_profiles = time.monotonic() + 5
                    self.poll()
                    self.stop.wait(self.interval)
                except Exception as exc:
                    print(f'Firebase sync error: {type(exc).__name__}: {exc}', flush=True)
                    self.stop.wait(3)
        finally:
            self.firebase.close()


firebase_worker = None


@app.on_event('startup')
def start_firebase():
    global firebase_worker
    cfg = load_config()
    firebase_worker = FirebaseWorker(cfg)
    firebase_worker.thread.start()
    print('FamilyGuard PC listening through Firebase', flush=True)


@app.on_event('shutdown')
def stop_firebase():
    if firebase_worker:
        firebase_worker.stop.set()
        firebase_worker.thread.join(timeout=12)


@app.get('/status')
def status(x_api_key: str | None = Header(default=None)):
    with lock:
        return {**latest_result, 'events': list(events), 'frame_received_at': frame_received_at, 'frame_timestamp': frame_timestamp, 'camera_connected': bool(latest_result['received_at'] and time.time() - latest_result['received_at'] < 10)}


@app.get('/frame')
def frame(x_api_key: str | None = Header(default=None)):
    with lock:
        data = latest_frame
    if data is None:
        raise HTTPException(404, 'No camera frame received')
    return Response(data, media_type='image/jpeg', headers={'Cache-Control': 'no-store'})


@app.get('/people')
def list_people(x_api_key: str | None = Header(default=None)):
    with lock:
        return {'people': [{'name': name, 'samples': len(samples)} for name, samples in profiles.items()],
                'enrollment': {name: len(data['samples']) for name, data in pending.items()},
                'required_samples': MIN_SAMPLES, 'threshold': SIMILARITY_THRESHOLD}


@app.post('/enroll/start')
def enroll_start_disabled(payload: dict = Body(...)):
    raise HTTPException(501, 'Use the existing registered profiles for this migration. Pi-side enrollment is not included yet.')


@app.post('/enroll/capture')
def enroll_capture_disabled(payload: dict = Body(...)):
    raise HTTPException(501, 'Enrollment capture must be migrated to the Raspberry Pi AI client.')


@app.post('/enroll/finish')
def enroll_finish_disabled(payload: dict = Body(...)):
    raise HTTPException(501, 'Pi-side enrollment is not included in this migration build.')


@app.post('/enroll/cancel')
def enroll_cancel(payload: dict = Body(...), x_api_key: str | None = Header(default=None)):
    with lock:
        pending.pop(str(payload.get('name', '')).strip(), None)
    return {'cancelled': True}


@app.delete('/people/{name}')
def delete_person(name: str, x_api_key: str | None = Header(default=None)):
    with lock:
        if name not in profiles:
            raise HTTPException(404, 'Person not found')
        with db_connect() as conn:
            conn.execute('DELETE FROM profiles WHERE name=?', (name,))
            conn.commit()
        del profiles[name]
    return {'deleted': name}




@app.get('/activity')
def activity(limit: int = 100):
    limit = max(1, min(limit, 500))
    with db_connect() as conn:
        rows = conn.execute('SELECT id,timestamp,kind,person,detail FROM activity ORDER BY id DESC LIMIT ?', (limit,)).fetchall()
    return {'items': [dict(zip(('id','timestamp','kind','person','detail'), row)) for row in rows]}


@app.get('/activity.csv')
def export_activity():
    with db_connect() as conn:
        rows = conn.execute('SELECT timestamp,kind,person,detail FROM activity ORDER BY id DESC LIMIT 5000').fetchall()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['timestamp','type','person','detail'])
    writer.writerows(rows)
    return Response(output.getvalue(), media_type='text/csv', headers={'Content-Disposition':'attachment; filename="familyguard_activity.csv"'})


@app.get('/schedules')
def schedules():
    with db_connect() as conn:
        rows = conn.execute('SELECT person,return_time,enabled FROM schedules ORDER BY person').fetchall()
    return {'items': [{'person': a,'return_time':b,'enabled':bool(c),'last_seen':datetime.fromtimestamp(last_seen[a]).astimezone().isoformat() if a in last_seen else None} for a,b,c in rows]}


@app.post('/schedules')
def set_schedule(payload: dict = Body(...)):
    person = str(payload.get('person','')).strip()
    return_time = str(payload.get('return_time','')).strip()
    try:
        hour, minute = map(int, return_time.split(':'))
        assert 0 <= hour <= 23 and 0 <= minute <= 59 and len(return_time) == 5
    except (ValueError, AssertionError):
        raise HTTPException(400, 'Use HH:MM in 24-hour time')
    with lock:
        if person not in profiles:
            raise HTTPException(404, 'Register this person first')
    with db_connect() as conn:
        conn.execute('INSERT OR REPLACE INTO schedules(person,return_time,enabled) VALUES (?,?,1)', (person, return_time))
        conn.commit()
    return {'saved': True}


@app.delete('/schedules/{person}')
def remove_schedule(person: str):
    with db_connect() as conn:
        conn.execute('DELETE FROM schedules WHERE person=?', (person,))
        conn.commit()
    return {'deleted': True}


@app.get('/weekly-rules')
def weekly_rules():
    with db_connect() as conn:
        rows = conn.execute('SELECT id,person,label,days,start_time,end_time,enabled FROM weekly_rules ORDER BY id DESC').fetchall()
    return {'items': [{'id': rid, 'person': person, 'label': label, 'days': json.loads(days),
                       'start_time': start, 'end_time': end, 'enabled': bool(enabled)}
                      for rid,person,label,days,start,end,enabled in rows]}


@app.post('/weekly-rules')
def add_weekly_rule(payload: dict = Body(...)):
    person = str(payload.get('person', '')).strip()
    label = str(payload.get('label', '')).strip()
    days = payload.get('days', [])
    start = str(payload.get('start_time', '')).strip()
    end = str(payload.get('end_time', '')).strip()
    if not (1 <= len(label) <= 64) or any(ord(c) < 32 for c in label):
        raise HTTPException(400, 'Lieu invalide (1 à 64 caractères)')
    if not isinstance(days, list) or not days or any(type(d) is not int or d not in range(7) for d in days):
        raise HTTPException(400, 'Choisir des jours entre lundi et dimanche')
    def valid_time(value):
        return bool(re.fullmatch(r'(?:[01][0-9]|2[0-3]):[0-5][0-9]', value))
    if not valid_time(start) or not valid_time(end) or start >= end:
        raise HTTPException(400, 'Plage horaire invalide : début avant fin, même journée')
    with lock:
        if person not in profiles:
            raise HTTPException(404, 'Profil non enregistré')
    with db_connect() as conn:
        cursor = conn.execute('INSERT INTO weekly_rules(person,label,days,start_time,end_time) VALUES (?,?,?,?,?)',
                              (person,label,json.dumps(sorted(set(days))),start,end))
        conn.commit()
        return {'saved': True, 'id': cursor.lastrowid}


@app.delete('/weekly-rules/{rule_id}')
def delete_weekly_rule(rule_id: int):
    with db_connect() as conn:
        deleted = conn.execute('DELETE FROM weekly_rules WHERE id=?', (rule_id,)).rowcount
        conn.execute('DELETE FROM rule_alerts WHERE rule_id=?', (rule_id,))
        conn.commit()
    if not deleted:
        raise HTTPException(404, 'Règle introuvable')
    rule_streaks.pop(rule_id, None)
    return {'deleted': True}


@app.get('/alerts')
def alerts():
    # Daily expected-return check, only after camera has been online recently.
    now = datetime.now().astimezone()
    today = now.date().isoformat()
    if latest_result['received_at'] and time.time() - latest_result['received_at'] < 10:
        with db_connect() as conn:
            rows = conn.execute('SELECT person,return_time FROM schedules WHERE enabled=1').fetchall()
            for person, due in rows:
                if now.strftime('%H:%M') >= due and last_schedule_alert.get(person) != today:
                    seen = last_seen.get(person)
                    seen_today = seen and datetime.fromtimestamp(seen).astimezone().date() == now.date()
                    seen_after_due = seen_today and datetime.fromtimestamp(seen).astimezone().strftime('%H:%M') >= due
                    if not seen_after_due:
                        conn.execute('INSERT INTO activity(timestamp,kind,person,detail) VALUES (?,?,?,?)',
                                     (now.isoformat(timespec='seconds'),'checkin',person,'Return not confirmed by camera after '+due))
                    last_schedule_alert[person] = today
            conn.commit()
    with db_connect() as conn:
        rows = conn.execute("SELECT id,timestamp,kind,person,detail FROM activity WHERE kind IN ('unknown','checkin','schedule_violation') ORDER BY id DESC LIMIT 30").fetchall()
    return {'items':[dict(zip(('id','timestamp','kind','person','detail'), row)) for row in rows]}
