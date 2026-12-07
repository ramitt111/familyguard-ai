# ============================================================
# 1. IMPORTS
# ============================================================

import os
import threading
import time
import json
import sqlite3
from pathlib import Path
from collections import deque
from datetime import datetime

import cv2
import numpy as np

# FastAPI components used to create API endpoints and handle requests.
from fastapi import FastAPI, File, Header, HTTPException, UploadFile, Body, Form

# Response types used to return HTML pages, images, and streaming data.
from fastapi.responses import HTMLResponse, Response, StreamingResponse

# Libraries used for CSV export and text validation.
import csv
import io
import re


# ============================================================
# 2. APPLICATION CONFIGURATION
# ============================================================

# Initialize the FastAPI application.
app = FastAPI(title='FamilyGuard AI')

# Lock reserved for synchronizing AI inference operations.
# AI inference is performed on the Raspberry Pi, not on this PC server.
inference_lock = threading.Lock()

# Define the SQLite database location.
# The database file is stored in the same directory as this Python file.
DB_PATH = Path(__file__).with_name('familyguard_faces.sqlite3')

# Load the dashboard HTML file when the application starts.
DASHBOARD = Path(__file__).with_name('dashboard.html').read_text(encoding='utf-8')

# Minimum similarity score required to recognize a registered person.
# This value can be configured using an environment variable.
SIMILARITY_THRESHOLD = float(os.getenv('FAMILYGUARD_MATCH_THRESHOLD', '0.45'))

# Minimum number of face samples required for enrollment.
MIN_SAMPLES = 5

# Maximum number of face samples allowed for enrollment.
MAX_SAMPLES = 20


# ============================================================
# 3. DATABASE MANAGEMENT
# ============================================================

def db_connect():
    """
    Establish a connection to the SQLite database.

    Creates the required database tables if they do not already exist.

    Tables:
        profiles:
            Stores registered people and their face samples.

        activity:
            Stores recognition events, unknown faces, and alerts.

        schedules:
            Stores expected return times for registered people.

        weekly_rules:
            Stores weekly location and time-based rules.

        rule_alerts:
            Prevents the same weekly rule from generating
            multiple alerts on the same day.
    """

    conn = sqlite3.connect(DB_PATH, timeout=10)

    # Store registered people and their face recognition templates.
    conn.execute('CREATE TABLE IF NOT EXISTS profiles (name TEXT PRIMARY KEY, samples TEXT NOT NULL)')

    # Store system activity and generated alerts.
    conn.execute('CREATE TABLE IF NOT EXISTS activity (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, kind TEXT, person TEXT, detail TEXT)')

    # Store expected return times for family members.
    conn.execute('CREATE TABLE IF NOT EXISTS schedules (person TEXT PRIMARY KEY, return_time TEXT NOT NULL, enabled INTEGER NOT NULL DEFAULT 1)')

    # Store weekly schedules defining where a person is expected to be.
    conn.execute('CREATE TABLE IF NOT EXISTS weekly_rules (id INTEGER PRIMARY KEY AUTOINCREMENT, person TEXT NOT NULL, label TEXT NOT NULL, days TEXT NOT NULL, start_time TEXT NOT NULL, end_time TEXT NOT NULL, enabled INTEGER NOT NULL DEFAULT 1)')

    # Store alerts already generated for each rule and calendar day.
    conn.execute('CREATE TABLE IF NOT EXISTS rule_alerts (rule_id INTEGER NOT NULL, local_day TEXT NOT NULL, PRIMARY KEY(rule_id,local_day))')

    return conn


# Initialize the database and ensure all tables exist.
with db_connect() as conn:
    conn.commit()


# ============================================================
# 4. LOAD REGISTERED FACE PROFILES
# ============================================================

def load_profiles():
    """
    Load registered face profiles from the database.

    Face samples are stored as JSON and converted into
    NumPy float32 arrays for recognition-related operations.

    Returns:
        Dictionary containing registered names and face samples.
    """

    with db_connect() as conn:
        return {
            name: [
                np.array(v, dtype=np.float32).reshape(1, -1)
                for v in json.loads(samples)
            ]
            for name, samples in conn.execute(
                'SELECT name, samples FROM profiles'
            )
        }


# Load all registered profiles when the server starts.
profiles = load_profiles()


# ============================================================
# 5. GLOBAL VARIABLES AND SYSTEM STATE
# ============================================================

# Temporary face enrollment samples.
# These samples are not permanently saved until enrollment is confirmed.
pending = {}

# Stores the most recently received raw camera frame.
raw_latest_frame = None

# Counts the number of frames received from the Raspberry Pi.
frame_sequence = 0

# Tracks the last time each registered person was detected.
last_seen = {}

# Prevents repeated recognition events from being logged too frequently.
last_logged = {}

# Timestamp of the most recently generated unknown-face alert.
last_unknown_alert = 0

# Tracks the last daily return-time alert for each person.
last_schedule_alert = {}

# Counts consecutive frames containing unknown faces.
unknown_streak = 0

# Tracks consecutive detections associated with weekly rules.
rule_streaks = {}

# Enables or disables unknown-face alerts.
unknown_enabled = True


# General-purpose lock protecting shared application state.
lock = threading.Lock()

# Stores the latest received camera image.
latest_frame = None

# Stores the latest AI recognition results.
latest_result = {
    'faces_detected': 0,
    'timestamp': None,
    'received_at': None,
    'inference_ms': 0,
    'confidence': [],
    'people': []
}

# Stores the latest 20 recognition events for the dashboard.
# A deque automatically removes older entries when its maximum
# capacity is exceeded.
events = deque(maxlen=20)


# ============================================================
# 6. DASHBOARD ENDPOINT
# ============================================================

@app.get('/', response_class=HTMLResponse)
def dashboard():
    """
    Display the FamilyGuard AI web dashboard.

    Returns the HTML dashboard loaded during application startup.
    """

    return HTMLResponse(DASHBOARD)


# ============================================================
# 7. SERVER HEALTH CHECK
# ============================================================

@app.get('/health')
def health():
    """
    Check whether the FamilyGuard AI server is running.

    Returns a simple status response.
    """

    return {
        'status': 'online',
        'service': 'FamilyGuard AI'
    }


# ============================================================
# 8. RECEIVE AI RESULTS FROM THE RASPBERRY PI
# ============================================================

@app.post('/detect')
async def detect(
    file: UploadFile = File(...),
    people_json: str = Form('[]'),
    inference_ms: float = Form(0),
    confidence_json: str = Form('[]'),
):
    """
    Receive an already-processed camera frame and AI results
    from the Raspberry Pi.

    The Raspberry Pi performs face detection and recognition.
    This PC server only receives and stores the results.

    Parameters:
        file:
            Processed camera image in JPEG format.

        people_json:
            JSON list containing detected people and their names.

        inference_ms:
            AI processing time measured on the Raspberry Pi.

        confidence_json:
            Confidence scores returned by the AI model.

    Returns:
        Number of detected faces, timestamp, and inference time.
    """

    # Read the uploaded image with a maximum size of 2 MB.
    raw = await file.read(2_000_001)

    # Reject images that exceed the allowed size.
    if len(raw) > 2_000_000:
        raise HTTPException(413, 'Image too large')

    # Validate the JSON data received from the Raspberry Pi.
    try:
        people = json.loads(people_json)
        scores = json.loads(confidence_json)

        # Both AI results must be JSON lists.
        if not isinstance(people, list) or not isinstance(scores, list):
            raise ValueError()

    except (ValueError, TypeError):
        raise HTTPException(400, 'Invalid AI result payload')

    # Generate a local timestamp for the received frame.
    now = datetime.now().astimezone()

    # Build the latest AI detection result.
    result = {
        'faces_detected': len(people),
        'timestamp': now.isoformat(timespec='seconds'),
        'received_at': time.time(),
        'inference_ms': round(float(inference_ms), 1),
        'confidence': scores,
        'people': people
    }

    # Update shared camera and recognition variables.
    global latest_frame, latest_result, raw_latest_frame, frame_sequence

    with lock:
        # Save the latest camera image.
        latest_frame = raw

        # Clear the previous raw frame reference.
        raw_latest_frame = None

        # Increment the received-frame counter.
        frame_sequence += 1

        # Update the latest recognition results.
        latest_result = result

        # Add a recognition event to the dashboard history.
        if people:
            names = ', '.join(
                str(p.get('name', 'Unknown')) for p in people
            )

            # Avoid displaying identical events repeatedly
            # unless more than 30 seconds have passed.
            if (
                not events
                or events[0].get('message') != names
                or time.time() - events[0].get('at', 0) > 30
            ):
                events.appendleft({
                    'timestamp': result['timestamp'],
                    'message': names,
                    'at': time.time()
                })

    # ========================================================
    # 8.1 UNKNOWN FACE DETECTION AND RECOGNITION LOGGING
    # ========================================================

    global last_unknown_alert, unknown_streak

    with lock:

        # Extract the names of all recognized people.
        recognized = {
            p.get('name')
            for p in people
            if p.get('name') != 'Unknown'
        }

        # Check whether at least one unknown face was detected.
        has_unknown = any(
            p.get('name') == 'Unknown'
            for p in people
        )

        # Increase the unknown-face counter when an unknown
        # face is detected; otherwise reset it.
        unknown_streak = unknown_streak + 1 if has_unknown else 0

        # Collect database events that need to be saved.
        writes = []

        # Update last detection times for recognized people.
        for person in recognized:

            last_seen[person] = time.time()

            # Log a recognition event at most once every 120 seconds.
            if time.time() - last_logged.get(person, 0) >= 120:

                writes.append((
                    result['timestamp'],
                    'recognized',
                    person,
                    'Recognized by Raspberry Pi AI'
                ))

                last_logged[person] = time.time()

        # Generate an unknown-face alert after three consecutive
        # detections, with a 90-second cooldown between alerts.
        if (
            unknown_enabled
            and unknown_streak >= 3
            and time.time() - last_unknown_alert >= 90
        ):

            writes.append((
                result['timestamp'],
                'unknown',
                'Unknown',
                'Unregistered face detected'
            ))

            last_unknown_alert = time.time()

    # ========================================================
    # 8.2 WEEKLY SCHEDULE RULE VERIFICATION
    # ========================================================

    # Get the current local time and weekday.
    now_local = datetime.now().astimezone()
    current_hhmm = now_local.strftime('%H:%M')
    weekday = now_local.weekday()

    # Retrieve all enabled weekly rules from the database.
    with db_connect() as conn:

        rules = conn.execute(
            'SELECT id,person,label,days,start_time,end_time '
            'FROM weekly_rules WHERE enabled=1'
        ).fetchall()

        # Keep track of rules that are currently active.
        active_ids = set()

        for rid, person, label, days_json, start, end in rules:

            # Check whether the current weekday and time
            # match the configured weekly rule.
            try:
                active = (
                    weekday in json.loads(days_json)
                    and start <= current_hhmm < end
                )

            except (ValueError, TypeError):
                active = False

            # Reset the detection counter if the rule is inactive.
            if not active:
                rule_streaks.pop(rid, None)
                continue

            active_ids.add(rid)

            # Increase the counter when the expected person
            # is detected during the configured time period.
            # Otherwise, reset the counter.
            rule_streaks[rid] = (
                rule_streaks.get(rid, 0) + 1
                if person in recognized
                else 0
            )

            # Trigger an alert after three consecutive detections.
            if rule_streaks[rid] >= 3:

                # Save only one alert per rule per calendar day.
                inserted = conn.execute(
                    'INSERT OR IGNORE INTO rule_alerts(rule_id,local_day) '
                    'VALUES (?,?)',
                    (rid, now_local.date().isoformat())
                ).rowcount

                # Add the schedule violation to the activity log.
                if inserted:
                    writes.append((
                        result['timestamp'],
                        'schedule_violation',
                        person,
                        f'{person} est censé être à {label} ({start}–{end})'
                    ))

        # Remove counters belonging to inactive or deleted rules.
        for rid in list(rule_streaks):
            if rid not in active_ids:
                rule_streaks.pop(rid, None)

        conn.commit()

    # ========================================================
    # 8.3 SAVE ACTIVITY EVENTS TO THE DATABASE
    # ========================================================

    if writes:

        with db_connect() as conn:

            # Insert all generated events into the activity table.
            conn.executemany(
                'INSERT INTO activity (timestamp,kind,person,detail) '
                'VALUES (?,?,?,?)',
                writes
            )

            # Keep only the 5,000 most recent activity records.
            conn.execute(
                'DELETE FROM activity WHERE id NOT IN '
                '(SELECT id FROM activity ORDER BY id DESC LIMIT 5000)'
            )

            conn.commit()

    # Display detection information in the server console.
    print(
        f"[{result['timestamp']}] Pi AI faces: {len(people)}",
        flush=True
    )

    # Return a summary of the received AI results.
    return {
        'faces_detected': len(people),
        'timestamp': result['timestamp'],
        'inference_ms': result['inference_ms']
    }


# ============================================================
# 9. EXPORT REGISTERED FACE PROFILES
# ============================================================

@app.get('/profiles')
def export_profiles():
    """
    Send registered face templates to the trusted Raspberry Pi.

    This allows the Raspberry Pi to perform face recognition locally
    without requiring the PC server to execute AI inference.

    Returns:
        Registered names, face samples, and similarity threshold.
    """

    with db_connect() as conn:

        rows = conn.execute(
            'SELECT name, samples FROM profiles'
        ).fetchall()

    return {
        'profiles': [
            {
                'name': name,
                'samples': json.loads(samples)
            }
            for name, samples in rows
        ],
        'threshold': SIMILARITY_THRESHOLD
    }


# ============================================================
# 10. LIVE SYSTEM STATUS
# ============================================================

@app.get('/status')
def status(x_api_key: str | None = Header(default=None)):
    """
    Return the latest camera and AI recognition information.

    Also returns:
        - Recent recognition events.
        - Number of detected faces.
        - Latest inference time.
        - Camera connection status.

    The camera is considered connected if a frame was received
    within the last 10 seconds.
    """

    with lock:

        return {
            **latest_result,
            'events': list(events),

            'camera_connected': bool(
                latest_result['received_at']
                and time.time() - latest_result['received_at'] < 10
            )
        }


# ============================================================
# 11. GET THE LATEST CAMERA FRAME
# ============================================================

@app.get('/frame')
def frame(x_api_key: str | None = Header(default=None)):
    """
    Return the latest camera image received from the Raspberry Pi.

    The dashboard can use this endpoint to display the live image.

    Returns:
        JPEG image.

    Raises:
        404 if no camera frame has been received.
    """

    with lock:
        data = latest_frame

    # Check whether a camera image is available.
    if data is None:
        raise HTTPException(404, 'No camera frame received')

    # Return the image without allowing browser caching.
    return Response(
        data,
        media_type='image/jpeg',
        headers={'Cache-Control': 'no-store'}
    )


# ============================================================
# 12. LIST REGISTERED PEOPLE
# ============================================================

@app.get('/people')
def list_people(x_api_key: str | None = Header(default=None)):
    """
    Return the list of registered people.

    Also provides:
        - Number of face samples for each person.
        - Current pending enrollment information.
        - Required minimum enrollment samples.
        - Recognition similarity threshold.
    """

    with lock:

        return {
            'people': [
                {
                    'name': name,
                    'samples': len(samples)
                }
                for name, samples in profiles.items()
            ],

            # Display temporary enrollment sample counts.
            'enrollment': {
                name: len(data['samples'])
                for name, data in pending.items()
            },

            'required_samples': MIN_SAMPLES,
            'threshold': SIMILARITY_THRESHOLD
        }


# ============================================================
# 13. FACE ENROLLMENT ENDPOINTS
# ============================================================
# Face enrollment is not implemented on this PC server.
# It must be performed by the Raspberry Pi AI client.
# These endpoints return HTTP 501 to indicate that the
# functionality is not available in this migration build.

@app.post('/enroll/start')
def enroll_start_disabled(payload: dict = Body(...)):

    # Enrollment must be initiated by the Raspberry Pi.
    raise HTTPException(
        501,
        'Use the existing registered profiles for this migration. Pi-side enrollment is not included yet.'
    )


@app.post('/enroll/capture')
def enroll_capture_disabled(payload: dict = Body(...)):

    # Face sample capture is handled by the Raspberry Pi.
    raise HTTPException(
        501,
        'Enrollment capture must be migrated to the Raspberry Pi AI client.'
    )


@app.post('/enroll/finish')
def enroll_finish_disabled(payload: dict = Body(...)):

    # Final enrollment confirmation is not supported here.
    raise HTTPException(
        501,
        'Pi-side enrollment is not included in this migration build.'
    )


# ============================================================
# 14. CANCEL FACE ENROLLMENT
# ============================================================

@app.post('/enroll/cancel')
def enroll_cancel(
    payload: dict = Body(...),
    x_api_key: str | None = Header(default=None)
):
    """
    Cancel a pending enrollment operation.

    Removes the temporary samples associated with the given name.
    """

    with lock:

        pending.pop(
            str(payload.get('name', '')).strip(),
            None
        )

    return {'cancelled': True}


# ============================================================
# 15. DELETE A REGISTERED PERSON
# ============================================================

@app.delete('/people/{name}')
def delete_person(
    name: str,
    x_api_key: str | None = Header(default=None)
):
    """
    Delete a registered person from the system.

    Removes the person's face templates from the database
    and from the in-memory profiles dictionary.

    Raises:
        404 if the requested person does not exist.
    """

    with lock:

        # Verify that the person exists.
        if name not in profiles:
            raise HTTPException(404, 'Person not found')

        # Delete the person's face samples from SQLite.
        with db_connect() as conn:

            conn.execute(
                'DELETE FROM profiles WHERE name=?',
                (name,)
            )

            conn.commit()

        # Remove the person from the application memory.
        del profiles[name]

    return {'deleted': name}


# ============================================================
# 16. ACTIVITY HISTORY
# ============================================================

@app.get('/activity')
def activity(limit: int = 100):
    """
    Retrieve recent activity records.

    Parameters:
        limit:
            Maximum number of records to return.
            The value is restricted to a range of 1 to 500.

    Returns:
        Activity records sorted from newest to oldest.
    """

    # Restrict the requested limit to prevent excessively
    # large database queries.
    limit = max(1, min(limit, 500))

    with db_connect() as conn:

        # Retrieve the most recent activity records.
        rows = conn.execute(
            'SELECT id,timestamp,kind,person,detail '
            'FROM activity ORDER BY id DESC LIMIT ?',
            (limit,)
        ).fetchall()

    # Convert database rows into JSON-compatible dictionaries.
    return {
        'items': [
            dict(
                zip(
                    ('id', 'timestamp', 'kind', 'person', 'detail'),
                    row
                )
            )
            for row in rows
        ]
    }


# ============================================================
# 17. EXPORT ACTIVITY HISTORY TO CSV
# ============================================================

@app.get('/activity.csv')
def export_activity():
    """
    Export the latest 5,000 activity records as a CSV file.

    The exported file contains:
        - Timestamp.
        - Event type.
        - Person's name.
        - Event details.

    The CSV file can be downloaded and opened using
    spreadsheet applications.
    """

    with db_connect() as conn:

        # Retrieve the latest 5,000 activity records.
        rows = conn.execute(
            'SELECT timestamp,kind,person,detail '
            'FROM activity ORDER BY id DESC LIMIT 5000'
        ).fetchall()

    # Create an in-memory text stream for CSV generation.
    output = io.StringIO()

    writer = csv.writer(output)

    # Write CSV column headers.
    writer.writerow([
        'timestamp',
        'type',
        'person',
        'detail'
    ])

    # Write activity records.
    writer.writerows(rows)

    # Return the generated CSV file as a downloadable response.
    return Response(
        output.getvalue(),
        media_type='text/csv',
        headers={
            'Content-Disposition':
            'attachment; filename="familyguard_activity.csv"'
        }
    )


# ============================================================
# 18. EXPECTED RETURN-TIME SCHEDULES
# ============================================================

@app.get('/schedules')
def schedules():
    """
    Retrieve all configured expected return-time schedules.

    Also includes the last time each person was detected,
    if a detection has previously been recorded.
    """

    with db_connect() as conn:

        rows = conn.execute(
            'SELECT person,return_time,enabled '
            'FROM schedules ORDER BY person'
        ).fetchall()

    return {
        'items': [
            {
                'person': a,
                'return_time': b,
                'enabled': bool(c),

                # Convert the last detection timestamp into local time.
                'last_seen': (
                    datetime.fromtimestamp(last_seen[a])
                    .astimezone()
                    .isoformat()
                    if a in last_seen
                    else None
                )
            }
            for a, b, c in rows
        ]
    }


# ============================================================
# 19. CREATE OR UPDATE A RETURN-TIME SCHEDULE
# ============================================================

@app.post('/schedules')
def set_schedule(payload: dict = Body(...)):
    """
    Create or update an expected return-time schedule.

    Required JSON fields:
        person:
            Name of a registered person.

        return_time:
            Expected return time in HH:MM format.

    The schedule is automatically enabled when saved.
    """

    # Extract and clean the request values.
    person = str(payload.get('person', '')).strip()
    return_time = str(payload.get('return_time', '')).strip()

    # Validate the 24-hour time format.
    try:

        hour, minute = map(int, return_time.split(':'))

        assert (
            0 <= hour <= 23
            and 0 <= minute <= 59
            and len(return_time) == 5
        )

    except (ValueError, AssertionError):

        raise HTTPException(
            400,
            'Use HH:MM in 24-hour time'
        )

    # Verify that the person is already registered.
    with lock:

        if person not in profiles:
            raise HTTPException(404, 'Register this person first')

    # Insert the schedule or replace an existing schedule.
    with db_connect() as conn:

        conn.execute(
            'INSERT OR REPLACE INTO schedules(person,return_time,enabled) '
            'VALUES (?,?,1)',
            (person, return_time)
        )

        conn.commit()

    return {'saved': True}


# ============================================================
# 20. DELETE A RETURN-TIME SCHEDULE
# ============================================================

@app.delete('/schedules/{person}')
def remove_schedule(person: str):
    """
    Remove the expected return-time schedule for a person.

    The registered face profile is not deleted.
    Only the person's return-time schedule is removed.
    """

    with db_connect() as conn:

        conn.execute(
            'DELETE FROM schedules WHERE person=?',
            (person,)
        )

        conn.commit()

    return {'deleted': True}


# ============================================================
# 21. WEEKLY LOCATION AND TIME RULES
# ============================================================

@app.get('/weekly-rules')
def weekly_rules():
    """
    Retrieve all configured weekly rules.

    Each rule contains:
        - Registered person's name.
        - Expected location or activity label.
        - Selected weekdays.
        - Start time.
        - End time.
        - Enabled or disabled status.
    """

    with db_connect() as conn:

        rows = conn.execute(
            'SELECT id,person,label,days,start_time,end_time,enabled '
            'FROM weekly_rules ORDER BY id DESC'
        ).fetchall()

    # Convert database rows into structured JSON data.
    return {
        'items': [
            {
                'id': rid,
                'person': person,
                'label': label,

                # Convert stored weekday JSON into a Python list.
                'days': json.loads(days),

                'start_time': start,
                'end_time': end,
                'enabled': bool(enabled)
            }
            for rid, person, label, days, start, end, enabled in rows
        ]
    }


# ============================================================
# 22. CREATE A WEEKLY RULE
# ============================================================

@app.post('/weekly-rules')
def add_weekly_rule(payload: dict = Body(...)):
    """
    Create a new weekly location and time rule.

    Required JSON fields:
        person:
            Name of a registered person.

        label:
            Expected location or activity.

        days:
            List of weekdays.
            Monday = 0 and Sunday = 6.

        start_time:
            Beginning of the expected time period.

        end_time:
            End of the expected time period.

    The rule is enabled automatically when created.
    """

    # Extract the rule information from the request.
    person = str(payload.get('person', '')).strip()
    label = str(payload.get('label', '')).strip()
    days = payload.get('days', [])

    start = str(payload.get('start_time', '')).strip()
    end = str(payload.get('end_time', '')).strip()

    # Validate the location or activity label.
    # Labels must contain between 1 and 64 characters.
    # Control characters are not permitted.
    if not (1 <= len(label) <= 64) or any(
        ord(c) < 32 for c in label
    ):

        raise HTTPException(
            400,
            'Lieu invalide (1 à 64 caractères)'
        )

    # Validate the selected weekdays.
    # Each weekday must be an integer between 0 and 6.
    if (
        not isinstance(days, list)
        or not days
        or any(type(d) is not int or d not in range(7) for d in days)
    ):

        raise HTTPException(
            400,
            'Choisir des jours entre lundi et dimanche'
        )

    # Validate the time format using a regular expression.
    def valid_time(value):

        return bool(
            re.fullmatch(
                r'(?:[01][0-9]|2[0-3]):[0-5][0-9]',
                value
            )
        )

    # Ensure both times are valid and the start time
    # occurs before the end time on the same day.
    if (
        not valid_time(start)
        or not valid_time(end)
        or start >= end
    ):

        raise HTTPException(
            400,
            'Plage horaire invalide : début avant fin, même journée'
        )

    # Check that the person exists in the registered profiles.
    with lock:

        if person not in profiles:
            raise HTTPException(404, 'Profil non enregistré')

    # Save the new weekly rule in the database.
    with db_connect() as conn:

        cursor = conn.execute(
            'INSERT INTO weekly_rules '
            '(person,label,days,start_time,end_time) '
            'VALUES (?,?,?,?,?)',

            (
                person,
                label,

                # Remove duplicate weekdays and sort the list.
                json.dumps(sorted(set(days))),

                start,
                end
            )
        )

        conn.commit()

        # Return the identifier assigned to the new rule.
        return {
            'saved': True,
            'id': cursor.lastrowid
        }


# ============================================================
# 23. DELETE A WEEKLY RULE
# ============================================================

@app.delete('/weekly-rules/{rule_id}')
def delete_weekly_rule(rule_id: int):
    """
    Delete a weekly rule and its associated alert history.

    Parameters:
        rule_id:
            Unique identifier of the weekly rule.

    Also clears the rule's temporary detection counter.
    """

    with db_connect() as conn:

        # Delete the selected weekly rule.
        deleted = conn.execute(
            'DELETE FROM weekly_rules WHERE id=?',
            (rule_id,)
        ).rowcount

        # Delete all daily alert records associated with this rule.
        conn.execute(
            'DELETE FROM rule_alerts WHERE rule_id=?',
            (rule_id,)
        )

        conn.commit()

    # Return an error if the rule does not exist.
    if not deleted:
        raise HTTPException(404, 'Règle introuvable')

    # Clear the in-memory detection counter.
    rule_streaks.pop(rule_id, None)

    return {'deleted': True}


# ============================================================
# 24. GENERATE SYSTEM ALERTS
# ============================================================

@app.get('/alerts')
def alerts():
    """
    Retrieve important FamilyGuard AI alerts.

    This endpoint checks whether registered people have returned
    according to their expected return-time schedules.

    It also returns recent:
        - Unknown-face alerts.
        - Missed return-time alerts.
        - Weekly schedule violation alerts.

    Return-time verification is performed only when the camera
    has recently sent data to the server.
    """

    # Get the current local date and time.
    now = datetime.now().astimezone()

    today = now.date().isoformat()

    # Verify that the camera has sent a frame within the last
    # 10 seconds before performing return-time checks.
    if (
        latest_result['received_at']
        and time.time() - latest_result['received_at'] < 10
    ):

        with db_connect() as conn:

            # Retrieve all enabled expected return-time schedules.
            rows = conn.execute(
                'SELECT person,return_time '
                'FROM schedules WHERE enabled=1'
            ).fetchall()

            for person, due in rows:

                # Check whether the expected return time has passed.
                # Only one check-in alert is generated per person per day.
                if (
                    now.strftime('%H:%M') >= due
                    and last_schedule_alert.get(person) != today
                ):

                    # Retrieve the person's last detection time.
                    seen = last_seen.get(person)

                    # Determine whether the person was detected today.
                    seen_today = (
                        seen
                        and datetime.fromtimestamp(seen)
                        .astimezone()
                        .date() == now.date()
                    )

                    # Check whether the detection occurred after
                    # the expected return time.
                    seen_after_due = (
                        seen_today
                        and datetime.fromtimestamp(seen)
                        .astimezone()
                        .strftime('%H:%M') >= due
                    )

                    # Generate an alert if the person's return
                    # has not been confirmed after the expected time.
                    if not seen_after_due:

                        conn.execute(
                            'INSERT INTO activity '
                            '(timestamp,kind,person,detail) '
                            'VALUES (?,?,?,?)',

                            (
                                now.isoformat(timespec='seconds'),
                                'checkin',
                                person,
                                'Return not confirmed by camera after ' + due
                            )
                        )

                    # Record that today's return-time check was performed.
                    last_schedule_alert[person] = today

            conn.commit()

    # Retrieve the latest important alerts from the activity database.
    with db_connect() as conn:

        rows = conn.execute(
            "SELECT id,timestamp,kind,person,detail "
            "FROM activity "
            "WHERE kind IN ('unknown','checkin','schedule_violation') "
            "ORDER BY id DESC LIMIT 30"
        ).fetchall()

    # Convert the results into JSON-compatible dictionaries.
    return {
        'items': [
            dict(
                zip(
                    ('id', 'timestamp', 'kind', 'person', 'detail'),
                    row
                )
            )
            for row in rows
        ]
    }


# ============================================================
# END OF FAMILYGUARD AI SERVER
# ============================================================