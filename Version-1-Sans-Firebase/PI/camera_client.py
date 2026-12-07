"""FamilyGuard AI V5 - Raspberry Pi local face detection and recognition."""
import json
import os
import time

import cv2
import numpy as np
import requests
from picamera2 import Picamera2

# Hardcoded Windows PC address. No environment variables or export required.
SERVER = "http://192.168.1.5:8000"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DETECTION_MODEL = os.path.join(BASE_DIR, "face_detection_yunet_2023mar.onnx")
RECOGNITION_MODEL = os.path.join(BASE_DIR, "face_recognition_sface_2021dec.onnx")

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
FPS = 3.0
DETECTION_SCORE_THRESHOLD = 0.45
LOCAL_MATCH_THRESHOLD = 0.15  # Accept a registered-face cosine score >= 0.15.
PROFILE_REFRESH_SECONDS = 15
LCD_GREETING_HOLD_SECONDS = 5.0  # Keep a recognized name visible for at least 5 seconds after last recognition.

# LCD is optional; recognition continues if the LCD is not connected.
lcd = None
try:
    from RPLCD.i2c import CharLCD

    lcd = CharLCD("PCF8574", 0x27, cols=16, rows=2)
    lcd.clear()
    lcd.write_string("FamilyGuard AI")
    lcd.cursor_pos = (1, 0)
    lcd.write_string("Demarrage...")
except Exception as exc:
    print(f"LCD unavailable: {exc}", flush=True)


def lcd_message(message):
    if lcd is None:
        return
    try:
        lcd.clear()
        lcd.write_string(str(message)[:16])
    except Exception as exc:
        print(f"LCD error: {exc}", flush=True)


def load_profiles(session):
    response = session.get(SERVER + "/profiles", timeout=5)
    response.raise_for_status()
    data = response.json()

    profiles = {}
    for item in data.get("profiles", []):
        name = str(item.get("name", "")).strip()
        samples = item.get("samples", [])
        vectors = []
        for sample in samples:
            vector = np.asarray(sample, dtype=np.float32).reshape(1, -1)
            if vector.shape[1] == 128 and np.all(np.isfinite(vector)):
                vectors.append(vector)
        if name and vectors:
            profiles[name] = vectors

    # Use the requested Pi-side threshold rather than the PC threshold.
    # This makes scores >= 0.15 eligible for recognition.
    return profiles, LOCAL_MATCH_THRESHOLD


def main():
    for model_path in (DETECTION_MODEL, RECOGNITION_MODEL):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"Missing model: {model_path}. Put both ONNX files beside camera_client.py."
            )

    if not hasattr(cv2, "FaceDetectorYN") or not hasattr(cv2, "FaceRecognizerSF"):
        raise RuntimeError(
            "This OpenCV build does not provide FaceDetectorYN / FaceRecognizerSF."
        )

    detector = cv2.FaceDetectorYN.create(
        DETECTION_MODEL,
        "",
        (CAMERA_WIDTH, CAMERA_HEIGHT),
        DETECTION_SCORE_THRESHOLD,
        0.3,
        5000,
    )
    recognizer = cv2.FaceRecognizerSF.create(RECOGNITION_MODEL, "")

    session = requests.Session()
    profiles = {}
    threshold = LOCAL_MATCH_THRESHOLD

    print(f"Connecting to FamilyGuard PC: {SERVER}", flush=True)
    while True:
        try:
            profiles, threshold = load_profiles(session)
            print(f"Profiles synchronized: {len(profiles)}", flush=True)
            for registered_name, vectors in profiles.items():
                print(f"  Registered: {registered_name} ({len(vectors)} samples)", flush=True)
            print(f"Pi recognition threshold: {threshold:.3f}", flush=True)
            break
        except requests.RequestException as exc:
            print(f"Cannot reach PC: {exc}", flush=True)
            lcd_message("PC hors ligne")
            time.sleep(3)

    last_profile_refresh = time.monotonic()
    last_lcd_text = None
    greeting_name = None
    greeting_until = 0.0

    camera = Picamera2()
    camera.configure(
        camera.create_video_configuration(
            main={"size": (CAMERA_WIDTH, CAMERA_HEIGHT), "format": "RGB888"},
            buffer_count=4,
        )
    )
    camera.start()
    time.sleep(2)

    print(f"FamilyGuard Pi AI running. PC={SERVER}", flush=True)
    lcd_message("En attente...")

    try:
        while True:
            cycle_start = time.monotonic()
            try:
                if time.monotonic() - last_profile_refresh >= PROFILE_REFRESH_SECONDS:
                    try:
                        profiles, threshold = load_profiles(session)
                        print(f"Profiles synchronized: {len(profiles)}", flush=True)
                        print(f"Pi recognition threshold: {threshold:.3f}", flush=True)
                    except requests.RequestException as exc:
                        print(f"Profile sync error: {exc}", flush=True)
                    last_profile_refresh = time.monotonic()

                rgb = camera.capture_array()
                frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                height, width = frame.shape[:2]
                detector.setInputSize((width, height))

                inference_start = time.perf_counter()
                _, detections = detector.detect(frame)
                faces = [] if detections is None else detections
                people = []
                detection_scores = []

                for face_index, face in enumerate(faces, start=1):
                    x, y, face_width, face_height = [int(value) for value in face[:4]]
                    detection_confidence = float(face[14])
                    detection_scores.append(round(detection_confidence, 3))

                    best_name = "Unknown"
                    best_similarity = -1.0
                    try:
                        aligned_face = recognizer.alignCrop(frame, face)
                        live_feature = recognizer.feature(aligned_face).copy()

                        for candidate_name, saved_samples in profiles.items():
                            sample_scores = [
                                float(
                                    recognizer.match(
                                        live_feature,
                                        saved_feature,
                                        cv2.FaceRecognizerSF_FR_COSINE,
                                    )
                                )
                                for saved_feature in saved_samples
                            ]
                            if sample_scores:
                                candidate_score = max(sample_scores)
                                if candidate_score > best_similarity:
                                    best_name = candidate_name
                                    best_similarity = candidate_score

                        # Diagnostic: this shows why the face is accepted or rejected.
                        if best_similarity < 0:
                            print(
                                f"Face {face_index}: no usable saved embeddings; "
                                f"registered profiles={list(profiles.keys())}",
                                flush=True,
                            )
                        else:
                            print(
                                f"Face {face_index}: best={best_name} "
                                f"similarity={best_similarity:.4f} "
                                f"threshold={threshold:.4f} "
                                f"accepted={best_similarity >= threshold}",
                                flush=True,
                            )

                        if best_similarity < threshold:
                            best_name = "Unknown"
                    except cv2.error as exc:
                        print(f"SFace error on face {face_index}: {exc}", flush=True)
                        best_name = "Unknown"
                        best_similarity = 0.0

                    people.append(
                        {
                            "name": best_name,
                            "similarity": round(max(0.0, best_similarity), 4),
                            "detection_confidence": round(detection_confidence, 3),
                        }
                    )

                    color = (38, 220, 120) if best_name != "Unknown" else (20, 165, 255)
                    cv2.rectangle(
                        frame,
                        (x, y),
                        (x + face_width, y + face_height),
                        color,
                        2,
                    )
                    cv2.putText(
                        frame,
                        best_name,
                        (x, max(20, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        color,
                        2,
                    )

                inference_ms = round((time.perf_counter() - inference_start) * 1000, 1)
                known_names = [person["name"] for person in people if person["name"] != "Unknown"]

                now = time.monotonic()
                if known_names:
                    # Show a newly recognized person immediately and keep the greeting
                    # visible for 5 seconds after the most recent successful recognition.
                    greeting_name = known_names[0]
                    greeting_until = now + LCD_GREETING_HOLD_SECONDS
                    lcd_text = ("Bonjour " + greeting_name)[:16]
                elif greeting_name is not None and now < greeting_until:
                    # Brief missed detections / unknown frames do not erase the greeting.
                    lcd_text = ("Bonjour " + greeting_name)[:16]
                else:
                    greeting_name = None
                    if people:
                        # A face is present, but no registered profile reached 0.15.
                        lcd_text = "Undetected"
                    else:
                        lcd_text = "En attente..."

                if lcd_text != last_lcd_text:
                    lcd_message(lcd_text)
                    last_lcd_text = lcd_text

                encoded, jpeg = cv2.imencode(
                    ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 78]
                )
                if not encoded:
                    raise RuntimeError("Could not encode camera frame as JPEG")

                response = session.post(
                    SERVER + "/detect",
                    files={"file": ("camera.jpg", jpeg.tobytes(), "image/jpeg")},
                    data={
                        "people_json": json.dumps(people),
                        "confidence_json": json.dumps(detection_scores),
                        "inference_ms": str(inference_ms),
                    },
                    timeout=6,
                )
                response.raise_for_status()

                names_text = ", ".join(
                    "Undetected" if person["name"] == "Unknown" else person["name"]
                    for person in people
                ) or "-"
                print(
                    f"Faces: {len(people)} | People: {names_text} | AI: {inference_ms} ms",
                    flush=True,
                )

            except requests.RequestException as exc:
                print(f"PC/network error: {exc}", flush=True)
            except Exception as exc:
                print(f"Processing error: {type(exc).__name__}: {exc}", flush=True)

            time.sleep(max(0, (1.0 / FPS) - (time.monotonic() - cycle_start)))

    except KeyboardInterrupt:
        print("Stopping FamilyGuard Pi AI", flush=True)
    finally:
        camera.stop()
        session.close()
        if lcd is not None:
            try:
                lcd.clear()
                lcd.write_string("FamilyGuard stop")
            except Exception:
                pass


if __name__ == "__main__":
    main()
