#!/usr/bin/env python3
"""
face_auth.py
- Enroll users (face embedding + pill assignment)
- Authenticate user by face (USB Camera auto-detect)
- Dispense pill (Servo mapped to pill using pigpio, direct µs pulses)
- Verify dispensed pill (Pi Camera via rpicam-still/libcamera-jpeg)
- Save debug snapshots in src/debug_frames/
"""

import os, cv2, json, pickle, time, subprocess, shutil
import numpy as np
import pigpio
from loguru import logger
import mediapipe as mp
import tflite_runtime.interpreter as tflite
from inference_tflite import TFLiteModel

# -----------------------
# Paths
# -----------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")
MODELS_DIR = os.path.join(BASE_DIR, "models")
DEBUG_DIR = os.path.join(SRC_DIR, "debug_frames")

os.makedirs(DEBUG_DIR, exist_ok=True)

ENC_FILE = os.path.join(SRC_DIR, "auth", "encodings.pkl")
USER_FILE = os.path.join(SRC_DIR, "auth", "user_pills.json")
FACE_MODEL = os.path.join(SRC_DIR, "models", "mobilefacenet.tflite")
PILL_MODEL = os.path.join(MODELS_DIR, "final_model_finetuned_int8_calibrated.tflite")
LABELS_FILE = os.path.join(MODELS_DIR, "labels.txt")

# -----------------------
# Load / init user data
# -----------------------
if os.path.exists(ENC_FILE):
    with open(ENC_FILE, "rb") as f:
        encodings_data = pickle.load(f)
else:
    encodings_data = {}

if os.path.exists(USER_FILE):
    with open(USER_FILE, "r") as f:
        user_pills = json.load(f)
else:
    user_pills = {}

# -----------------------
# Face detector + embedding model
# -----------------------
mp_face = mp.solutions.face_detection
detector = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.7)

face_interpreter = tflite.Interpreter(model_path=FACE_MODEL)
face_interpreter.allocate_tensors()
f_input = face_interpreter.get_input_details()[0]
f_output = face_interpreter.get_output_details()[0]
f_input_idx, f_output_idx = f_input["index"], f_output["index"]
_, F_H, F_W, _ = f_input["shape"]

def get_embedding(face_img):
    img = cv2.resize(face_img, (F_W, F_H))
    img = np.expand_dims(img.astype(np.float32) / 255.0, axis=0)
    face_interpreter.set_tensor(f_input_idx, img)
    face_interpreter.invoke()
    return face_interpreter.get_tensor(f_output_idx)[0]

def detect_face(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = detector.process(rgb)
    if not results.detections:
        return None
    det = results.detections[0].location_data.relative_bounding_box
    h, w, _ = frame.shape
    x, y, ww, hh = int(det.xmin * w), int(det.ymin * h), int(det.width * w), int(det.height * h)
    face_crop = frame[y:y+hh, x:x+ww]
    return face_crop if face_crop.size > 0 else None

def recognize_user(frame, threshold=0.4):
    face_crop = detect_face(frame)
    if face_crop is None:
        return None
    emb = get_embedding(face_crop)
    best_user, best_score = None, -1
    for user, stored_emb in encodings_data.items():
        stored_emb = np.array(stored_emb)
        score = np.dot(emb, stored_emb) / (np.linalg.norm(emb) * np.linalg.norm(stored_emb))
        if score > best_score:
            best_user, best_score = user, score
    if best_score > threshold:
        return best_user
    return None

# -----------------------
# Pill classifier
# -----------------------
pill_model = TFLiteModel(model_path=PILL_MODEL, labels_path=LABELS_FILE)

def classify_pill(frame):
    res = pill_model.predict_from_frame(frame, top_k=1)
    top = res["topk"][0]
    return top["label"], top["confidence"]

# -----------------------
# Servo setup with pigpio (direct pulse widths)
# -----------------------
SERVO_PINS = {"Paracetamol": 18, "Ibuprofen": 19}
pi = pigpio.pi()
if not pi.connected:
    raise SystemExit("Start pigpiod first: sudo systemctl start pigpiod")

def set_servo(pill, pulse):
    """Directly set servo pulse width in µs (500–2500)."""
    if pill not in SERVO_PINS:
        return
    pin = SERVO_PINS[pill]
    pi.set_servo_pulsewidth(pin, pulse)
    logger.debug(f"{pill}: pulse {pulse} µs")

def dispense_pill(pill):
    logger.info(f"Dispensing {pill}...")
    set_servo(pill, 2000)   # push
    time.sleep(1)
    set_servo(pill, 1000)   # return
    time.sleep(0.5)
    pi.set_servo_pulsewidth(SERVO_PINS[pill], 0)  # release
    logger.success(f"{pill} dispensed.")

def cleanup_servos():
    for pin in SERVO_PINS.values():
        pi.set_servo_pulsewidth(pin, 0)
    pi.stop()
    logger.info("Servos released.")

# -----------------------
# PiCam capture (auto-detect rpicam/libcamera)
# -----------------------
def capture_picam_frame():
    tmp_file = os.path.join(DEBUG_DIR, "pill.jpg")
    cmd = None
    if shutil.which("rpicam-still"):
        cmd = ["rpicam-still", "-o", tmp_file, "-n", "--width", "640", "--height", "480", "-t", "1000"]
    elif shutil.which("libcamera-jpeg"):
        cmd = ["libcamera-jpeg", "-o", tmp_file, "-n", "--width", "640", "--height", "480"]
    else:
        logger.error("No PiCam capture tool found (install rpicam-apps or libcamera-apps)")
        return None
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        frame = cv2.imread(tmp_file)
        if frame is None:
            raise RuntimeError("cv2 failed to read PiCam frame")
        logger.info(f"Saved pill snapshot: {tmp_file}")
        return frame
    except Exception as e:
        logger.error(f"PiCam capture failed: {e}")
        return None

# -----------------------
# USB camera auto-detect
# -----------------------
def open_usb_camera():
    for idx in [0, 1]:
        cap = cv2.VideoCapture(f"/dev/video{idx}")
        ret, frame = cap.read()
        if ret and frame is not None:
            logger.info(f"Using USB camera at /dev/video{idx}")
            return cap
        cap.release()
    logger.error("No working USB camera found!")
    return None

# -----------------------
# Enrollment
# -----------------------
def enroll_user():
    name = input("Enter new username: ").strip()
    pill = input("Assign pill (Paracetamol/Ibuprofen): ").strip()
    if pill not in SERVO_PINS:
        logger.error("Invalid pill! Only Paracetamol/Ibuprofen allowed.")
        return
    cap = open_usb_camera()
    if cap is None:
        return
    logger.info("Show your face to enroll...")
    embeddings = []
    count = 0
    while len(embeddings) < 5:
        ret, frame = cap.read()
        if not ret:
            break
        face_crop = detect_face(frame)
        if face_crop is not None:
            emb = get_embedding(face_crop)
            embeddings.append(emb)
            count += 1
            snapshot_path = os.path.join(DEBUG_DIR, f"enroll_{name}_{count}.jpg")
            cv2.imwrite(snapshot_path, face_crop)
            logger.info(f"Captured embedding {len(embeddings)}/5 -> {snapshot_path}")
            time.sleep(0.5)
    cap.release()
    if embeddings:
        avg_emb = np.mean(embeddings, axis=0)
        encodings_data[name] = avg_emb
        user_pills[name] = pill
        with open(ENC_FILE, "wb") as f:
            pickle.dump(encodings_data, f)
        with open(USER_FILE, "w") as f:
            json.dump(user_pills, f, indent=2)
        logger.success(f"User {name} enrolled with pill {pill}")
    else:
        logger.error("Enrollment failed, no face detected.")

# -----------------------
# Authentication + dispense
# -----------------------
def authenticate_and_dispense():
    cap = open_usb_camera()
    if cap is None:
        return
    logger.info("Waiting for user...")
    user = None
    frame_to_save = None
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        candidate = recognize_user(frame, threshold=0.4)
        if candidate:
            user = candidate
            frame_to_save = frame.copy()
            logger.success(f"User recognized: {user}")
            break
    cap.release()
    if not user:
        logger.error("Authentication failed!")
        return
    if frame_to_save is not None:
        face_path = os.path.join(DEBUG_DIR, f"auth_{user}.jpg")
        cv2.imwrite(face_path, frame_to_save)
        logger.info(f"Saved face snapshot: {face_path}")

    pill = user_pills[user]
    dispense_pill(pill)

    logger.info("Capturing dispensed pill with PiCam...")
    frame = capture_picam_frame()
    if frame is None:
        return
    predicted, conf = classify_pill(frame)
    if predicted == pill:
        logger.success(f"✅ Correct pill dispensed for {user}: {pill}")
    else:
        logger.warning(f"❌ Mismatch! Expected {pill}, got {predicted} (conf {conf:.2f})")

# -----------------------
# Main
# -----------------------
if __name__ == "__main__":
    try:
        mode = input("Choose mode: [enroll/auth] ").strip().lower()
        if mode == "enroll":
            enroll_user()
        elif mode == "auth":
            authenticate_and_dispense()
        else:
            logger.error("Invalid option!")
    finally:
        cleanup_servos()

