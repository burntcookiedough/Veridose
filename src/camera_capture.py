#!/usr/bin/env python3
"""
face_auth.py (Mediapipe-based)

Lightweight face enrollment & authentication for Veri-Dose.

Usage examples (run from src/):

  # Enroll from image file:
  python face_auth.py enroll --username patientA --image ../samples/patientA1.jpg

  # Enroll from webcam (5 captures, camera index 0):
  python face_auth.py enroll --username patientA --capture --num-captures 5 --camera-index 0

  # Authenticate live from webcam for up to 10 seconds (show preview):
  python face_auth.py auth --timeout 10 --camera-index 0 --show

  # List enrolled users:
  python face_auth.py list

  # Remove a user:
  python face_auth.py remove --username patientA

Notes:
 - Requires: pip install mediapipe opencv-python numpy
 - If camera_capture.py exists in the same folder it will be used for captures; otherwise OpenCV is used.
 - Embeddings are simple deterministic vectors (resize+flatten+L2). For higher accuracy, replace embed_face() with a TFLite embedding model.
"""

from __future__ import annotations
import os
import time
import pickle
import logging
import argparse
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np

# Try to import camera_capture (optional)
try:
    import camera_capture
except Exception:
    camera_capture = None

# Mediapipe
try:
    import mediapipe as mp
except Exception as e:
    raise RuntimeError("mediapipe is required. Install with: pip install mediapipe") from e

mp_face_detection = mp.solutions.face_detection

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
AUTH_DIR = os.path.join(SCRIPT_DIR, "auth")
os.makedirs(AUTH_DIR, exist_ok=True)
ENC_PATH = os.path.join(AUTH_DIR, "encodings.pkl")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# ----------------------
# Persistence helpers
# ----------------------
def load_db() -> Dict[str, List[np.ndarray]]:
    """Load encodings DB. Returns dict username -> list of numpy arrays."""
    if not os.path.isfile(ENC_PATH):
        return {}
    with open(ENC_PATH, "rb") as f:
        raw = pickle.load(f)
    db: Dict[str, List[np.ndarray]] = {}
    for user, enc_list in raw.items():
        # ensure numpy arrays
        db[user] = [np.asarray(e, dtype=np.float32) for e in enc_list]
    return db


def save_db(db: Dict[str, List[np.ndarray]]):
    """Save encodings DB to disk (pickle)."""
    # convert numpy arrays to lists for safer pickle portability
    serial = {user: [e.tolist() for e in encs] for user, encs in db.items()}
    with open(ENC_PATH, "wb") as f:
        pickle.dump(serial, f)
    logging.info("Saved encodings DB to %s (users=%d)", ENC_PATH, len(db))


# ----------------------
# Camera capture fallback
# ----------------------
def capture_frame_fallback(camera_index: int = 0, width: int = 640, height: int = 480, warmup_frames: int = 5):
    """Capture one frame using camera_capture if available, else OpenCV VideoCapture."""
    if camera_capture is not None:
        # call capture_image(save=False) and return frame
        _, frame = camera_capture.capture_image(save=False, camera_index=camera_index, width=width, height=height, warmup_frames=warmup_frames)
        return frame
    # fallback using cv2
    cap = cv2.VideoCapture(camera_index)
    if not cap or not cap.isOpened():
        raise RuntimeError(f"Unable to open camera index {camera_index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    # warmup
    for _ in range(warmup_frames):
        cap.read()
        time.sleep(0.05)
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        raise RuntimeError("Failed to capture frame from camera")
    return frame


# ----------------------
# Face detection & embedding
# ----------------------
def detect_faces_with_detector(detector, frame_bgr):
    """
    Given an instantiated Mediapipe FaceDetection object and a BGR frame,
    returns list of bounding boxes (x, y, w, h) in pixel coordinates.
    """
    if frame_bgr is None:
        return []
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    results = detector.process(rgb)
    boxes = []
    if not results or not results.detections:
        return boxes
    h, w, _ = frame_bgr.shape
    for det in results.detections:
        bbox = det.location_data.relative_bounding_box
        x = int(max(0, bbox.xmin) * w)
        y = int(max(0, bbox.ymin) * h)
        bw = int(max(1, bbox.width) * w)
        bh = int(max(1, bbox.height) * h)
        # clip
        if x + bw > w:
            bw = w - x
        if y + bh > h:
            bh = h - y
        boxes.append((x, y, bw, bh))
    return boxes


def extract_face_crop(frame_bgr, box: Tuple[int, int, int, int], expand: float = 0.15):
    """
    Extract face crop from frame using bounding box (x,y,w,h).
    'expand' increases box size by fraction to include margin.
    """
    x, y, w_box, h_box = box
    h, W, _ = frame_bgr.shape
    pad_w = int(w_box * expand)
    pad_h = int(h_box * expand)
    x0 = max(0, x - pad_w)
    y0 = max(0, y - pad_h)
    x1 = min(W, x + w_box + pad_w)
    y1 = min(h, y + h_box + pad_h)
    crop = frame_bgr[y0:y1, x0:x1]
    return crop


def embed_face(face_bgr, size: int = 128) -> np.ndarray:
    """
    Create a deterministic embedding vector for a face crop.
    Current implementation: resize RGB crop -> flatten -> standardize -> L2-normalize.
    (Simple, consistent; replace with a TFLite embedding model for production accuracy.)
    """
    if face_bgr is None or face_bgr.size == 0:
        raise ValueError("Empty face image provided to embed_face")
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(face_rgb, (size, size), interpolation=cv2.INTER_AREA)
    vec = face_resized.astype(np.float32).flatten()
    # Standardize (zero mean, unit variance) then L2 normalize
    mean = np.mean(vec)
    std = np.std(vec) + 1e-10
    vec = (vec - mean) / std
    norm = np.linalg.norm(vec) + 1e-10
    vec = vec / norm
    return vec.astype(np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two normalized vectors (higher is more similar)."""
    if a is None or b is None:
        return -1.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


# ----------------------
# Enrollment
# ----------------------
def enroll_from_image(username: str, image_path: str, min_face_size_px: int = 20) -> int:
    """Enroll first detected face from an image file. Returns number of encodings added (0/1)."""
    if not os.path.isfile(image_path):
        raise FileNotFoundError(image_path)
    frame = cv2.imread(image_path)
    if frame is None:
        raise RuntimeError(f"cv2 failed to read {image_path}")
    with mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as detector:
        boxes = detect_faces_with_detector(detector, frame)
    if not boxes:
        logging.warning("No face detected in image: %s", image_path)
        return 0
    # choose largest face (in case multiple)
    boxes_sorted = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    box = boxes_sorted[0]
    if box[2] < min_face_size_px or box[3] < min_face_size_px:
        logging.warning("Detected face is very small; skipping enrollment.")
        return 0
    crop = extract_face_crop(frame, box)
    enc = embed_face(crop)
    db = load_db()
    db.setdefault(username, []).append(enc)
    save_db(db)
    logging.info("Enrolled user '%s' from image %s", username, image_path)
    return 1


def enroll_from_webcam(username: str, num_captures: int = 3, camera_index: int = 0, wait_between: float = 0.7, warmup_frames: int = 5) -> int:
    """Capture multiple frames from webcam and enroll encodings. Returns count added."""
    db = load_db()
    db.setdefault(username, [])
    added = 0
    logging.info("Starting webcam enrollment for '%s' (captures=%d). Look at the camera.", username, num_captures)
    with mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as detector:
        for i in range(num_captures):
            try:
                frame = capture_frame_fallback(camera_index=camera_index, warmup_frames=warmup_frames)
            except Exception as e:
                logging.error("Camera capture failed: %s", e)
                break
            boxes = detect_faces_with_detector(detector, frame)
            if not boxes:
                logging.warning("No face detected in capture %d/%d", i + 1, num_captures)
            else:
                # if multiple faces detected, pick largest; if >1 face present, warn and skip that capture to avoid wrong enrollment
                if len(boxes) > 1:
                    logging.warning("Multiple faces detected in capture %d; skipping to avoid wrong enrollment.", i + 1)
                else:
                    crop = extract_face_crop(frame, boxes[0])
                    enc = embed_face(crop)
                    db[username].append(enc)
                    added += 1
                    logging.info("Captured encoding %d/%d", added, num_captures)
            time.sleep(wait_between)
    save_db(db)
    logging.info("Enrollment complete for '%s' — %d encodings added.", username, added)
    return added


# ----------------------
# Authentication
# ----------------------
def authenticate_frame(frame_bgr, threshold: float = 0.6) -> Tuple[bool, Optional[str], Optional[float]]:
    """
    Attempt authentication on a single frame.
    Returns (matched_bool, username_or_None, best_score_or_None).
    """
    db = load_db()
    if not db:
        return False, None, None
    with mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as detector:
        boxes = detect_faces_with_detector(detector, frame_bgr)
    if not boxes:
        return False, None, None
    # choose largest face
    boxes_sorted = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    crop = extract_face_crop(frame_bgr, boxes_sorted[0])
    enc = embed_face(crop)
    best_user = None
    best_score = -1.0
    for user, enc_list in db.items():
        for stored in enc_list:
            score = cosine_similarity(enc, np.asarray(stored, dtype=np.float32))
            if score > best_score:
                best_score = score
                best_user = user
    if best_user is not None and best_score >= threshold:
        return True, best_user, float(best_score)
    return False, None, float(best_score) if best_score >= 0 else None


def authenticate_webcam(timeout: float = 10.0, threshold: float = 0.6, camera_index: int = 0, show: bool = False):
    """Attempt to authenticate via webcam for up to timeout seconds. Returns (matched,user,score) or (False,None,None)."""
    logging.info("Starting live authentication (timeout=%.1fs, camera=%d)", timeout, camera_index)
    start = time.time()
    # Reuse a detector so we don't re-create for every frame
    detector = mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)
    try:
        while True:
            try:
                frame = capture_frame_fallback(camera_index=camera_index)
            except Exception as e:
                logging.error("Camera capture failed: %s", e)
                break
            # detect & draw if requested
            boxes = detect_faces_with_detector(detector, frame)
            match, user, score = False, None, None
            if boxes:
                # pick largest
                boxes_sorted = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
                crop = extract_face_crop(frame, boxes_sorted[0])
                enc = embed_face(crop)
                # compare to db
                db = load_db()
                best_user, best_score = None, -1.0
                for u, enc_list in db.items():
                    for stored in enc_list:
                        sc = cosine_similarity(enc, np.asarray(stored, dtype=np.float32))
                        if sc > best_score:
                            best_score = sc
                            best_user = u
                if best_user is not None and best_score >= threshold:
                    match, user, score = True, best_user, float(best_score)
            if show:
                # draw boxes & label
                for (x, y, w_box, h_box) in boxes:
                    cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)
                if match:
                    cv2.putText(frame, f"{user} ({score:.2f})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                cv2.imshow("Auth (press q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if match:
                logging.info("Authenticated %s (score=%.4f)", user, score)
                if show:
                    cv2.destroyAllWindows()
                return True, user, score
            if (time.time() - start) > timeout:
                break
        if show:
            cv2.destroyAllWindows()
    finally:
        detector.close()
    logging.info("Authentication timed out or no match found.")
    return False, None, None


# ----------------------
# CLI
# ----------------------
def _parse_args():
    p = argparse.ArgumentParser(description="Face auth (Mediapipe backend)")
    sub = p.add_subparsers(dest="cmd", required=True)

    # enroll
    e = sub.add_parser("enroll", help="Enroll user (image or webcam)")
    e.add_argument("--username", required=True, help="Username to enroll")
    g = e.add_mutually_exclusive_group(required=True)
    g.add_argument("--image", type=str, help="Path to image file")
    g.add_argument("--capture", action="store_true", help="Capture from webcam for enrollment")
    e.add_argument("--num-captures", type=int, default=3, help="Number of webcam captures (if using --capture)")
    e.add_argument("--camera-index", type=int, default=0, help="Camera index for webcam")

    # auth
    a = sub.add_parser("auth", help="Authenticate live from webcam")
    a.add_argument("--timeout", type=float, default=10.0, help="Seconds to search for a match")
    a.add_argument("--threshold", type=float, default=0.6, help="Cosine similarity threshold (higher = stricter)")
    a.add_argument("--camera-index", type=int, default=0, help="Camera index")
    a.add_argument("--show", action="store_true", help="Show preview window during authentication")

    # list
    sub.add_parser("list", help="List enrolled users and count of encodings")

    # remove
    r = sub.add_parser("remove", help="Remove a user")
    r.add_argument("--username", required=True, help="Username to remove from DB")

    return p.parse_args()


def main():
    args = _parse_args()
    if args.cmd == "enroll":
        if args.image:
            added = enroll_from_image(args.username, args.image)
            if added > 0:
                logging.info("Enrollment successful: %d encoding(s) added.", added)
            else:
                logging.warning("No encoding added (no face found).")
        elif args.capture:
            added = enroll_from_webcam(args.username, num_captures=args.num_captures, camera_index=args.camera_index)
            logging.info("Enrollment finished: %d encoding(s) added.", added)
        return

    if args.cmd == "auth":
        matched, user, score = authenticate_webcam(timeout=args.timeout, threshold=args.threshold, camera_index=args.camera_index, show=args.show)
        if matched:
            print("AUTHENTICATED", user, score)
        else:
            print("NOT_AUTHENTICATED")
        return

    if args.cmd == "list":
        db = load_db()
        if not db:
            print("No users enrolled.")
            return
        for user, encs in db.items():
            print(f"{user}: {len(encs)} encoding(s)")
        return

    if args.cmd == "remove":
        db = load_db()
        if args.username in db:
            del db[args.username]
            save_db(db)
            print("Removed user", args.username)
        else:
            print("User not found:", args.username)
        return


if __name__ == "__main__":
    main()
