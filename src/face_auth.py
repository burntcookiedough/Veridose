#!/usr/bin/env python3
"""
face_auth.py (MediaPipe backend)

Lightweight face enrollment & authentication for Veri-Dose.

Usage (run from src/):
  # Enroll from webcam (5 captures) with preview
  python face_auth.py enroll --username patientA --capture --num-captures 5 --camera-index 0 --show

  # Enroll from image file
  python face_auth.py enroll --username patientA --image ../samples/patientA1.jpg --embed-model models/mobilefacenet.tflite

  # Authenticate live from webcam (timeout 10s)
  python face_auth.py auth --timeout 10 --threshold 0.6 --camera-index 0 --show --embed-model models/mobilefacenet.tflite

  # List enrolled users
  python face_auth.py list

  # Remove an enrolled user
  python face_auth.py remove --username patientA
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

# Optional camera helper (if you have a camera_capture.py)
try:
    import camera_capture  # type: ignore
except Exception:
    camera_capture = None

# MediaPipe
try:
    import mediapipe as mp
except Exception as e:
    raise RuntimeError("mediapipe is required. Install: pip install mediapipe") from e

mp_face_detection = mp.solutions.face_detection

# constants & paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
AUTH_DIR = os.path.join(SCRIPT_DIR, "auth")
os.makedirs(AUTH_DIR, exist_ok=True)
ENC_PATH = os.path.join(AUTH_DIR, "encodings.pkl")

# Defaults for embedder detection
DEFAULT_EMBED_MODEL_CANDIDATES = [
    os.path.normpath(os.path.join(SCRIPT_DIR, os.pardir, "models", "mobilefacenet.tflite")),
    os.path.normpath(os.path.join(SCRIPT_DIR, os.pardir, "models", "mobilefacenet_112.tflite")),
    os.path.normpath(os.path.join(SCRIPT_DIR, "models", "mobilefacenet.tflite")),
    os.path.normpath("/mnt/data/mobilefacenet.tflite"),
]

GLOBAL_EMBEDDER = None
FORCE_LEGACY_EMBED = os.environ.get("FACE_AUTH_USE_LEGACY", "0") in ("1", "true", "True", "yes")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# -----------------------
# TFLite interpreter helper (prefers tflite_runtime then tensorflow)
# -----------------------
def make_interpreter(model_path: str, num_threads: int = 1):
    try:
        import tflite_runtime.interpreter as tflite_rt  # type: ignore
        Interpreter = tflite_rt.Interpreter
        logging.info("Using tflite_runtime.Interpreter for embedder")
        return Interpreter(model_path=model_path, num_threads=num_threads)
    except Exception:
        try:
            from tensorflow.lite.python.interpreter import Interpreter  # type: ignore
            logging.info("Using tensorflow.lite.Interpreter for embedder")
            return Interpreter(model_path=model_path, num_threads=num_threads)
        except Exception as e:
            raise RuntimeError("Failed to import tflite_runtime or tensorflow for TFLite interpreter") from e


# -----------------------
# MobileFaceNet TFLite embedder
# -----------------------
class MobileFaceNetEmbedder:
    def __init__(self, model_path: str, num_threads: int = 1, preprocess_mode: str = "mobilenet"):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(model_path)
        self.model_path = model_path
        self.interpreter = make_interpreter(model_path, num_threads=num_threads)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.input_index = self.input_details[0]["index"]
        self.input_shape = tuple(int(x) for x in self.input_details[0]["shape"])
        self.input_dtype = np.dtype(self.input_details[0]["dtype"])
        self.input_quant = tuple(self.input_details[0].get("quantization", (0.0, 0)))
        self.output_index = self.output_details[0]["index"]
        self.output_dtype = np.dtype(self.output_details[0]["dtype"])
        self.output_quant = tuple(self.output_details[0].get("quantization", (0.0, 0)))
        self.preprocess_mode = preprocess_mode
        logging.info("MobileFaceNet embedder loaded: %s", model_path)

    def _get_hw(self) -> Tuple[int, int]:
        if len(self.input_shape) == 4:
            _, h, w, _ = self.input_shape
        elif len(self.input_shape) == 3:
            h, w, _ = self.input_shape
        else:
            raise RuntimeError("Unexpected embedder input shape: " + str(self.input_shape))
        return int(h), int(w)

    def preprocess(self, face_bgr: np.ndarray) -> np.ndarray:
        if face_bgr is None or face_bgr.size == 0:
            raise ValueError("Empty face image provided to embedder")
        h, w = self._get_hw()
        img = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        img = img.astype(np.float32)
        if self.input_dtype == np.float32:
            if self.preprocess_mode == "mobilenet":
                img = img / 127.5 - 1.0
            elif self.preprocess_mode == "0-1":
                img = img / 255.0
            inp = np.expand_dims(img.astype(np.float32), axis=0)
            return inp
        scale, zero_point = (0.0, 0)
        try:
            scale = float(self.input_quant[0])
            zero_point = int(self.input_quant[1])
        except Exception:
            scale, zero_point = 0.0, 0
        if self.preprocess_mode == "mobilenet":
            float_img = img / 127.5 - 1.0
        elif self.preprocess_mode == "0-1":
            float_img = img / 255.0
        else:
            float_img = img
        if scale == 0:
            qc = np.expand_dims(float_img.astype(self.input_dtype), axis=0)
            return qc
        q = float_img / scale + zero_point
        if np.issubdtype(self.input_dtype, np.integer):
            info = np.iinfo(self.input_dtype)
            q = np.clip(np.round(q), info.min, info.max).astype(self.input_dtype)
        else:
            q = q.astype(self.input_dtype)
        q = np.expand_dims(q, axis=0)
        return q

    def embed_from_bgr(self, face_bgr: np.ndarray) -> np.ndarray:
        inp = self.preprocess(face_bgr)
        self.interpreter.set_tensor(self.input_index, inp)
        self.interpreter.invoke()
        out = self.interpreter.get_tensor(self.output_index)
        if self.output_dtype != np.float32:
            o_scale, o_zp = float(self.output_quant[0]), int(self.output_quant[1])
            if o_scale != 0:
                out = (out.astype(np.float32) - o_zp) * o_scale
            else:
                out = out.astype(np.float32)
        out = np.squeeze(out).flatten()
        norm = np.linalg.norm(out) + 1e-10
        out = out.astype(np.float32) / norm
        return out


# -----------------------
# Persistence helpers
# -----------------------
def load_db() -> Dict[str, List[np.ndarray]]:
    if not os.path.exists(ENC_PATH):
        return {}
    with open(ENC_PATH, "rb") as f:
        raw = pickle.load(f)
    db: Dict[str, List[np.ndarray]] = {}
    for user, enc_list in raw.items():
        db[user] = [np.asarray(e, dtype=np.float32) for e in enc_list]
    return db


def save_db(db: Dict[str, List[np.ndarray]]) -> None:
    serial = {user: [e.tolist() for e in encs] for user, encs in db.items()}
    with open(ENC_PATH, "wb") as f:
        pickle.dump(serial, f)
    logging.info("Saved encodings DB to %s (users=%d)", ENC_PATH, len(db))


# -----------------------
# Camera capture helper
# -----------------------
def capture_frame_fallback(camera_index: int = 0, width: int = 640, height: int = 480, warmup_frames: int = 5):
    if camera_capture is not None and hasattr(camera_capture, "capture_image") and callable(camera_capture.capture_image):
        try:
            res = camera_capture.capture_image(save=False, camera_index=camera_index, width=width, height=height, warmup_frames=warmup_frames)
            if isinstance(res, tuple) and len(res) >= 2:
                return res[1]
            else:
                return res
        except Exception as e:
            logging.warning("camera_capture.capture_image failed: %s — falling back to OpenCV", e)
    cap = cv2.VideoCapture(camera_index)
    if not cap or not cap.isOpened():
        raise RuntimeError(f"Unable to open camera index {camera_index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    for _ in range(warmup_frames):
        cap.read()
        time.sleep(0.03)
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        raise RuntimeError("Failed to capture frame from camera")
    return frame


# -----------------------
# Face detection & embedding utilities
# -----------------------
def detect_faces_with_detector(detector, frame_bgr) -> List[Tuple[int, int, int, int]]:
    boxes: List[Tuple[int, int, int, int]] = []
    if frame_bgr is None:
        return boxes
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    results = detector.process(rgb)
    if not results or not results.detections:
        return boxes
    h, w, _ = frame_bgr.shape
    for d in results.detections:
        bbox = d.location_data.relative_bounding_box
        xmin = int(max(0, bbox.xmin) * w)
        ymin = int(max(0, bbox.ymin) * h)
        bw = int(max(1, bbox.width) * w)
        bh = int(max(1, bbox.height) * h)
        if xmin + bw > w:
            bw = w - xmin
        if ymin + bh > h:
            bh = h - ymin
        boxes.append((xmin, ymin, bw, bh))
    return boxes


def extract_face_crop(frame_bgr, box: Tuple[int, int, int, int], expand: float = 0.15):
    x, y, w_box, h_box = box
    H, W, _ = frame_bgr.shape
    pad_w = int(w_box * expand)
    pad_h = int(h_box * expand)
    x0 = max(0, x - pad_w)
    y0 = max(0, y - pad_h)
    x1 = min(W, x + w_box + pad_w)
    y1 = min(H, y + h_box + pad_h)
    crop = frame_bgr[y0:y1, x0:x1]
    return crop


def _legacy_embed_face(face_bgr, size: int = 128) -> np.ndarray:
    if face_bgr is None or face_bgr.size == 0:
        raise ValueError("Empty face image passed to embed_face")
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(face_rgb, (size, size), interpolation=cv2.INTER_AREA)
    vec = face_resized.astype(np.float32).flatten()
    mean = np.mean(vec)
    std = np.std(vec) + 1e-10
    vec = (vec - mean) / std
    norm = np.linalg.norm(vec) + 1e-10
    vec = vec / norm
    return vec.astype(np.float32)


def embed_face(face_bgr, size: int = 128) -> np.ndarray:
    global GLOBAL_EMBEDDER, FORCE_LEGACY_EMBED
    if face_bgr is None or face_bgr.size == 0:
        raise ValueError("Empty face image provided to embed_face")
    if GLOBAL_EMBEDDER is not None and not FORCE_LEGACY_EMBED:
        try:
            vec = GLOBAL_EMBEDDER.embed_from_bgr(face_bgr)
            return np.asarray(vec, dtype=np.float32)
        except Exception as e:
            logging.warning("MobileFaceNet embedder failed (%s). Falling back to legacy embed.", e)
    return _legacy_embed_face(face_bgr, size=size)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    if a is None or b is None:
        return -1.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


# -----------------------
# Enrollment functions (updated with preview option)
# -----------------------
def enroll_from_image(username: str, image_path: str, min_face_px: int = 20) -> int:
    if not os.path.isfile(image_path):
        raise FileNotFoundError(image_path)
    frame = cv2.imread(image_path)
    if frame is None:
        raise RuntimeError(f"cv2 failed to read image: {image_path}")
    with mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as detector:
        boxes = detect_faces_with_detector(detector, frame)
    if not boxes:
        logging.warning("No face found in %s", image_path)
        return 0
    boxes_sorted = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    box = boxes_sorted[0]
    if box[2] < min_face_px or box[3] < min_face_px:
        logging.warning("Detected face too small - skipping enrollment")
        return 0
    crop = extract_face_crop(frame, box)
    enc = embed_face(crop)
    db = load_db()
    db.setdefault(username, []).append(enc)
    save_db(db)
    logging.info("Enrolled user '%s' from image '%s'", username, image_path)
    return 1


def enroll_from_webcam(username: str, num_captures: int = 3, camera_index: int = 0, wait_between: float = 0.7, warmup_frames: int = 5, show: bool = False, countdown: int = 3) -> int:
    db = load_db()
    db.setdefault(username, [])
    added = 0
    logging.info("Starting webcam enrollment for '%s' (captures=%d). Look at the camera.", username, num_captures)

    # If preview requested, open a persistent video stream and do countdown captures
    if show:
        cap = cv2.VideoCapture(camera_index)
        if not cap or not cap.isOpened():
            raise RuntimeError(f"Unable to open camera index {camera_index}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        # warmup
        for _ in range(warmup_frames):
            cap.read()
            time.sleep(0.03)

        detector = mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)
        try:
            while added < num_captures:
                start_wait = None
                captured_this_round = False
                # keep trying until we capture one encoding for this round
                while not captured_this_round:
                    ret, frame = cap.read()
                    if not ret:
                        logging.error("Camera read failed during preview.")
                        break
                    boxes = detect_faces_with_detector(detector, frame)
                    if boxes:
                        boxes_sorted = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
                        box = boxes_sorted[0]
                        crop = extract_face_crop(frame, box)
                        if start_wait is None:
                            start_wait = time.time()
                        elapsed = time.time() - start_wait
                        remaining = countdown - elapsed
                        # draw box and countdown
                        x, y, w_box, h_box = box
                        cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)
                        if remaining > 0:
                            txt = f"Hold still... {int(np.ceil(remaining))}"
                            cv2.putText(frame, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                        else:
                            # capture now
                            try:
                                enc = embed_face(crop)
                                db[username].append(enc)
                                added += 1
                                captured_this_round = True
                                logging.info("Added encoding %d/%d for '%s'", added, num_captures, username)
                                # small visual feedback
                                cv2.putText(frame, "Captured", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                # show the captured frame for a short moment
                                cv2.imshow("Enroll (press q to cancel)", frame)
                                cv2.waitKey(300)
                            except Exception as e:
                                logging.warning("Embedding failed during capture: %s", e)
                                start_wait = None
                    else:
                        start_wait = None
                        cv2.putText(frame, "No face detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

                    if show:
                        cv2.imshow("Enroll (press q to cancel)", frame)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            logging.info("Enrollment cancelled by user.")
                            captured_this_round = True  # break inner loop
                            break
                # small pause between captures
                time.sleep(wait_between)
            # done capturing
        finally:
            detector.close()
            cap.release()
            cv2.destroyAllWindows()
        save_db(db)
        logging.info("Enrollment complete for '%s' — %d encodings added.", username, added)
        return added

    # Non-preview (previous behavior): capture single frames per iteration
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
                if len(boxes) > 1:
                    logging.warning("Multiple faces detected in capture %d; skipping to avoid wrong enrollment", i + 1)
                else:
                    crop = extract_face_crop(frame, boxes[0])
                    enc = embed_face(crop)
                    db[username].append(enc)
                    added += 1
                    logging.info("Added encoding %d/%d for '%s'", added, num_captures, username)
            time.sleep(wait_between)
    save_db(db)
    logging.info("Enrollment complete for '%s' — %d encodings added.", username, added)
    return added


# -----------------------
# Authentication functions (unchanged)
# -----------------------
def authenticate_frame(frame_bgr, threshold: float = 0.6) -> Tuple[bool, Optional[str], Optional[float]]:
    db = load_db()
    if not db:
        return False, None, None
    with mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as detector:
        boxes = detect_faces_with_detector(detector, frame_bgr)
    if not boxes:
        return False, None, None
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
    return False, None, (float(best_score) if best_score >= 0 else None)


def authenticate_webcam(timeout: float = 10.0, threshold: float = 0.6, camera_index: int = 0, show: bool = False, warmup_frames: int = 3):
    logging.info("Starting live authentication (timeout=%.1fs, camera=%d)", timeout, camera_index)
    start = time.time()
    detector = mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)
    try:
        while True:
            try:
                frame = capture_frame_fallback(camera_index=camera_index, warmup_frames=warmup_frames)
            except Exception as e:
                logging.error("Camera capture failed: %s", e)
                break
            boxes = detect_faces_with_detector(detector, frame)
            match, user, score = False, None, None
            if boxes:
                boxes_sorted = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
                crop = extract_face_crop(frame, boxes_sorted[0])
                enc = embed_face(crop)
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
    logging.info("Authentication timed out / no match found.")
    return False, None, None


# -----------------------
# Embedder initialization helpers
# -----------------------
def find_mobilefacenet_model() -> Optional[str]:
    env_path = os.environ.get("FACE_AUTH_EMBED_MODEL")
    if env_path:
        if os.path.isfile(env_path):
            return env_path
        logging.warning("FACE_AUTH_EMBED_MODEL set but file not found: %s", env_path)
    for cand in DEFAULT_EMBED_MODEL_CANDIDATES:
        if os.path.isfile(cand):
            return cand
    return None


def init_global_embedder(model_path: Optional[str] = None, num_threads: int = 1, force_legacy: bool = False):
    global GLOBAL_EMBEDDER, FORCE_LEGACY_EMBED
    if force_legacy:
        FORCE_LEGACY_EMBED = True
        GLOBAL_EMBEDDER = None
        logging.info("Forced legacy embedding (no MobileFaceNet will be used).")
        return
    if os.environ.get("FACE_AUTH_USE_LEGACY", "0") in ("1", "true", "True", "yes"):
        FORCE_LEGACY_EMBED = True
        GLOBAL_EMBEDDER = None
        logging.info("FACE_AUTH_USE_LEGACY set; using legacy embedding.")
        return
    path = None
    if model_path:
        if os.path.isfile(model_path):
            path = model_path
        else:
            logging.warning("Requested embed model not found: %s", model_path)
    if path is None:
        path = find_mobilefacenet_model()
    if path is None:
        logging.info("No MobileFaceNet model found (embedder will not be used).")
        GLOBAL_EMBEDDER = None
        return
    try:
        GLOBAL_EMBEDDER = MobileFaceNetEmbedder(path, num_threads=num_threads)
        FORCE_LEGACY_EMBED = False
        logging.info("Initialized MobileFaceNet embedder from %s", path)
    except Exception as e:
        logging.warning("Failed to initialize MobileFaceNet embedder (%s). Falling back to legacy embedding.", e)
        GLOBAL_EMBEDDER = None


# try to auto-init embedder (best-effort)
try:
    if not FORCE_LEGACY_EMBED:
        default_path = find_mobilefacenet_model()
        if default_path:
            try:
                init_global_embedder(default_path, num_threads=1, force_legacy=False)
            except Exception:
                pass
except Exception:
    pass


# -----------------------
# CLI
# -----------------------
def _parse_args():
    p = argparse.ArgumentParser(description="Face auth (MediaPipe backend)")
    sub = p.add_subparsers(dest="cmd", required=True)

    # enroll
    e = sub.add_parser("enroll", help="Enroll user (image or webcam)")
    e.add_argument("--username", required=True, help="Username to enroll")
    g = e.add_mutually_exclusive_group(required=True)
    g.add_argument("--image", type=str, help="Path to image file for enrollment")
    g.add_argument("--capture", action="store_true", help="Capture from webcam to enroll")
    e.add_argument("--num-captures", type=int, default=3, help="Number of webcam captures (if using --capture)")
    e.add_argument("--camera-index", type=int, default=0, help="Camera index for webcam")
    e.add_argument("--embed-model", type=str, default=None, help="Path to MobileFaceNet .tflite to use for embeddings")
    e.add_argument("--embed-threads", type=int, default=1, help="Num threads for MobileFaceNet TFLite interpreter")
    e.add_argument("--use-legacy-embed", action="store_true", help="Force legacy (flatten) embedding for this enroll run")
    e.add_argument("--show", action="store_true", help="Show preview window during enrollment")
    e.add_argument("--countdown", type=int, default=3, help="Seconds to hold still before each capture when using --show")

    # auth
    a = sub.add_parser("auth", help="Authenticate live from webcam")
    a.add_argument("--timeout", type=float, default=10.0, help="Seconds to search for a match")
    a.add_argument("--threshold", type=float, default=0.60, help="Cosine similarity threshold (higher = stricter)")
    a.add_argument("--camera-index", type=int, default=0, help="Camera index")
    a.add_argument("--show", action="store_true", help="Show preview window during authentication")
    a.add_argument("--embed-model", type=str, default=None, help="Path to MobileFaceNet .tflite to use for embeddings")
    a.add_argument("--embed-threads", type=int, default=1, help="Num threads for MobileFaceNet TFLite interpreter")
    a.add_argument("--use-legacy-embed", action="store_true", help="Force legacy (flatten) embedding for this auth run")

    # list
    sub.add_parser("list", help="List enrolled users and encoding counts")

    # remove
    r = sub.add_parser("remove", help="Remove a user from DB")
    r.add_argument("--username", required=True, help="Username to remove")

    return p.parse_args()


def main():
    args = _parse_args()
    if args.cmd == "enroll":
        if getattr(args, "use_legacy_embed", False):
            init_global_embedder(model_path=None, force_legacy=True)
        else:
            init_global_embedder(model_path=getattr(args, "embed_model", None), num_threads=getattr(args, "embed_threads", 1), force_legacy=False)

        if getattr(args, "image", None):
            added = enroll_from_image(args.username, args.image)
            if added > 0:
                logging.info("Enrollment successful (%d encoding(s) added).", added)
            else:
                logging.warning("No encoding added (no face found).")
        elif getattr(args, "capture", False):
            added = enroll_from_webcam(args.username, num_captures=args.num_captures, camera_index=args.camera_index, show=getattr(args, "show", False), countdown=getattr(args, "countdown", 3))
            logging.info("Enrollment finished: %d encoding(s) added.", added)
        return

    if args.cmd == "auth":
        if getattr(args, "use_legacy_embed", False):
            init_global_embedder(model_path=None, force_legacy=True)
        else:
            init_global_embedder(model_path=getattr(args, "embed_model", None), num_threads=getattr(args, "embed_threads", 1), force_legacy=False)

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
