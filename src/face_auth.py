#!/usr/bin/env python3
"""
face_auth.py (OpenCV-based with pill mapping)

- Enroll a user with a username + pill name
- Authenticate a user live from webcam
- Each user is mapped to the pill they are allowed to take
"""

import os, time, pickle, json, argparse, logging, subprocess, tempfile
from camera_lock import camera_lock
from typing import Dict, List, Tuple, Optional
import cv2, numpy as np

# Use OpenCV's Haar cascade for face detection
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

AUTH_DIR = os.path.join(SCRIPT_DIR, "auth")
os.makedirs(AUTH_DIR, exist_ok=True)
ENC_PATH = os.path.join(AUTH_DIR, "encodings.pkl")
MAP_PATH = os.path.join(AUTH_DIR, "user_pills.json")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ----------------------
# Helpers
# ----------------------
def load_db() -> Dict[str, List[np.ndarray]]:
    if not os.path.isfile(ENC_PATH):
        return {}
    with open(ENC_PATH, "rb") as f:
        raw = pickle.load(f)
    return {u:[np.asarray(e,dtype=np.float32) for e in encs] for u,encs in raw.items()}

def save_db(db: Dict[str, List[np.ndarray]]):
    serial = {u:[e.tolist() for e in encs] for u,encs in db.items()}
    with open(ENC_PATH,"wb") as f: pickle.dump(serial,f)

def load_map() -> Dict[str,str]:
    if not os.path.isfile(MAP_PATH): return {}
    with open(MAP_PATH,"r") as f: return json.load(f)

def save_map(m: Dict[str,str]):
    with open(MAP_PATH,"w") as f: json.dump(m,f,indent=2)

def capture_frame(camera_index:int=0) -> np.ndarray:
    """Capture one frame from camera using rpicam-still."""
    with camera_lock:
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmpfile:
            temp_path = tmpfile.name
        
        try:
            # Command to capture an image with rpicam-still
            command = [
                "rpicam-still",
                "-o", temp_path,
                "-t", "500",  # 500ms timeout
                "-n"  # No preview
            ]
            
            # Execute the command
            subprocess.run(command, check=True, capture_output=True, text=True)
            
            # Read the captured image
            frame = cv2.imread(temp_path)
            if frame is None:
                raise RuntimeError("Failed to read captured image from temporary file.")
                
            return frame

        except FileNotFoundError:
            raise RuntimeError("rpicam-still command not found. Make sure rpicam-apps is installed.")
        except subprocess.CalledProcessError as e:
            error_message = f"rpicam-still failed with exit code {e.returncode}\nStderr: {e.stderr}"
            logging.error(error_message)
            raise RuntimeError(error_message)
        finally:
            # Clean up the temporary file
            if os.path.exists(temp_path):
                os.remove(temp_path)

def detect_faces(frame_bgr):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                          minSize=(80, 80), flags=cv2.CASCADE_SCALE_IMAGE)
    boxes = [(x, y, w, h) for (x, y, w, h) in faces]
    return boxes

def crop_face(frame, box):
    x,y,w,h=box
    return frame[max(0,y):y+h, max(0,x):x+w]

def embed_face(face,size:int=128)->np.ndarray:
    face=cv2.cvtColor(face,cv2.COLOR_BGR2RGB)
    face=cv2.resize(face,(size,size))
    v=face.astype(np.float32).flatten()
    v=(v-np.mean(v))/(np.std(v)+1e-10)
    v=v/(np.linalg.norm(v)+1e-10)
    return v.astype(np.float32)

def cosine_similarity(a,b): return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-10))

# ----------------------
# Enroll
# ----------------------
def enroll(username:str,pill:str,image:Optional[str]=None,camera_index:int=0):
    frame=cv2.imread(image) if image else capture_frame(camera_index)
    boxes=detect_faces(frame)
    if not boxes: 
        logging.warning("No face detected for enrollment")
        return False
    box=max(boxes,key=lambda b:b[2]*b[3])
    enc=embed_face(crop_face(frame,box))
    db=load_db(); db.setdefault(username,[]).append(enc); save_db(db)
    mapping=load_map(); mapping[username]=pill; save_map(mapping)
    logging.info("Enrolled %s with pill %s",username,pill)
    return True

# ----------------------
# Authenticate
# ----------------------
def authenticate(camera_index:int=0,threshold:float=0.6,timeout:float=10, show_preview: bool = False):
    logging.info("Starting authentication...")
    start=time.time()
    db=load_db()
    mapping=load_map()

    while time.time() - start < timeout:
        try:
            logging.info("Capturing frame...")
            frame = capture_frame(camera_index=camera_index)
            logging.info("Frame captured successfully.")
        except Exception as e:
            logging.error(f"Error capturing frame: {e}")
            return False, None, None, None

        boxes = detect_faces(frame)
        best_user, best_score, pill = None, -1, None
        match_found = False

        if boxes:
            box = max(boxes, key=lambda b: b[2] * b[3])
            enc = embed_face(crop_face(frame, box))
            
            for u, encs in db.items():
                for s in encs:
                    sc = cosine_similarity(enc, s)
                    if sc > best_score:
                        best_score, best_user = sc, u
            
            if best_user and best_score >= threshold:
                pill = mapping.get(best_user)
                match_found = True
                logging.info(f"Match found: {best_user} with score {best_score}")
                if show_preview:
                    x, y, w, h = box
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    label = f"{best_user} ({best_score:.2f})"
                    cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        if show_preview:
            cv2.imshow("Authentication", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        if match_found:
            if show_preview:
                cv2.destroyAllWindows()
            logging.info("Authentication successful.")
            return True, best_user, pill, best_score

    if show_preview:
        cv2.destroyAllWindows()
    logging.info("Authentication timed out.")
    return False, None, None, None

# ----------------------
# CLI
# ----------------------
def main():
    ap=argparse.ArgumentParser()
    sub=ap.add_subparsers(dest="cmd",required=True)
    e=sub.add_parser("enroll"); e.add_argument("--username",required=True); e.add_argument("--pill",required=True); g=e.add_mutually_exclusive_group(required=True)
    g.add_argument("--image"); g.add_argument("--camera",action="store_true")
    a=sub.add_parser("auth"); a.add_argument("--timeout",type=float,default=10)
    a.add_argument("--show", action="store_true", help="Show camera preview during authentication.")
    args=ap.parse_args()

    if args.cmd=="enroll":
        ok=enroll(args.username,args.pill,image=args.image if args.image else None,camera_index=0)
        print("ENROLL_OK" if ok else "ENROLL_FAIL")
    if args.cmd=="auth":
        m,u,p,s=authenticate(timeout=args.timeout, show_preview=args.show)
        if m: print("AUTH_OK",u,p,s)
        else: print("AUTH_FAIL")

if __name__=="__main__":
    main()
