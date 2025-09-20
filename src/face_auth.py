#!/usr/bin/env python3
"""
face_auth.py (Mediapipe-based with pill mapping)

- Enroll a user with a username + pill name
- Authenticate a user live from webcam
- Each user is mapped to the pill they are allowed to take
"""

import os, time, pickle, json, argparse, logging
from typing import Dict, List, Tuple, Optional
import cv2, numpy as np

try:
    import mediapipe as mp
except Exception as e:
    raise RuntimeError("Install mediapipe: pip install mediapipe") from e

mp_face_detection = mp.solutions.face_detection

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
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
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened(): raise RuntimeError("Camera not available")
    for _ in range(5): cap.read(); time.sleep(0.05)
    ret,frame = cap.read(); cap.release()
    if not ret: raise RuntimeError("Failed to capture frame")
    return frame

def detect_faces(detector, frame_bgr):
    rgb=cv2.cvtColor(frame_bgr,cv2.COLOR_BGR2RGB)
    results=detector.process(rgb); boxes=[]
    if results and results.detections:
        h,w,_=frame_bgr.shape
        for det in results.detections:
            b=det.location_data.relative_bounding_box
            x,y=int(b.xmin*w),int(b.ymin*h)
            bw,bh=int(b.width*w),int(b.height*h)
            boxes.append((x,y,bw,bh))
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
    with mp_face_detection.FaceDetection(0,0.5) as det:
        boxes=detect_faces(det,frame)
    if not boxes: return False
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
    start=time.time()
    db=load_db()
    mapping=load_map()
    
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera.")

    with mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as detector:
        while time.time() - start < timeout:
            ret, frame = cap.read()
            if not ret:
                logging.error("Failed to grab frame from camera.")
                break

            boxes = detect_faces(detector, frame)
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
                cap.release()
                if show_preview:
                    cv2.destroyAllWindows()
                return True, best_user, pill, best_score

    cap.release()
    if show_preview:
        cv2.destroyAllWindows()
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
