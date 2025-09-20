#!/usr/bin/env python3
"""
camera_capture.py

Handles:
 - Capturing pill image (real or simulated)
 - Calling servo to dispense
 - Verifying pill via InferenceTFLite
"""

import os, time, logging, cv2, random, glob
import inference_tflite

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Detect if we are running on Raspberry Pi
try:
    import RPi.GPIO as GPIO
    ON_PI = True
except ImportError:
    ON_PI = False

def capture_image(camera_index=0, width=640, height=480, save_path=None):
    """Capture one frame from camera."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    for _ in range(5): cap.read(); time.sleep(0.05)
    ret, frame = cap.read(); cap.release()
    if not ret: raise RuntimeError("Capture failed")
    if save_path:
        cv2.imwrite(save_path, frame)
    return frame, save_path

def dispense_and_verify(expected_label, camera_index=0):
    """
    Dispense and verify a pill.
    - If ON_PI: use servo + camera capture
    - Else: simulate by picking a random dataset image
    """
    if ON_PI:
        # --- Step 1: Dispense pill ---
        try:
            import servo_control
            servo_control.dispense(expected_label)
        except Exception as e:
            logging.warning("Servo control not available: %s", e)
        time.sleep(1.0)

        # --- Step 2: Capture image ---
        img_path = os.path.join("data", "verification_runs", f"pill_{int(time.time())}.jpg")
        os.makedirs(os.path.dirname(img_path), exist_ok=True)
        frame, _ = capture_image(camera_index=camera_index, save_path=img_path)

    else:
        # --- Simulation mode: pick random dataset image ---
        base_dir = os.path.join(os.path.dirname(__file__), os.pardir, "Augmented_Dataset_Balanced")
        candidates = glob.glob(os.path.join(base_dir, "test", expected_label, "*.jpg"))
        if not candidates:
            candidates = glob.glob(os.path.join(base_dir, "train", expected_label, "*.jpg"))
        if not candidates:
            raise RuntimeError(f"No dataset images found for {expected_label}")
        img_path = random.choice(candidates)
        frame = cv2.imread(img_path)
        logging.info("[SIMULATION] Using random dataset image: %s", img_path)

    # --- Step 3: Run inference ---
    pred_label, confidence = inference_tflite.run_inference(img_path)

    # --- Step 4: Verify ---
    match = (pred_label.lower() == expected_label.lower())
    logging.info("Expected=%s | Predicted=%s (%.2f) | Match=%s",
                 expected_label, pred_label, confidence, match)
    return {"match": match, "predicted": pred_label, "confidence": confidence, "image": img_path}

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--expected", required=True, help="Expected pill label")
    p.add_argument("--camera-index", type=int, default=0)
    args = p.parse_args()
    result = dispense_and_verify(args.expected, camera_index=args.camera_index)
    print(result)
