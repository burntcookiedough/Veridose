#!/usr/bin/env python3
"""
orchestrator.py

Main controller for Veri-Dose:
- Authenticates user via FaceAuth
- Gets assigned pill
- Dispenses pill via ServoControl (real or simulated)
- Captures + verifies pill via CameraCapture + Inference
"""

import logging
import face_auth, camera_capture

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def run_cycle(timeout: float = 10.0):
    logging.info("Starting Veri-Dose cycle...")

    # Step 1: Authenticate user
    matched, user, pill, score = face_auth.authenticate(timeout=timeout)
    if not matched:
        logging.error("Authentication failed. Aborting cycle.")
        return {"status": "auth_failed"}

    logging.info("Authenticated user: %s (score=%.2f), assigned pill: %s", user, score, pill)

    # Step 2–4: Dispense + verify pill
    result = camera_capture.dispense_and_verify(expected_label=pill)

    # Step 5: Log & return
    if result["match"]:
        logging.info("Verification success: %s received correct pill.", user)
        status = "success"
    else:
        logging.error("Verification failed: expected %s but got %s (%.2f).",
                      pill, result['predicted'], result['confidence'])
        status = "verification_failed"

    return {
        "status": status,
        "user": user,
        "expected_pill": pill,
        "predicted_pill": result["predicted"],
        "confidence": result["confidence"],
        "image": result["image"],
    }

# ---------------------
# CLI
# ---------------------
if __name__ == "__main__":
    res = run_cycle(timeout=10)
    print(res)
