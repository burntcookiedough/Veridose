#!/usr/bin/env python3
"""
servo_control.py

Minimal servo driver for Veri-Dose pill dispenser.
- Maps pill labels to servo angles
- Exposes dispense(pill_label) API
"""

import time, logging

try:
    import RPi.GPIO as GPIO
    _ON_PI = True
except ImportError:
    logging.warning("RPi.GPIO not found — running in simulation mode.")
    _ON_PI = False

# ---------------------
# Config
# ---------------------
SERVO_PIN = 18   # GPIO pin connected to servo signal
FREQ_HZ   = 50   # Standard servo PWM frequency

# Map pill labels to servo angles (degrees)
PILL_MAP = {
    "Aspirin": 0,
    "Paracetamol": 45,
    "Ibuprofen": 90,
    "Cetirizine": 135,
}

# ---------------------
# Helpers
# ---------------------
def _angle_to_duty(angle: float) -> float:
    """Convert angle (0–180) to duty cycle for SG90"""
    return 2.5 + (angle / 180.0) * 10.0

def _setup_gpio():
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(SERVO_PIN, GPIO.OUT)
    pwm = GPIO.PWM(SERVO_PIN, FREQ_HZ)
    pwm.start(0)
    return pwm

# ---------------------
# Public API
# ---------------------
def dispense(pill_label: str, hold_time: float = 0.8):
    """Rotate servo to pill compartment for given label."""
    angle = PILL_MAP.get(pill_label)
    if angle is None:
        raise ValueError(f"Pill label {pill_label} not in PILL_MAP")

    logging.info("Dispensing pill: %s (angle=%d)", pill_label, angle)

    if not _ON_PI:
        logging.info("[SIMULATION] Servo would rotate to %d°", angle)
        return

    pwm = _setup_gpio()
    try:
        duty = _angle_to_duty(angle)
        pwm.ChangeDutyCycle(duty)
        time.sleep(hold_time)
        pwm.ChangeDutyCycle(0)  # stop sending pulses
    finally:
        pwm.stop()
        GPIO.cleanup()


# ---------------------
# CLI for testing
# ---------------------
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Test servo control for pill dispensing")
    p.add_argument("pill", help="Pill label to dispense (e.g., Paracetamol)")
    args = p.parse_args()
    dispense(args.pill)
