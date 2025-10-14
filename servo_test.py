import pigpio
import time

PIN = 18  # GPIO18 (pin 12 on Pi)
pi = pigpio.pi()

if not pi.connected:
    raise SystemExit("Start pigpiod with: sudo systemctl start pigpiod")

print("Calibration started. Use Ctrl+C to stop.")

try:
    pulse = 1500  # start from center (µs)
    step = 50     # step size in microseconds

    while True:
        pi.set_servo_pulsewidth(PIN, pulse)
        print("Pulse:", pulse, "µs")
        time.sleep(1)

        # Move step by step between 1000–2000 µs
        pulse += step
        if pulse > 2000 or pulse < 1000:
            step = -step  # reverse direction

except KeyboardInterrupt:
    print("Calibration stopped.")

finally:
    pi.set_servo_pulsewidth(PIN, 0)
    pi.stop()
    print("Servo released.")


