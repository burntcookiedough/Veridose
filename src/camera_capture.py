#!/usr/bin/env python3
# camera_capture.py
# Simple, robust webcam capture utility for Veri-Dose project.
# Saves images to data/verification_runs by default.
#
# Usage examples:
#   python camera_capture.py                    # capture one image from default camera (index 0)
#   python camera_capture.py --count 5 --interval 1
#   python camera_capture.py --mock-image path/to/sample.jpg
#   python camera_capture.py --list-cameras
#
# Author: ChatGPT (for your project). Run: python3 camera_capture.py --help

import os
import time
import argparse
import logging
from datetime import datetime
from typing import Tuple, Optional, Generator, List, Any

import cv2  # OpenCV

# Default output dir
OUTPUT_DIR = os.path.join("data", "verification_runs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Configure logging (simple)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


class CameraOpenError(RuntimeError):
    """Raised when camera cannot be opened or read."""
    pass


class Camera:
    """
    Context manager for cv2.VideoCapture with simple warm-up and size setting.
    Use like:
      with Camera(index=0, width=640, height=480) as cam:
          ret, frame = cam.read()
    """

    def __init__(self, index: int = 0, width: int = 640, height: int = 480):
        self.index = int(index)
        self.width = int(width)
        self.height = int(height)
        self.cap: Optional[Any] = None

    def __enter__(self):
        # Create VideoCapture
        self.cap = cv2.VideoCapture(self.index)
        if not self.cap or not self.cap.isOpened():
            raise CameraOpenError(f"Unable to open camera index {self.index}")
        # Try to set resolution (may be ignored by some cameras)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        return self

    def warmup(self, frames: int = 5, delay: float = 0.05) -> None:
        """
        Read a few frames to allow auto-exposure/white balance to stabilize.
        """
        if not self.cap:
            return
        for _ in range(frames):
            self.cap.read()
            time.sleep(delay)

    def read(self) -> Tuple[bool, Optional[Any]]:
        if not self.cap:
            return False, None
        return self.cap.read()

    def __exit__(self, exc_type, exc, tb):
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None


def find_available_cameras(max_index: int = 5, test_frames: int = 1, timeout_ms: int = 500) -> List[int]:
    """
    Probe camera indices 0..max_index-1 and return a list of indices that can be opened and read.
    """
    available = []
    logging.info("Probing camera indices 0..%d", max_index - 1)
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx)
        ok = False
        if cap is None or not cap.isOpened():
            try:
                cap.release()
            except Exception:
                pass
            continue
        # try to read few frames
        start = time.time()
        for _ in range(test_frames):
            ret, _ = cap.read()
            if ret:
                ok = True
                break
            if (time.time() - start) * 1000 > timeout_ms:
                break
        try:
            cap.release()
        except Exception:
            pass
        if ok:
            available.append(idx)
            logging.info("Found camera at index %d", idx)
    return available


def _timestamped_filename(prefix: str = "capture", ext: str = ".jpg") -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return f"{prefix}_{ts}{ext}"


def capture_image(
    save: bool = True,
    filename: Optional[str] = None,
    save_dir: str = OUTPUT_DIR,
    camera_index: int = 0,
    width: int = 640,
    height: int = 480,
    mirror: bool = False,
    warmup_frames: int = 5,
    retry_seconds: float = 3.0,
    mock_image: Optional[str] = None,
    convert_to_rgb: bool = False,
) -> Tuple[Optional[str], Any]:
    """
    Capture a single frame from webcam (or load a mock image).
    Returns (saved_path or None, frame (BGR by default or RGB if convert_to_rgb=True)).

    Parameters:
      save: whether to write the image to disk
      filename: exact filename to use (if None uses timestamped name)
      save_dir: directory to write images
      camera_index: webcam index (0 usually)
      width, height: requested resolution (camera may ignore)
      mirror: horizontally flip frame (useful for webcam preview)
      warmup_frames: frames to read and discard to let camera auto-exposure stabilize
      retry_seconds: total seconds to retry opening camera before failing
      mock_image: path to an image file - skip webcam and load this (handy for testing)
      convert_to_rgb: if True the returned frame is converted to RGB (useful for many ML pipelines)
    """
    if mock_image:
        if not os.path.isfile(mock_image):
            raise FileNotFoundError(f"Mock image not found: {mock_image}")
        frame = cv2.imread(mock_image)
        if frame is None:
            raise RuntimeError(f"cv2.imread failed for mock image: {mock_image}")
        if mirror:
            frame = cv2.flip(frame, 1)
        if convert_to_rgb:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        saved_path = None
        if save:
            os.makedirs(save_dir, exist_ok=True)
            if filename is None:
                filename = _timestamped_filename(prefix="mock")
            saved_path = os.path.join(save_dir, filename)
            ok = cv2.imwrite(saved_path, frame)
            if not ok:
                raise RuntimeError(f"Failed to write image to {saved_path}")
        return saved_path, frame

    # Try to open camera with retries until retry_seconds elapse
    deadline = time.time() + float(retry_seconds)
    last_err = None
    while time.time() < deadline:
        try:
            with Camera(index=camera_index, width=width, height=height) as cam:
                # warmup to stabilize exposure
                cam.warmup(frames=warmup_frames)
                ret, frame = cam.read()
                if not ret or frame is None:
                    last_err = RuntimeError("Camera opened but failed to read frame")
                    time.sleep(0.1)
                    continue
                # optionally mirror
                if mirror:
                    frame = cv2.flip(frame, 1)
                if convert_to_rgb:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                saved_path = None
                if save:
                    os.makedirs(save_dir, exist_ok=True)
                    if filename is None:
                        filename = _timestamped_filename(prefix="capture")
                    saved_path = os.path.join(save_dir, filename)
                    ok = cv2.imwrite(saved_path, frame)
                    if not ok:
                        raise RuntimeError(f"Failed to write image to {saved_path}")
                return saved_path, frame
        except CameraOpenError as e:
            last_err = e
            logging.debug("CameraOpenError: %s", e)
            time.sleep(0.2)
            continue
        except Exception as e:
            last_err = e
            logging.debug("Camera generic error: %s", e)
            time.sleep(0.2)
            continue
    # If we get here -> failed
    raise CameraOpenError(f"Failed to open/read camera index {camera_index} within {retry_seconds}s. Last error: {last_err}")


def capture_batch(
    count: int = 5,
    interval: float = 1.0,
    **capture_kwargs,
) -> List[Tuple[Optional[str], Any]]:
    """
    Capture a batch of images. Returns list of (path, frame).
    interval is seconds between captures.
    Additional kwargs forwarded to capture_image.
    """
    results = []
    logging.info("Starting batch capture: count=%d, interval=%.2fs", count, interval)
    for i in range(count):
        logging.info("Capturing image %d/%d ...", i + 1, count)
        path, frame = capture_image(**capture_kwargs)
        results.append((path, frame))
        if i < count - 1:
            time.sleep(interval)
    logging.info("Batch capture complete.")
    return results


def capture_stream(camera_index: int = 0, width: int = 640, height: int = 480, warmup_frames: int = 5) -> Generator[Any, None, None]:
    """
    Yields frames from the camera. Useful for live face-auth loops.
    Usage:
      for frame in capture_stream():
          # process frame (BGR)
    """
    with Camera(index=camera_index, width=width, height=height) as cam:
        cam.warmup(frames=warmup_frames)
        while True:
            ret, frame = cam.read()
            if not ret or frame is None:
                logging.warning("Stream read failed; exiting stream generator.")
                break
            yield frame


# --------------------
# CLI
# --------------------
def _parse_args():
    p = argparse.ArgumentParser(description="Camera capture utility for Veri-Dose (webcam).")
    p.add_argument("--camera-index", type=int, default=0, help="Camera index (default 0)")
    p.add_argument("--width", type=int, default=640, help="Requested frame width")
    p.add_argument("--height", type=int, default=480, help="Requested frame height")
    p.add_argument("--mirror", action="store_true", help="Mirror the saved frame horizontally")
    p.add_argument("--count", type=int, default=1, help="Number of frames to capture (default 1)")
    p.add_argument("--interval", type=float, default=1.0, help="Seconds between captures for batch mode")
    p.add_argument("--save-dir", type=str, default=OUTPUT_DIR, help=f"Directory to save captures (default: {OUTPUT_DIR})")
    p.add_argument("--filename", type=str, default=None, help="Exact filename to save (optional)")
    p.add_argument("--mock-image", type=str, default=None, help="Path to a mock image file (skip webcam)")
    p.add_argument("--list-cameras", action="store_true", help="Probe and list available camera indices")
    p.add_argument("--warmup-frames", type=int, default=5, help="Frames to read for camera warmup")
    p.add_argument("--retry-seconds", type=float, default=3.0, help="Seconds to retry opening camera")
    p.add_argument("--no-save", action="store_true", help="Do not save captured images (show only)")
    p.add_argument("--max-probe", type=int, default=8, help="Max camera index to probe when using --list-cameras")
    p.add_argument("--convert-to-rgb", action="store_true", help="Return frames converted to RGB (do not change saved file colors)")
    return p.parse_args()


def _main():
    args = _parse_args()
    if args.list_cameras:
        cams = find_available_cameras(max_index=args.max_probe)
        print("Available cameras:", cams)
        return

    save = not args.no_save
    try:
        if args.count <= 1:
            path, frame = capture_image(
                save=save,
                filename=args.filename,
                save_dir=args.save_dir,
                camera_index=args.camera_index,
                width=args.width,
                height=args.height,
                mirror=args.mirror,
                warmup_frames=args.warmup_frames,
                retry_seconds=args.retry_seconds,
                mock_image=args.mock_image,
                convert_to_rgb=args.convert_to_rgb,
            )
            if save:
                logging.info("Saved image: %s", path)
            else:
                logging.info("Captured image (not saved).")
        else:
            results = capture_batch(
                count=args.count,
                interval=args.interval,
                save=save,
                filename=args.filename,
                save_dir=args.save_dir,
                camera_index=args.camera_index,
                width=args.width,
                height=args.height,
                mirror=args.mirror,
                warmup_frames=args.warmup_frames,
                retry_seconds=args.retry_seconds,
                mock_image=args.mock_image,
                convert_to_rgb=args.convert_to_rgb,
            )
            for p, _ in results:
                if save:
                    logging.info("Saved: %s", p)
    except Exception as e:
        logging.error("Capture failed: %s", e)
        raise


if __name__ == "__main__":
    _main()
