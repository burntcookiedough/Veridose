#!/usr/bin/env python3
"""
inference_tflite.py

Robust TFLite inference helper for Veri-Dose.

Always applies temperature scaling calibration:
 - Uses T from T_val.json
 - Outputs calibrated probabilities
"""

from __future__ import annotations
import os, time, json, argparse, logging
from typing import List, Tuple, Optional
import numpy as np

try:
    import cv2
except Exception as e:
    raise RuntimeError("OpenCV (cv2) is required. Install: pip install opencv-python") from e

# -----------------------
# Defaults / paths
# -----------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.normpath(os.path.join(SCRIPT_DIR, os.pardir, "models", "final_model_finetuned_int8_calibrated.tflite"))
DEFAULT_LABELS = os.path.normpath(os.path.join(SCRIPT_DIR, os.pardir, "models", "labels.txt"))
DEFAULT_T_FILE = os.path.normpath(os.path.join(SCRIPT_DIR, os.pardir, "models", "T_val.json"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


# -----------------------
# Calibration utilities
# -----------------------
def apply_temperature_scaling(logits: np.ndarray, T_file: str = DEFAULT_T_FILE) -> np.ndarray:
    """Apply temperature scaling to logits using T stored in T_val.json"""
    if not os.path.isfile(T_file):
        raise FileNotFoundError(f"Calibration file not found: {T_file}")

    with open(T_file, "r") as f:
        T_data = json.load(f)
    T = float(T_data.get("T", 1.0))

    logits_scaled = logits / T
    exp_logits = np.exp(logits_scaled - np.max(logits_scaled))
    return exp_logits / np.sum(exp_logits)


# -----------------------
# Label loading
# -----------------------
def load_labels(labels_path: Optional[str]) -> List[str]:
    if labels_path and os.path.isfile(labels_path):
        with open(labels_path, "r", encoding="utf-8") as f:
            labels = [l.strip() for l in f.readlines() if l.strip()]
        logging.info("Loaded %d labels from %s", len(labels), labels_path)
        return labels
    logging.warning("Labels file not found at %s — labels will be numeric indices", labels_path)
    return []


# -----------------------
# TFLite wrapper class
# -----------------------
def make_interpreter(model_path: str, num_threads: int = 1):
    """Load TFLite interpreter (tflite-runtime or TF fallback)"""
    try:
        import tflite_runtime.interpreter as tflite_rt
        return tflite_rt.Interpreter(model_path=model_path, num_threads=num_threads)
    except Exception:
        try:
            from tensorflow.lite import Interpreter
            return Interpreter(model_path=model_path, num_threads=num_threads)
        except Exception:
            from tensorflow.lite.python.interpreter import Interpreter
            return Interpreter(model_path=model_path, num_threads=num_threads)


class TFLiteModel:
    def __init__(self, model_path: str = DEFAULT_MODEL, labels_path: Optional[str] = DEFAULT_LABELS,
                 num_threads: int = 1):
        model_path = os.path.abspath(model_path)
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"TFLite model not found: {model_path}")
        logging.info("Initializing TFLite interpreter...")
        self.interpreter = make_interpreter(model_path, num_threads=num_threads)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.labels = load_labels(labels_path)
        self.input_index = self.input_details[0]['index']
        self.input_shape = tuple(int(x) for x in self.input_details[0]['shape'])
        self.input_dtype = np.dtype(self.input_details[0]['dtype'])
        self.input_quant = tuple(self.input_details[0].get('quantization', (0.0, 0)))
        self.output_index = self.output_details[0]['index']
        self.output_dtype = np.dtype(self.output_details[0]['dtype'])
        self.output_quant = tuple(self.output_details[0].get('quantization', (0.0, 0)))
        logging.info("Model input shape: %s, dtype=%s", self.input_shape, self.input_dtype)

    def _get_hw(self) -> Tuple[int, int]:
        if len(self.input_shape) == 4:
            _, h, w, _ = self.input_shape
        elif len(self.input_shape) == 3:
            h, w, _ = self.input_shape
        else:
            raise RuntimeError(f"Unexpected input shape: {self.input_shape}")
        return int(h), int(w)

    def preprocess(self, frame_bgr: np.ndarray, preprocess: str = "mobilenet") -> np.ndarray:
        h, w = self._get_hw()
        img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        img = img.astype(np.float32)

        if self.input_dtype == np.float32:
            if preprocess == "0-1":
                img = img / 255.0
            elif preprocess == "mobilenet":
                img = img / 127.5 - 1.0
            return np.expand_dims(img.astype(np.float32), axis=0)

        scale, zero_point = float(self.input_quant[0]), int(self.input_quant[1])
        float_img = img / 255.0 if preprocess == "0-1" else img
        q = float_img / scale + zero_point if scale != 0 else float_img
        return np.expand_dims(np.clip(np.round(q), 0, 255).astype(self.input_dtype), axis=0)

    def predict_from_frame(self, frame_bgr: np.ndarray, preprocess: str = "mobilenet", top_k: int = 3) -> dict:
        inp = self.preprocess(frame_bgr, preprocess=preprocess)
        self.interpreter.set_tensor(self.input_index, inp)
        start = time.time()
        self.interpreter.invoke()
        inference_ms = (time.time() - start) * 1000.0
        out = self.interpreter.get_tensor(self.output_index)

        if self.output_dtype != np.float32:
            o_scale, o_zp = float(self.output_quant[0]), int(self.output_quant[1])
            out = (out.astype(np.float32) - o_zp) * o_scale if o_scale != 0 else out.astype(np.float32)

        out = np.squeeze(out).astype(np.float32)

        # Always calibrated probabilities
        probs = apply_temperature_scaling(out)

        # topk
        topk_idx = list(np.argsort(probs)[::-1][:top_k])
        results = []
        for idx in topk_idx:
            label = self.labels[idx] if (0 <= idx < len(self.labels)) else str(idx)
            results.append({"index": int(idx), "label": label, "confidence": float(probs[idx])})

        return {
            "topk": results,
            "probs": probs.tolist(),
            "inference_ms": float(inference_ms),
            "raw_output": out.tolist()
        }

    def predict_from_imagefile(self, image_path: str, preprocess: str = "mobilenet", top_k: int = 3) -> dict:
        if not os.path.isfile(image_path):
            raise FileNotFoundError(image_path)
        frame = cv2.imread(image_path)
        if frame is None:
            raise RuntimeError(f"cv2 failed to read image: {image_path}")
        return self.predict_from_frame(frame, preprocess=preprocess, top_k=top_k)


# -----------------------
# Public API
# -----------------------
def run_inference(image_path: str, model_path: str = DEFAULT_MODEL, labels_path: str = DEFAULT_LABELS) -> Tuple[str, float]:
    """
    Run inference on one image file.
    Returns (predicted_label, confidence).
    """
    model = TFLiteModel(model_path=model_path, labels_path=labels_path)
    res = model.predict_from_imagefile(image_path, top_k=1)
    top = res["topk"][0]
    return top["label"], top["confidence"]


# -----------------------
# CLI
# -----------------------
def _parse_args():
    p = argparse.ArgumentParser(description="TFLite inference helper (always calibrated)")
    p.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Path to tflite model")
    p.add_argument("--labels", type=str, default=DEFAULT_LABELS, help="Path to labels.txt")
    p.add_argument(" --image", type=str, help="Path to image file to classify")
    p.add_argument("--topk", type=int, default=3, help="Top-K results to return")
    return p.parse_args()


def main():
    args = _parse_args()
    model = TFLiteModel(model_path=args.model, labels_path=args.labels)
    if args.image:
        res = model.predict_from_imagefile(args.image, top_k=args.topk)
        print("Image:", args.image)
        print("Calibrated predictions:")
        for r in res["topk"]:
            print(f"  {r['label']} (idx {r['index']}): {r['confidence']:.4f}")
        print("All probs:", res["probs"])
        print(f"Inference time: {res['inference_ms']:.2f} ms")
    else:
        print("Please provide --image")


if __name__ == "__main__":
    main()
