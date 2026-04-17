<![CDATA[<div align="center">

# 💊 Veri-Dose

### AI-Powered Smart Pill Dispensing & Verification System

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?logo=python&logoColor=white)](https://python.org)
[![TensorFlow Lite](https://img.shields.io/badge/TFLite-INT8%20Quantized-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/lite)
[![Raspberry Pi](https://img.shields.io/badge/Raspberry%20Pi-Supported-C51A4A?logo=raspberrypi&logoColor=white)](https://www.raspberrypi.org)
[![Flask](https://img.shields.io/badge/Flask-Web%20UI-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

*An intelligent medication dispensing system that combines facial recognition, servo-actuated hardware, and deep learning–based pill classification to ensure patients receive the correct medication — every time.*

---

</div>

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Project Structure](#-project-structure)
- [Hardware Requirements](#-hardware-requirements)
- [Software Prerequisites](#-software-prerequisites)
- [Installation](#-installation)
- [Usage](#-usage)
- [ML Models](#-ml-models)
- [Dataset](#-dataset)
- [Web Interface](#-web-interface)
- [API Reference](#-api-reference)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🧠 Overview

**Veri-Dose** is an end-to-end smart medication management system designed to reduce pill dispensing errors — a critical concern in healthcare. The system operates in three stages:

1. **Authenticate** — Identifies the patient using real-time facial recognition (MobileFaceNet embeddings via MediaPipe).
2. **Dispense** — Actuates a servo motor to release the patient's pre-assigned medication from the correct compartment.
3. **Verify** — Captures an image of the dispensed pill and classifies it using a quantized TFLite CNN model with temperature-scaled calibration to confirm the correct medication was dispensed.

The system runs on a **Raspberry Pi** for edge deployment and also supports a **desktop simulation mode** (Windows/macOS/Linux) for development and testing without hardware.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🔐 **Facial Authentication** | MobileFaceNet-based face embedding with cosine similarity matching |
| 🤖 **AI Pill Classification** | INT8 quantized TFLite model with temperature-scaled probability calibration |
| ⚙️ **Servo-Actuated Dispensing** | PWM-controlled servo motors via `pigpio` for precise pill release |
| 🌐 **Web Dashboard** | Flask-based UI with live camera preview, enrollment, and dispense controls |
| 🖥️ **Simulation Mode** | Full software pipeline on desktop — uses dataset images instead of live camera |
| 📸 **Dual Camera Support** | USB camera for face auth + Pi Camera Module for pill verification |
| 📊 **Calibrated Confidence** | Temperature scaling ensures reliable, well-calibrated prediction probabilities |
| 🔄 **End-to-End Orchestration** | Single-command full cycle: authenticate → dispense → verify |

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Veri-Dose System                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐   │
│  │  USB Camera   │───▶│  Face Auth   │───▶│  User Lookup     │   │
│  │  (OpenCV)     │    │ (MobileFace  │    │  (encodings.pkl  │   │
│  └──────────────┘    │  Net + MP)   │    │  + user_pills)   │   │
│                      └──────────────┘    └────────┬─────────┘   │
│                                                   │              │
│                                          ┌────────▼─────────┐   │
│                                          │  Servo Control    │   │
│                                          │  (pigpio PWM)     │   │
│                                          └────────┬─────────┘   │
│                                                   │              │
│  ┌──────────────┐    ┌──────────────┐    ┌────────▼─────────┐   │
│  │  Pi Camera    │───▶│  TFLite CNN  │───▶│  Verification    │   │
│  │  (rpicam)     │    │  (INT8 +     │    │  (match check)   │   │
│  └──────────────┘    │  temp. scale) │    └──────────────────┘   │
│                      └──────────────┘                            │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │               Flask Web Interface (:5000)                 │   │
│  │   Enroll  │  Authenticate  │  Full Cycle  │  Logs        │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
Veridose/
├── models/                              # Pre-trained ML models
│   ├── final_model_finetuned_int8_calibrated.tflite   # Pill classifier (INT8 quantized)
│   ├── labels.txt                       # Class labels: Aspirin, Cetirizine, Ibuprofen, Paracetamol
│   └── T_val.json                       # Temperature scaling calibration parameter
│
├── src/                                 # Core application source code
│   ├── inference_tflite.py              # TFLite inference engine with calibration
│   ├── face_auth.py                     # Face detection, embedding, enrollment & auth
│   ├── camera_capture.py                # Camera capture + dispense-and-verify pipeline
│   ├── servo_control.py                 # Servo motor driver (GPIO / simulation)
│   ├── orchestrator.py                  # End-to-end cycle controller
│   ├── web_app.py                       # Flask web interface
│   ├── camera_lock.py                   # Thread-safe camera access lock
│   ├── logger.py                        # Logging utilities
│   ├── setup.ps1                        # Windows environment setup (PowerShell)
│   ├── requirements.txt                 # Python deps (Windows / dev machine)
│   ├── auth/                            # Enrolled user data
│   │   ├── encodings.pkl                # Serialized face embeddings
│   │   └── user_pills.json              # User → pill assignment mapping
│   ├── models/                          # Face embedding model
│   │   └── mobilefacenet.tflite         # MobileFaceNet face recognition model
│   ├── static/                          # Web app static assets
│   └── debug_frames/                    # Debug snapshots from enrollment & auth
│
├── Augmented_Dataset_Balanced/          # Pill image dataset (augmented & balanced)
│   ├── train/                           # Training split
│   │   ├── Aspirin/
│   │   ├── Cetirizine/
│   │   ├── Ibuprofen/
│   │   └── Paracetamol/
│   ├── val/                             # Validation split
│   └── test/                            # Test split
│
├── hardware/                            # Hardware documentation
│   ├── README.md                        # Hardware assembly guide
│   └── wiring_diagram.png               # GPIO wiring schematic
│
├── validation/                          # Testing & validation scripts
│   └── run_batch_test.py                # Batch inference accuracy testing
│
├── docs/                                # Project documentation
│   └── quick_start.md                   # Quick start guide
│
├── requirements.txt                     # Python dependencies (Windows / dev)
├── requirements_rpi.txt                 # Python dependencies (Raspberry Pi)
├── setup.sh                             # Raspberry Pi environment setup (Bash)
├── servo_test.py                        # Standalone servo calibration utility
└── .gitignore                           # Git ignore rules
```

---

## 🔧 Hardware Requirements

| Component | Purpose | Details |
|---|---|---|
| **Raspberry Pi 4/5** | Main compute unit | 2 GB+ RAM recommended |
| **USB Webcam** | Face authentication | Any UVC-compatible camera |
| **Pi Camera Module** | Pill image capture | v2 or v3; uses `rpicam-still` |
| **SG90 Servo Motor(s)** | Pill dispensing actuation | 1 per pill compartment |
| **5V Power Supply** | Power the servos | External supply recommended for multiple servos |
| **Jumper Wires** | GPIO connections | Male-to-female for Pi GPIO header |

### GPIO Pin Mapping

| Pill | GPIO Pin | Physical Pin |
|---|---|---|
| Paracetamol | GPIO 18 | Pin 12 |
| Ibuprofen | GPIO 19 | Pin 35 |

> **Note:** The `servo_control.py` module supports 4 pill compartments mapped to angles: Aspirin (0°), Paracetamol (45°), Ibuprofen (90°), Cetirizine (135°).

---

## 💻 Software Prerequisites

- **Python 3.10** (Windows / dev) or **Python 3.11** (Raspberry Pi)
- **pigpiod** daemon (Raspberry Pi only — for servo control)
- **rpicam-apps** or **libcamera-apps** (Raspberry Pi only — for Pi Camera)
- **OpenCV**, **TensorFlow / TFLite Runtime**, **MediaPipe**, **Flask**

---

## 🚀 Installation

### Raspberry Pi (Production)

```bash
# Clone the repository
git clone https://github.com/<your-username>/Veridose.git
cd Veridose

# Run the automated setup script
chmod +x setup.sh
./setup.sh

# Activate the virtual environment
source venv311/bin/activate

# Start the pigpio daemon (required for servo control)
sudo systemctl start pigpiod
```

### Windows (Development / Simulation)

```powershell
# Clone the repository
git clone https://github.com/<your-username>/Veridose.git
cd Veridose

# Option A: Use the PowerShell setup script
cd src
.\setup.ps1

# Option B: Manual setup
py -3.10 -m venv venv310
.\venv310\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 🎯 Usage

### 1. Enroll a Patient

Register a user's face and assign their medication:

```bash
cd src
python face_auth.py enroll \
  --username patientA \
  --capture \
  --num-captures 5 \
  --camera-index 0 \
  --show \
  --countdown 3 \
  --embed-model ../models/mobilefacenet.tflite
```

### 2. Authenticate a Patient

Verify a patient's identity via facial recognition:

```bash
python face_auth.py auth \
  --timeout 10 \
  --threshold 0.6 \
  --camera-index 0 \
  --show \
  --embed-model ../models/mobilefacenet.tflite
```

### 3. Run a Full Dispense Cycle

Execute the complete authenticate → dispense → verify pipeline:

```bash
python orchestrator.py
```

### 4. Single Image Inference

Classify a pill from a static image:

```bash
python inference_tflite.py --image ../Augmented_Dataset_Balanced/test/Aspirin/aspirin_001.jpg
```

### 5. Start the Web Interface

Launch the Flask dashboard for browser-based control:

```bash
python web_app.py
```

Then open **http://localhost:5000** in your browser.

### 6. Servo Calibration (Hardware Testing)

Test and calibrate servo pulse widths:

```bash
# From the project root (requires pigpiod running)
python servo_test.py
```

---

## 🧪 ML Models

### Pill Classifier

| Property | Value |
|---|---|
| Architecture | Fine-tuned CNN (MobileNet-based) |
| Quantization | INT8 (post-training quantized) |
| Format | TensorFlow Lite (`.tflite`) |
| Model Size | ~613 KB |
| Classes | Aspirin, Cetirizine, Ibuprofen, Paracetamol |
| Calibration | Temperature scaling (T = 0.334) |

### Face Embedding Model

| Property | Value |
|---|---|
| Architecture | MobileFaceNet |
| Format | TensorFlow Lite (`.tflite`) |
| Model Size | ~22.6 MB |
| Output | 128-d face embedding vector |
| Matching | Cosine similarity (threshold: 0.4–0.6) |

### Temperature Scaling

The pill classifier uses **post-hoc temperature scaling** for calibrated probability outputs. The optimal temperature `T = 0.334` was determined on the validation set and is stored in `models/T_val.json`. All inference outputs pass through this calibration layer automatically.

---

## 📊 Dataset

The `Augmented_Dataset_Balanced/` directory contains a curated, augmented dataset of pill images split into three subsets:

| Split | Purpose |
|---|---|
| `train/` | Model training |
| `val/` | Hyperparameter tuning & calibration |
| `test/` | Final evaluation & simulation mode |

Each split contains four class directories: `Aspirin/`, `Cetirizine/`, `Ibuprofen/`, `Paracetamol/`.

In **simulation mode** (when running on a non-Pi machine), the system randomly selects images from the test set to simulate camera captures.

---

## 🌐 Web Interface

The Flask-based dashboard (`web_app.py`) provides:

| Page | Route | Description |
|---|---|---|
| **Home** | `/` | Dashboard with action buttons and last result display |
| **Enroll** | `/enroll` | Form-based user enrollment with live camera preview |
| **Authenticate** | `/auth` | Face recognition authentication with camera feed |
| **Full Cycle** | `/dispense` | One-click authenticate → dispense → verify pipeline |
| **Logs** | `/logs` | View system logs |
| **Video Feed** | `/video_feed` | MJPEG live camera stream |

Access at `http://<pi-ip>:5000` after launching with `python web_app.py`.

---

## 📡 API Reference

### `inference_tflite.run_inference(image_path) → (label, confidence)`

Classify a single pill image. Returns the predicted label and calibrated confidence score.

### `TFLiteModel.predict_from_frame(frame, top_k=3) → dict`

Run inference on an OpenCV BGR frame. Returns top-K predictions, all probabilities, and inference time.

### `orchestrator.run_cycle(timeout=10) → dict`

Execute a full dispense cycle. Returns status, user info, expected/predicted pill, confidence, and image path.

### `camera_capture.dispense_and_verify(expected_label) → dict`

Dispense a pill and verify it. Returns match status, predicted label, confidence, and image path.

### `servo_control.dispense(pill_label, hold_time=0.8)`

Actuate the servo to dispense the specified pill.

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m 'Add your feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Built with ❤️ for safer medication management**

</div>
]]>
