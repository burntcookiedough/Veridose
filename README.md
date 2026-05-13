# Veri-Dose

AI-assisted smart pill dispensing and verification project built around face authentication, servo-based dispensing, and TensorFlow Lite pill classification.

Repository: [parathon07/Veridose](https://github.com/parathon07/Veridose)

## Overview

Veri-Dose combines three main pieces:

1. Face-based user identification using MediaPipe and a bundled MobileFaceNet TFLite model.
2. Pill dispensing logic for Raspberry Pi hardware with servo control.
3. Pill-image verification using a quantized TensorFlow Lite classifier with temperature scaling.

The repository includes source code, trained models, a balanced pill-image dataset, setup scripts for Windows and Raspberry Pi, and supporting hardware assets.

## What Is In This Repository

- `src/` contains the main Python application code.
- `models/` contains the pill-classification model, labels, and calibration value.
- `src/models/` contains the MobileFaceNet face-embedding model.
- `Augmented_Dataset_Balanced/` contains the bundled train, validation, and test image dataset.
- `hardware/` contains the wiring diagram image and hardware folder scaffolding.
- `validation/` contains validation script scaffolding.
- `docs/` contains documentation scaffolding.
- `setup.sh` and `src/setup.ps1` provide environment setup for Raspberry Pi and Windows.

## Current Project Status

This repository already ships the major project assets:

- Bundled pill-classification model: `models/final_model_finetuned_int8_calibrated.tflite`
- Bundled face model: `src/models/mobilefacenet.tflite`
- Bundled user data store: `src/auth/encodings.pkl` and `src/auth/user_pills.json`
- Bundled balanced dataset across four pill classes
- Desktop and Raspberry Pi dependency manifests

There are also a few code-path mismatches worth knowing before use:

- `src/face_auth.py` currently exposes interactive functions `enroll_user()` and `authenticate_and_dispense()`.
- `src/orchestrator.py` and `src/web_app.py` expect `face_auth.authenticate()` and `face_auth.enroll()`, which are not currently defined in `src/face_auth.py`.
- `docs/quick_start.md`, `hardware/README.md`, `validation/run_batch_test.py`, and `src/logger.py` are present but currently empty.
- No `LICENSE` file is committed in the current repository snapshot.

## Key Features

- Face authentication with MediaPipe face detection and MobileFaceNet embeddings
- Pill verification with a calibrated TensorFlow Lite image-classification model
- Raspberry Pi camera capture using `rpicam-still` or `libcamera-jpeg`
- Servo-based pill dispensing logic
- Desktop simulation path for pill verification when GPIO is unavailable
- Flask web interface scaffold in `src/web_app.py`
- Separate dependency sets for Windows development and Raspberry Pi deployment

## Repository Structure

```text
Veridose/
|-- Augmented_Dataset_Balanced/
|   |-- train/
|   |-- val/
|   `-- test/
|-- docs/
|   `-- quick_start.md
|-- hardware/
|   |-- README.md
|   `-- wiring_diagram.png
|-- models/
|   |-- final_model_finetuned_int8_calibrated.tflite
|   |-- labels.txt
|   `-- T_val.json
|-- src/
|   |-- auth/
|   |   |-- encodings.pkl
|   |   `-- user_pills.json
|   |-- debug_frames/
|   |-- models/
|   |   `-- mobilefacenet.tflite
|   |-- static/
|   |-- camera_capture.py
|   |-- camera_lock.py
|   |-- face_auth.py
|   |-- inference_tflite.py
|   |-- logger.py
|   |-- orchestrator.py
|   |-- requirements.txt
|   |-- servo_control.py
|   |-- setup.ps1
|   `-- web_app.py
|-- validation/
|   `-- run_batch_test.py
|-- requirements.txt
|-- requirements_rpi.txt
|-- servo_test.py
`-- setup.sh
```

## Dataset Summary

The bundled dataset is organized by split and class.

| Split | Aspirin | Cetirizine | Ibuprofen | Paracetamol |
|---|---:|---:|---:|---:|
| Train | 69 | 69 | 69 | 69 |
| Val | 16 | 16 | 16 | 16 |
| Test | 15 | 15 | 15 | 15 |

Total images in the bundled balanced dataset: `400`

## Models

### Pill Classification Model

- Path: `models/final_model_finetuned_int8_calibrated.tflite`
- Size: `626,808` bytes
- Labels file: `models/labels.txt`
- Calibration file: `models/T_val.json`
- Classes: `Aspirin`, `Cetirizine`, `Ibuprofen`, `Paracetamol`

### Face Embedding Model

- Path: `src/models/mobilefacenet.tflite`
- Size: `23,705,216` bytes
- Used by: `src/face_auth.py`

## Hardware Notes

The repository contains two hardware-related control paths:

- `src/face_auth.py` uses `pigpio` and currently maps:
  - `Paracetamol -> GPIO 18`
  - `Ibuprofen -> GPIO 19`
- `src/servo_control.py` uses `RPi.GPIO` and defines a single `SERVO_PIN = 18` with logical angle mappings for:
  - `Aspirin`
  - `Paracetamol`
  - `Ibuprofen`
  - `Cetirizine`

Because these files do not use the exact same control approach, hardware behavior should be validated on-device before production use.

The hardware folder currently contains:

- `hardware/wiring_diagram.png`
- an empty `hardware/README.md` placeholder

## Requirements

### Windows / Development

The root `requirements.txt` currently includes:

- `tensorflow==2.20.0`
- `mediapipe==0.10.21`
- `opencv-python==4.10.0.84`
- `opencv-contrib-python==4.10.0.84`
- `numpy==1.26.4`
- `pandas==2.2.2`
- `sqlite-utils==3.36`
- `flask==3.0.3`
- `fastapi==0.111.0`
- `uvicorn==0.30.1`
- `tqdm==4.66.4`

The `src/requirements.txt` file also exists for the Windows setup script and currently pins slightly different versions, including `tensorflow==2.16.1` and `mediapipe==0.10.14`.

### Raspberry Pi

`requirements_rpi.txt` includes:

- `numpy==1.26.4`
- `pillow>=10.0.0`
- `flask>=2.3.0`
- `opencv-python>=4.8.0.76`
- `tflite-runtime==2.14.0`
- `loguru>=0.7.0`
- `mediapipe>=0.10.0`

### Platform Tools

For Raspberry Pi hardware use, the code expects:

- Python 3.11
- `pigpiod` for `pigpio`-based servo control
- `rpicam-still` or `libcamera-jpeg` for camera capture

For Windows development, the setup script expects:

- Python 3.10
- PowerShell execution enabled for local scripts

## Setup

### Raspberry Pi Setup

```bash
git clone https://github.com/parathon07/Veridose.git
cd Veridose
chmod +x setup.sh
./setup.sh
source venv311/bin/activate
sudo systemctl start pigpiod
```

What `setup.sh` does:

- checks for Python 3.11
- creates `venv311`
- upgrades `pip`, `setuptools`, and `wheel`
- installs `tflite-runtime`
- installs `requirements_rpi.txt`
- creates `models`, `data/verification_runs`, and `auth` folders if missing

### Windows Setup

```powershell
git clone https://github.com/parathon07/Veridose.git
cd Veridose
cd src
.\setup.ps1
```

What `src/setup.ps1` does:

- checks for Python 3.10
- creates `src\venv310`
- activates the virtual environment
- upgrades `pip`, `setuptools`, and `wheel`
- installs `msvc-runtime`
- installs `src\requirements.txt`
- creates `src\models`, `src\data\verification_runs`, and `src\auth` if missing

## Usage

### Interactive Face Enrollment and Authentication

`src/face_auth.py` is currently an interactive script.

```bash
cd src
python face_auth.py
```

When prompted, choose one of:

- `enroll` to capture a new user's face and assign a pill
- `auth` to authenticate a user, dispense a pill, and verify it

Current interactive enrollment flow:

- prompts for username
- prompts for pill assignment
- captures five face embeddings
- saves face crops into `src/debug_frames/`
- writes enrolled data to `src/auth/encodings.pkl` and `src/auth/user_pills.json`

### Pill Verification Helper

`src/inference_tflite.py` provides:

- `run_inference(image_path)` for single-image prediction
- `TFLiteModel.predict_from_frame(frame, top_k=3)` for frame-based prediction

Example programmatic use:

```python
from src.inference_tflite import run_inference

label, confidence = run_inference(
    "Augmented_Dataset_Balanced/test/Aspirin/aspirin_001.jpg"
)
print(label, confidence)
```

### Dispense and Verify Helper

`src/camera_capture.py` exposes:

- `capture_image(...)`
- `dispense_and_verify(expected_label, camera_index=0)`

Behavior:

- on Raspberry Pi, it uses servo control plus `rpicam-still`
- off Raspberry Pi, it simulates verification by sampling an image from the bundled dataset

### Servo Calibration

For direct servo pulse testing on Raspberry Pi:

```bash
python servo_test.py
```

This script uses `pigpio` and sweeps pulse widths between `1000` and `2000` microseconds.

## Web Interface and Orchestration

The repository includes:

- `src/web_app.py` for a Flask UI
- `src/orchestrator.py` for end-to-end cycle orchestration

Intended routes in the Flask app:

- `/`
- `/video_feed`
- `/enroll`
- `/auth`
- `/dispense`
- `/logs`

Important: these files currently depend on `face_auth.enroll()` and `face_auth.authenticate()`, but the current `src/face_auth.py` exports `enroll_user()` and `authenticate_and_dispense()` instead. The UI and orchestrator should therefore be treated as scaffold code until those interfaces are aligned.

## Important Files

- `README.md`: project overview and repository guide
- `requirements.txt`: root Windows or general development dependencies
- `requirements_rpi.txt`: Raspberry Pi runtime dependencies
- `src/requirements.txt`: dependency file used by the Windows setup script
- `setup.sh`: Raspberry Pi setup automation
- `src/setup.ps1`: Windows setup automation
- `hardware/wiring_diagram.png`: hardware reference image
- `src/debug_frames/`: saved debug snapshots from face and pill capture flows

## Known Gaps

- The previous README content had malformed encoding and outdated commands.
- Some repository files are placeholders and still need documentation.
- The web and orchestration layers are not fully aligned with the current face-auth module API.
- A license is referenced by older documentation, but no `LICENSE` file is currently present in the repository.

## Contributing

1. Fork the repository.
2. Create a branch for your change.
3. Make and test your updates.
4. Open a pull request with a clear description of the change.

## License

No license file is currently present in this repository snapshot. Add a `LICENSE` file if you want the project to declare an explicit license.
