# Veri-Dose

AI-assisted smart pill dispensing and verification system designed for Raspberry Pi deployment and desktop-side development.

![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20Interface-000000?logo=flask&logoColor=white)
![TensorFlow%20Lite](https://img.shields.io/badge/TensorFlow%20Lite-Quantized%20Model-FF6F00?logo=tensorflow&logoColor=white)
![Raspberry%20Pi](https://img.shields.io/badge/Raspberry%20Pi-Supported-C51A4A?logo=raspberrypi&logoColor=white)

## Table of Contents

- [Overview](#overview)
- [Core Features](#core-features)
- [Interactive Project Guide](#interactive-project-guide)
- [System Architecture](#system-architecture)
- [Workflow Diagrams](#workflow-diagrams)
- [Repository Structure](#repository-structure)
- [Models and Dataset](#models-and-dataset)
- [Hardware Requirements](#hardware-requirements)
- [Software Requirements](#software-requirements)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [Validation](#validation)
- [Known Integration Notes](#known-integration-notes)
- [License](#license)

## Overview

Veri-Dose is a smart medication dispensing prototype that combines:

- facial authentication for user identification
- servo-driven dispensing for pill release
- image-based verification using a quantized TensorFlow Lite model
- a Flask web interface for enrollment, authentication, and cycle execution

The project is structured so it can be developed on a desktop machine and later deployed to Raspberry Pi hardware. On Raspberry Pi, the intended flow is face authentication followed by pill dispensing and camera-based verification. On desktop systems without Pi hardware, parts of the flow can be simulated using the included dataset.

## Core Features

| Feature | Description |
| --- | --- |
| Facial authentication | MediaPipe face detection with MobileFaceNet embeddings |
| Pill verification | Quantized TFLite image classifier with temperature scaling |
| Web interface | Flask-based browser UI for common actions |
| Hardware integration | Servo and Pi camera workflow for Raspberry Pi |
| Desktop simulation | Dataset-backed fallback path when Pi GPIO is unavailable |
| Debug outputs | Saved enrollment and verification frames under `src/debug_frames/` |

## Interactive Project Guide

<details>
<summary><strong>What problem does Veri-Dose solve?</strong></summary>

Medication dispensing errors can happen when the wrong patient is identified or the wrong pill is released. Veri-Dose aims to reduce that risk by combining identity verification and pill-image verification in a single workflow.

</details>

<details>
<summary><strong>Who is this repository useful for?</strong></summary>

- students building an embedded AI healthcare prototype
- developers working on Raspberry Pi computer vision systems
- teams experimenting with human identification plus physical actuation workflows
- anyone documenting an end-to-end AI plus hardware demo project

</details>

<details>
<summary><strong>What is inside the repository?</strong></summary>

- application code under `src/`
- pill-classification model files under `models/`
- a balanced dataset under `Augmented_Dataset_Balanced/`
- hardware notes under `hardware/`
- validation scripts under `validation/`

</details>

## System Architecture

The architecture combines user recognition, pill assignment lookup, physical actuation, and post-dispense image verification.

```mermaid
flowchart LR
    A["User at device"] --> B["USB Camera / Face Capture"]
    B --> C["Face Detection and Embedding"]
    C --> D["Stored Encodings Lookup"]
    D --> E["Assigned Pill Selection"]
    E --> F["Servo Control"]
    F --> G["Pill Dispensed"]
    G --> H["Pi Camera / Pill Capture"]
    H --> I["TFLite Pill Classifier"]
    I --> J["Verification Check"]
    J --> K["Result in Logs / Flask UI"]
```

### Architecture Explanation

1. The user appears in front of the camera.
2. A face image is captured and processed for authentication.
3. Stored face embeddings are compared against the live embedding.
4. If a valid match is found, the system loads the pill assigned to that user.
5. A servo is triggered to dispense the expected medication.
6. A second image is captured for pill verification.
7. The pill image is passed through the TensorFlow Lite classifier.
8. The prediction is compared to the expected pill label.
9. The final result is exposed through logs and the Flask interface.

### System Layers

```mermaid
flowchart TD
    A["Presentation Layer"] --> A1["Flask Web UI"]
    B["Application Layer"] --> B1["orchestrator.py"]
    B --> B2["face_auth.py"]
    B --> B3["camera_capture.py"]
    B --> B4["servo_control.py"]
    C["ML Layer"] --> C1["MobileFaceNet TFLite Model"]
    C --> C2["Pill Classification TFLite Model"]
    D["Data Layer"] --> D1["auth/encodings.pkl"]
    D --> D2["auth/user_pills.json"]
    D --> D3["models/labels.txt"]
    D --> D4["models/T_val.json"]
    E["Hardware Layer"] --> E1["USB Camera"]
    E --> E2["Pi Camera"]
    E --> E3["Servo Motor"]
```

## Workflow Diagrams

This section documents the major project workflows in a more detailed and GitHub-friendly way.

### 1. User Enrollment Workflow

User enrollment captures face samples and stores a persistent mapping between a user and a pill label.

```mermaid
flowchart TD
    A["Start Enrollment"] --> B["Enter Username"]
    B --> C["Assign Pill Label"]
    C --> D["Open Camera"]
    D --> E["Capture Multiple Face Frames"]
    E --> F["Detect Face in Each Frame"]
    F --> G["Generate Embeddings"]
    G --> H["Average Embeddings"]
    H --> I["Save encodings.pkl"]
    I --> J["Save user_pills.json"]
    J --> K["Enrollment Complete"]
```

#### Detailed Enrollment Steps

1. The operator starts enrollment from the UI or script.
2. A username is provided.
3. A pill label is assigned to that user.
4. The camera captures multiple face samples.
5. Face crops are converted to embeddings.
6. An averaged embedding is stored in `src/auth/encodings.pkl`.
7. The user-to-pill assignment is stored in `src/auth/user_pills.json`.
8. Debug snapshots may be saved to `src/debug_frames/`.

<details>
<summary><strong>Enrollment notes</strong></summary>

- better lighting improves embedding quality
- the current code expects consistent label naming
- enrollment artifacts are written locally inside the repository

</details>

### 2. Authentication and Dispense Workflow

This is the main operational flow for the project.

```mermaid
flowchart TD
    A["Start Cycle"] --> B["Capture Live Face Frame"]
    B --> C["Recognize User"]
    C --> D{"User Matched?"}
    D -->|"No"| E["Stop with auth_failed"]
    D -->|"Yes"| F["Fetch Assigned Pill"]
    F --> G["Trigger Servo for Pill"]
    G --> H["Capture Pill Image"]
    H --> I["Run TFLite Inference"]
    I --> J{"Prediction Matches Expected?"}
    J -->|"Yes"| K["Return success"]
    J -->|"No"| L["Return verification_failed"]
```

#### Detailed Authentication and Dispense Steps

1. The cycle begins from `src/orchestrator.py`.
2. `src/face_auth.py` attempts to recognize the user.
3. If no user is matched, the cycle stops early.
4. If a user is recognized, their assigned pill label is loaded.
5. The servo is moved to the expected dispensing position.
6. The dispensed pill is captured by camera.
7. `src/inference_tflite.py` predicts the pill class.
8. The expected and predicted labels are compared.
9. The system returns a success or verification-failed result.

### 3. Web Application Workflow

The Flask UI is the main interactive surface for the repository.

```mermaid
flowchart LR
    A["Open Flask App"] --> B["Home Page"]
    B --> C["Enroll User"]
    B --> D["Authenticate User"]
    B --> E["Run Full Cycle"]
    B --> F["View Logs"]
    C --> G["face_auth module"]
    D --> H["authentication flow"]
    E --> I["orchestrator flow"]
    F --> J["system.log"]
```

#### Web UI Routes

| Route | Purpose |
| --- | --- |
| `/` | Main dashboard |
| `/video_feed` | Live camera stream |
| `/enroll` | User enrollment |
| `/auth` | Authentication attempt |
| `/dispense` | Full dispensing cycle |
| `/logs` | Read current log output |

### 4. Desktop Simulation Workflow

When Raspberry Pi GPIO support is unavailable, the repository can still simulate the verification stage using stored dataset images.

```mermaid
flowchart TD
    A["Run on Desktop"] --> B["Check GPIO Availability"]
    B --> C{"Running on Pi?"}
    C -->|"Yes"| D["Use Servo and Camera"]
    C -->|"No"| E["Pick Dataset Image"]
    E --> F["Run TFLite Inference"]
    F --> G["Compare Expected and Predicted Label"]
    G --> H["Return Simulated Result"]
```

#### Desktop Simulation Notes

- simulation is mainly handled inside `src/camera_capture.py`
- a random dataset image is selected from the expected class
- this is useful for development, demo runs, and classifier checks without hardware

### 5. State Diagram for the Full Device Flow

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> WaitingForFace
    WaitingForFace --> Authenticated: user matched
    WaitingForFace --> AuthFailed: timeout / no match
    Authenticated --> Dispensing
    Dispensing --> CapturingPill
    CapturingPill --> Verifying
    Verifying --> Success: expected == predicted
    Verifying --> VerificationFailed: mismatch
    AuthFailed --> Idle
    Success --> Idle
    VerificationFailed --> Idle
```

## Repository Structure

```text
Veridose/
|-- Augmented_Dataset_Balanced/   Balanced pill image dataset
|   |-- train/
|   |-- val/
|   `-- test/
|-- docs/                         Additional project documentation
|-- hardware/                     Hardware notes and wiring diagram
|-- models/                       Pill-classification model files
|-- src/                          Main application source
|   |-- auth/                     Stored user embeddings and pill mapping
|   |-- debug_frames/             Debug and captured image outputs
|   |-- models/                   Face-recognition model
|   `-- static/                   Flask static output
|-- validation/                   Validation scripts
|-- requirements.txt             Desktop dependencies
|-- requirements_rpi.txt         Raspberry Pi dependencies
|-- servo_test.py                Servo calibration utility
`-- setup.sh                     Raspberry Pi environment setup
```

## Models and Dataset

### Included Model Assets

| File | Purpose |
| --- | --- |
| `models/final_model_finetuned_int8_calibrated.tflite` | Pill classifier |
| `models/labels.txt` | Pill class labels |
| `models/T_val.json` | Temperature scaling parameter |
| `src/models/mobilefacenet.tflite` | Face embedding model |

### Pill Classes

- Aspirin
- Cetirizine
- Ibuprofen
- Paracetamol

### Dataset Summary

The dataset under `Augmented_Dataset_Balanced/` currently contains:

| Split | Images per class | Total images |
| --- | ---: | ---: |
| Train | 69 | 276 |
| Validation | 16 | 64 |
| Test | 15 | 60 |

Total labeled images: `400`

### Data Flow Through the ML Pipeline

```mermaid
flowchart LR
    A["Input Image"] --> B["Resize and Preprocess"]
    B --> C["TFLite Inference"]
    C --> D["Raw Output / Logits"]
    D --> E["Temperature Scaling"]
    E --> F["Calibrated Probabilities"]
    F --> G["Top Prediction"]
```

## Hardware Requirements

Expected hardware for Raspberry Pi deployment:

- Raspberry Pi 4 or Raspberry Pi 5
- USB webcam for user-face capture
- Raspberry Pi camera for pill verification
- servo motor such as SG90
- stable 5V power supply
- jumper wires and mounting structure

### Hardware Interaction Path

```mermaid
flowchart LR
    A["Raspberry Pi"] --> B["USB Camera"]
    A --> C["Pi Camera"]
    A --> D["GPIO / pigpio"]
    D --> E["Servo Motor"]
```

### Important Hardware Note

The current repository contains more than one servo mapping approach:

- `src/servo_control.py` uses a single pin and angle map for four labels
- `src/face_auth.py` uses GPIO pin mappings for two labels

That should be unified before production deployment.

## Software Requirements

### Desktop / Development

- Python `3.10`
- dependencies from `requirements.txt`
- TensorFlow, OpenCV, Flask, MediaPipe, and utilities

### Raspberry Pi

- Python `3.11`
- dependencies from `requirements_rpi.txt`
- `pigpiod`
- `rpicam-still` or `libcamera-jpeg`

## Installation

### Desktop Setup

```powershell
git clone https://github.com/<your-username>/Veridose.git
cd Veridose

py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

Optional PowerShell helper:

```powershell
cd src
.\setup.ps1
```

### Raspberry Pi Setup

```bash
git clone https://github.com/<your-username>/Veridose.git
cd Veridose
chmod +x setup.sh
./setup.sh
source venv311/bin/activate
sudo systemctl start pigpiod
```

## How to Run

### Run the Flask Interface

```bash
cd src
python web_app.py
```

Open:

```text
http://localhost:5000
```

### Run the Full Orchestrator

```bash
cd src
python orchestrator.py
```

### Run Face Authentication Script

```bash
cd src
python face_auth.py
```

The script currently expects interactive mode selection such as:

- `enroll`
- `auth`

### Run Servo Calibration

```bash
python servo_test.py
```

## Validation

Validation-related code is located under `validation/`.

Main validation script:

- `validation/run_batch_test.py`

Suggested validation directions for future work:

- batch classifier accuracy checks
- confusion matrix reporting
- calibration analysis
- end-to-end workflow regression tests

## Known Integration Notes

This README is written to match the repository as it currently exists. A few areas still need cleanup if the project is being prepared for serious deployment or public presentation:

1. Flask routes and script APIs are not fully standardized across modules.
2. Servo mapping logic is inconsistent between files.
3. Some runtime artifacts and local-generated files are committed in the repository.
4. There is currently no dedicated license file in the project root.

## License

No license file is currently included in this repository. Add one before public redistribution if you want to define reuse terms clearly.
