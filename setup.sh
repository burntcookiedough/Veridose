#!/bin/bash
set -e

VENV_NAME="venv310"
REQ_FILE="requirements_rpi.txt"

echo "Veri-Dose Raspberry Pi setup starting..."

# ---- Check Python 3.10 availability ----
if command -v python3.10 &>/dev/null; then
    PY_VER=$(python3.10 --version)
    echo "Found $PY_VER"
else
    echo "Python 3.10 not found. Please install Python 3.10 (64-bit) and try again."
    exit 1
fi

# ---- Create venv with Python 3.10 ----
if [ ! -d "$VENV_NAME" ]; then
    echo "Creating Python 3.10 virtual environment: $VENV_NAME"
    python3.10 -m venv "$VENV_NAME"
else
    echo "Virtual environment $VENV_NAME already exists, skipping."
fi

# ---- Activate venv ----
echo "Activating virtual environment..."
# shellcheck disable=SC1090
source "$VENV_NAME/bin/activate"

# ---- Upgrade pip / setuptools / wheel ----
echo "Upgrading pip, setuptools and wheel..."
python -m pip install --upgrade pip setuptools wheel

# ---- Install Raspberry Pi runtime helpers ----
echo "Installing platform-specific helpers..."
# On Pi, tflite-runtime is better than full tensorflow
pip install --upgrade tflite-runtime --prefer-binary --no-cache-dir || true

# ---- Install requirements ----
if [ -f "$REQ_FILE" ]; then
    echo "Installing requirements from $REQ_FILE..."
    python -m pip install -r "$REQ_FILE" --prefer-binary
    if [ $? -eq 0 ]; then
        echo "All requirements installed successfully."
    else
        echo "Some dependencies failed. Please check logs."
    fi
else
    echo "$REQ_FILE not found. Please place the correct requirements file in the project root."
    exit 1
fi

# ---- Create project folders ----
echo "Creating project folders..."
mkdir -p models
mkdir -p data/verification_runs
mkdir -p auth

echo "Setup complete!"
echo "To activate the environment later, run: source $VENV_NAME/bin/activate"
