#!/bin/bash
set -e

echo "🚀 Veri-Dose Raspberry Pi setup starting..."

# ---- Config ----
VENV_NAME="venv310"
REQ_FILE="requirements_rpi.txt"

# ---- Check Python ----
if ! command -v python3.10 &> /dev/null
then
    echo "❌ Python 3.10 not found. Please install Python 3.10 on your Pi."
    exit 1
fi

# ---- Create venv ----
if [ ! -d "$VENV_NAME" ]; then
    echo "📦 Creating Python 3.10 virtual environment: $VENV_NAME"
    python3.10 -m venv $VENV_NAME
else
    echo "ℹ️  Virtual environment $VENV_NAME already exists, skipping."
fi

# ---- Activate venv ----
echo "🔑 Activating virtual environment..."
source $VENV_NAME/bin/activate

# ---- Upgrade pip ----
echo "⬆️  Upgrading pip..."
pip install --upgrade pip

# ---- Install requirements ----
if [ -f "$REQ_FILE" ]; then
    echo "📥 Installing requirements from $REQ_FILE..."
    pip install -r $REQ_FILE
else
    echo "❌ $REQ_FILE not found. Please copy it to the project root."
    exit 1
fi

# ---- Prepare folders ----
echo "📂 Creating project folders..."
mkdir -p models
mkdir -p data/verification_runs
mkdir -p auth

echo "✅ Setup complete!"
echo "➡️  To activate your environment, run: source $VENV_NAME/bin/activate"
