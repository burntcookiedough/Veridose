# 🚀 Veri-Dose Windows setup script (robust)
# Run in PowerShell:  .\setup.ps1

$VenvName = "venv310"
$ReqFile = "requirements.txt"

Write-Host "🚀 Veri-Dose Windows setup starting..."

# ---- Check Python 3.10 availability ----
$py310 = & py -3.10 --version 2>$null
if (-not $?) {
    Write-Error "❌ Python 3.10 not found. Install Python 3.10 (64-bit) and try again."
    exit 1
} else {
    Write-Host "✅ Found $py310"
}

# ---- Create venv with Python 3.10 ----
if (-Not (Test-Path $VenvName)) {
    Write-Host "📦 Creating Python 3.10 virtual environment: $VenvName"
    py -3.10 -m venv $VenvName
} else {
    Write-Host "ℹ️  Virtual environment $VenvName already exists, skipping."
}

# ---- Activate venv ----
Write-Host "🔑 Activating virtual environment..."
& "$PSScriptRoot\$VenvName\Scripts\Activate.ps1"

# ---- Upgrade pip / setuptools / wheel ----
Write-Host "⬆️  Upgrading pip, setuptools and wheel..."
python -m pip install --upgrade pip setuptools wheel

# ---- Install MSVC runtime helper ----
Write-Host "🔧 Installing msvc-runtime (helps MediaPipe on Windows)..."
python -m pip install --upgrade msvc-runtime --prefer-binary --no-cache-dir

# ---- Install requirements ----
if (Test-Path $ReqFile) {
    Write-Host "📥 Installing requirements from $ReqFile..."
    python -m pip install -r $ReqFile --prefer-binary
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✅ All requirements installed successfully."
    } else {
        Write-Warning "⚠️ Some dependencies failed. Please check logs."
    }
} else {
    Write-Error "❌ $ReqFile not found. Please place the correct requirements file in the project root."
    exit 1
}

# ---- Create project folders ----
Write-Host "📂 Creating project folders..."
New-Item -ItemType Directory -Force -Path "models" | Out-Null
New-Item -ItemType Directory -Force -Path "data\verification_runs" | Out-Null
New-Item -ItemType Directory -Force -Path "auth" | Out-Null

Write-Host "✅ Setup complete!"
Write-Host "➡️ To activate the environment later: .\$VenvName\Scripts\Activate.ps1"
