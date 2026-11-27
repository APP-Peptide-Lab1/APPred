#!/bin/bash

set -e

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USER_BIN="$HOME/.local/bin"

echo "=================================="
echo "       APPred Installation"
echo "=================================="

# ==================================================
# CHECK PYTHON
# ==================================================

if ! command -v python3.13 >/dev/null 2>&1; then
    echo "ERROR: Python 3.13 is required."
    echo "Please install Python 3.13 before proceeding."
    exit 1
fi

PYTHON_CMD="python3.13"

# Check venv module
if ! "$PYTHON_CMD" -m venv --help >/dev/null 2>&1; then
    echo "ERROR: Python 3.13 venv module is unavailable."
    echo "Install using: sudo apt install python3.13-venv"
    exit 1
fi

# ==================================================
# CHECK PERL
# ==================================================

if ! command -v perl >/dev/null 2>&1; then
    echo "ERROR: Perl is required."
    echo "Install using: sudo apt install perl"
    exit 1
fi

# ==================================================
# CHECK REQUIRED FILES
# ==================================================

REQUIRED_FILES=(
    "app.py"
    "APPred"
    "requirements.txt"
    "scripts/fasta2sfasta.pl"
    "scripts/pro2aac_split.pl"
    "scripts/APPred_random_forest_predict.py"
    "Split4_Random_Forest_Independent_Test/Split4_Random_Forest_trained_model.joblib"
)

for FILE in "${REQUIRED_FILES[@]}"; do
    if [ ! -f "$APP_DIR/$FILE" ]; then
        echo "ERROR: Missing required file: $FILE"
        exit 1
    fi
done

#=================================================
# CREATE VIRTUAL ENVIRONMENT
# ==================================================

if [ ! -d "$APP_DIR/venv" ]; then
    echo "Creating Python virtual environment..."
    "$PYTHON_CMD" -m venv "$APP_DIR/venv"
else
    echo "Existing virtual environment found."
fi

VENV_PYTHON="$APP_DIR/venv/bin/python"

# ==================================================
# UPGRADE PIP
# ==================================================

echo "Upgrading pip..."

"$VENV_PYTHON" -m pip install --upgrade pip

# ==================================================
# INSTALL DEPENDENCIES
# ==================================================

echo "Installing Python dependencies..."

"$VENV_PYTHON" -m pip install -r "$APP_DIR/requirements.txt"

# ==================================================
# CREATE LAUNCHER
# ==================================================

echo "Setting executable permission..."

chmod +x "$APP_DIR/APPred"

# ==================================================
# CREATE TERMINAL COMMAND
# ==================================================

mkdir -p "$USER_BIN"

ln -sfn "$APP_DIR/APPred" "$USER_BIN/APPred"

echo ""
echo "=================================="
echo "APPred installation completed!"
echo "=================================="
echo ""
echo "Run APPred using:"
echo "APPred -i input.fasta"
echo ""
echo "If command is not found, add ~/.local/bin to PATH."
