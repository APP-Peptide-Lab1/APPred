#!/bin/bash

set -e

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USER_BIN="$HOME/.local/bin"

echo "=================================="
echo "       APPred Installation"
echo "=================================="

# Check Python
if ! command -v python3.13 >/dev/null 2>&1; then
    echo "ERROR: Python 3.13 is required."
    exit 1
fi

PYTHON_CMD="python3.13"

# Check Perl
if ! command -v perl >/dev/null 2>&1; then
    echo "ERROR: Perl is required."
    echo "Install using: sudo apt install perl"
    exit 1
fi

# Check required files
for FILE in \
    app.py \
    requirements.txt \
    scripts/fasta2sfasta.pl \
    scripts/pro2aac_split.pl \
    scripts/APPred_xgboost_predict.py \
    Final_Split4_XGBoost_Model/Split4_XGBoost_Model.json \
    Final_Split4_XGBoost_Model/Split4_Feature_Names.json
do
    if [ ! -f "$APP_DIR/$FILE" ]; then
        echo "ERROR: Missing file: $FILE"
        exit 1
    fi
done

# Create virtual environment
if [ ! -d "$APP_DIR/venv" ]; then
    echo "Creating virtual environment..."
    "$PYTHON_CMD" -m venv "$APP_DIR/venv"
fi

VENV_PYTHON="$APP_DIR/venv/bin/python"

# Install dependencies
echo "Installing Python packages..."

"$VENV_PYTHON" -m pip install -r "$APP_DIR/requirements.txt"

# Create launcher
chmod +x "$APP_DIR/APPred"

# Create command accessible from terminal
mkdir -p "$USER_BIN"
ln -sfn "$APP_DIR/APPred" "$USER_BIN/APPred"

echo ""
echo "APPred installation completed successfully."
echo ""
echo "Run using:"
echo "APPred -i input.fasta"

