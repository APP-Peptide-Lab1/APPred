#!/bin/bash

set -e

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$APP_DIR/venv/bin/python"

echo "=================================="
echo " APPred Installation Verification"
echo "=================================="

# ==================================================
# CHECK VIRTUAL ENVIRONMENT
# ==================================================

if [ ! -x "$PYTHON" ]; then
    echo "ERROR: Virtual environment not found."
    echo "Run ./install.sh first."
    exit 1
fi

# ==================================================
# CHECK PYTHON VERSION
# ==================================================

echo ""
echo "Python version:"
"$PYTHON" --version

# ==================================================
# CHECK PYTHON PACKAGES
# ==================================================

echo ""
echo "Checking Python packages:"

"$PYTHON" -c "
import numpy
import pandas
import sklearn
import joblib

print('NumPy:', numpy.__version__)
print('Pandas:', pandas.__version__)
print('Scikit-learn:', sklearn.__version__)
print('Joblib:', joblib.__version__)
"

# ==================================================
# CHECK PERL
# ==================================================

echo ""
echo "Checking Perl:"

if command -v perl >/dev/null 2>&1; then
    perl --version | head -n 2
else
    echo "ERROR: Perl is not installed."
    exit 1
fi

# ==================================================
# CHECK REQUIRED FILES
# ==================================================

echo ""
echo "Checking APPred files:"

REQUIRED_FILES=(
    "app.py"
    "APPred"
    "scripts/fasta2sfasta.pl"
    "scripts/pro2aac_split.pl"
    "scripts/APPred_random_forest_predict.py"
    "Split4_Random_Forest_Independent_Test/Split4_Random_Forest_trained_model.joblib"
)

for FILE in "${REQUIRED_FILES[@]}"; do

    if [ -f "$APP_DIR/$FILE" ]; then
        echo "OK: $FILE"
    else
        echo "ERROR: MISSING: $FILE"
        exit 1
    fi

done

# ==================================================
# CHECK MODEL LOADING
# ==================================================

echo ""
echo "Checking Random Forest model loading:"

"$PYTHON" -c "
import joblib

model_path = '$APP_DIR/Split4_Random_Forest_Independent_Test/Split4_Random_Forest_trained_model.joblib'

model = joblib.load(model_path)

print('Random Forest model loaded successfully.')
print('Model type:', type(model).__name__)
"

# ==================================================
# COMPLETION
# ==================================================

echo ""
echo "=================================="
echo " APPred installation verified!"
echo "=================================="
