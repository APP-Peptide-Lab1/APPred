#!/bin/bash

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$APP_DIR/venv/bin/python"

echo "=================================="
echo " APPred Installation Verification"
echo "=================================="

if [ ! -x "$PYTHON" ]; then
    echo "ERROR: Virtual environment not found."
    echo "Run ./install.sh first."
    exit 1
fi

echo ""
echo "Python version:"
"$PYTHON" --version

echo ""
echo "Installed packages:"

"$PYTHON" -c "
import numpy
import pandas
import xgboost

print('NumPy:', numpy.__version__)
print('Pandas:', pandas.__version__)
print('XGBoost:', xgboost.__version__)
"

echo ""
echo "Checking Perl:"
perl --version | head -n 2

echo ""
echo "Checking model files:"

test -f "$APP_DIR/Final_Split4_XGBoost_Model/Split4_XGBoost_Model.json" \
    && echo "Model file: OK" || echo "Model file: MISSING"

test -f "$APP_DIR/Final_Split4_XGBoost_Model/Split4_Feature_Names.json" \
    && echo "Feature names: OK" || echo "Feature names: MISSING"

echo ""
echo "Installation verification completed."
