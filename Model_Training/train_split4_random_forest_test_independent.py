#!/usr/bin/env python3
"""
Train Split4 + Random Forest on the complete 80% training dataset
and evaluate it once on the independent 20% test dataset.

No cross-validation is performed.
"""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    classification_report,
)
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore", category=UserWarning)

# ============================================================
# USER SETTINGS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "processed_datasets" / "split4"

TRAIN_FILE = DATA_DIR / "train_80_with_ID.csv"
TEST_FILE = DATA_DIR / "test_20_with_ID.csv"

LABEL_COLUMN = "Label"
ID_COLUMN = "Sample_ID"

OUTPUT_DIR = (
    ROOT_DIR
    / "Model_Training"
    / "Split4_Random_Forest_Independent_Test"
)

# Random Forest settings.
# Keep these identical to the settings used during model selection
# if non-default hyperparameters were used in that analysis.
RF_PARAMETERS = {
    "n_estimators": 100,
    "random_state": 42,
    "n_jobs": -1,
}

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def normalize_labels(series, column_name):
    """Convert common binary encodings (-1/+1 or 0/1) to 0/1."""
    values = set(pd.Series(series).dropna().unique().tolist())

    if values == {-1, 1}:
        return series.map({-1: 0, 1: 1}).astype(int)

    if values == {0, 1}:
        return series.astype(int)

    raise ValueError(
        f"{column_name} must contain binary labels encoded as 0/1 or -1/+1. "
        f"Found: {sorted(values, key=str)}"
    )


def calculate_metrics(y_true, y_pred, y_score):
    """Calculate performance metrics for the positive class (label 1)."""
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    sensitivity = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Sensitivity": sensitivity,
        "Specificity": specificity,
        "Precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "F1_score": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "ROC_AUC": roc_auc_score(y_true, y_score),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("SPLIT4 + RANDOM FOREST: TRAINING AND INDEPENDENT TESTING")
print("=" * 70)

train_path = Path(TRAIN_FILE)
test_path = Path(TEST_FILE)

if not train_path.is_file():
    raise FileNotFoundError(f"Training file not found: {train_path.resolve()}")

if not test_path.is_file():
    raise FileNotFoundError(f"Independent test file not found: {test_path.resolve()}")

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

for column in (LABEL_COLUMN,):
    if column not in train_df.columns:
        raise ValueError(f"'{column}' column is missing from training data.")
    if column not in test_df.columns:
        raise ValueError(f"'{column}' column is missing from test data.")

# Identify the 80 Split4 feature columns from the training file.
excluded_columns = {LABEL_COLUMN, ID_COLUMN}
feature_columns = [c for c in train_df.columns if c not in excluded_columns]

if len(feature_columns) != 80:
    raise ValueError(
        f"Expected 80 Split4 features, but found {len(feature_columns)}. "
        "Check the input files and column names."
    )

missing_test_features = [c for c in feature_columns if c not in test_df.columns]
extra_test_features = [
    c for c in test_df.columns
    if c not in excluded_columns and c not in feature_columns
]

if missing_test_features or extra_test_features:
    raise ValueError(
        "Training and test feature columns do not match.\n"
        f"Missing from test: {missing_test_features}\n"
        f"Extra in test: {extra_test_features}"
    )

# Check that no sample is shared between training and independent test sets.
if ID_COLUMN in train_df.columns and ID_COLUMN in test_df.columns:
    train_ids = set(train_df[ID_COLUMN].astype(str))
    test_ids = set(test_df[ID_COLUMN].astype(str))
    overlap = train_ids.intersection(test_ids)
    if overlap:
        raise ValueError(
            f"Data leakage check failed: {len(overlap)} Sample_ID values "
            "occur in both training and test datasets."
        )

X_train = train_df[feature_columns].apply(pd.to_numeric, errors="coerce")
X_test = test_df[feature_columns].apply(pd.to_numeric, errors="coerce")

y_train = normalize_labels(train_df[LABEL_COLUMN], "Training labels")
y_test = normalize_labels(test_df[LABEL_COLUMN], "Test labels")

if y_train.nunique() != 2:
    raise ValueError("The training dataset must contain both classes (0 and 1).")
if y_test.nunique() != 2:
    raise ValueError("The independent test dataset must contain both classes (0 and 1).")

print(f"\nTraining samples: {len(X_train)}")
print(f"Independent test samples: {len(X_test)}")
print(f"Number of Split4 features: {len(feature_columns)}")
print(f"Training class counts:\n{y_train.value_counts().sort_index()}")
print(f"Test class counts:\n{y_test.value_counts().sort_index()}")

# ============================================================
# TRAIN ON THE COMPLETE 80% TRAINING DATA
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

model = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(**RF_PARAMETERS)),
    ]
)

print("\nTraining Random Forest on the complete 80% training dataset...")
model.fit(X_train, y_train)
print("Model training completed.")

# Save the fitted model.
model_path = OUTPUT_DIR / "Split4_Random_Forest_trained_model.joblib"
joblib.dump(model, model_path)

# ============================================================
# EVALUATE ON THE INDEPENDENT 20% TEST DATASET
# ============================================================

print("\nEvaluating the trained model on the independent 20% test dataset...")

y_pred = model.predict(X_test)
y_score = model.predict_proba(X_test)[:, 1]

metrics = calculate_metrics(y_test, y_pred, y_score)

metrics_df = pd.DataFrame([metrics])
metrics_path = OUTPUT_DIR / "independent_test_metrics.csv"
metrics_df.to_csv(metrics_path, index=False, float_format="%.6f", encoding="utf-8")

# Save predictions with sample identifiers, where available.
predictions = pd.DataFrame()
predictions["Classifier"] = "Random_Forest"

if ID_COLUMN in test_df.columns:
    predictions["Sample_ID"] = test_df[ID_COLUMN].astype(str)
else:
    predictions["Sample_ID"] = [
        f"TEST_{i + 1}" for i in range(len(test_df))
    ]

predictions["Actual_Label"] = y_test.to_numpy()
predictions["Predicted_Label"] = y_pred
predictions["Positive_Class_Score"] = y_score

# Keep the independent-test prediction file in the requested column order.
predictions = predictions[
    [
        "Classifier",
        "Sample_ID",
        "Actual_Label",
        "Predicted_Label",
        "Positive_Class_Score",
    ]
]

predictions_path = OUTPUT_DIR / "independent_test_predictions.csv"
predictions.to_csv(
    predictions_path, index=False, float_format="%.6f", encoding="utf-8"
)

# Save confusion matrix.
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
cm_df = pd.DataFrame(
    cm,
    index=["Actual_0", "Actual_1"],
    columns=["Predicted_0", "Predicted_1"],
)
cm_path = OUTPUT_DIR / "independent_test_confusion_matrix.csv"
cm_df.to_csv(cm_path, encoding="utf-8")

# Save classification report.
report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Negative (0)", "Positive (1)"],
    digits=4,
    zero_division=0,
)
report_path = OUTPUT_DIR / "independent_test_classification_report.txt"
report_path.write_text(report, encoding="utf-8")

# Save feature importance.
rf = model.named_steps["classifier"]
importance_df = pd.DataFrame(
    {
        "Feature": feature_columns,
        "Importance": rf.feature_importances_,
    }
).sort_values("Importance", ascending=False)

importance_path = OUTPUT_DIR / "random_forest_feature_importance.csv"
importance_df.to_csv(
    importance_path, index=False, float_format="%.8f", encoding="utf-8"
)

# Save run details.
run_info = {
    "model": "RandomForestClassifier",
    "feature_representation": "Split4",
    "number_of_features": len(feature_columns),
    "training_samples": len(X_train),
    "independent_test_samples": len(X_test),
    "training_file": str(train_path),
    "independent_test_file": str(test_path),
    "label_column": LABEL_COLUMN,
    "identifier_column": ID_COLUMN,
    "preprocessing": "Median imputation fitted on the complete training dataset",
    "cross_validation_performed": False,
    "random_forest_parameters": RF_PARAMETERS,
}
(OUTPUT_DIR / "run_information.json").write_text(
    json.dumps(run_info, indent=4), encoding="utf-8"
)

# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("INDEPENDENT TEST DATASET RESULTS")
print("=" * 70)

for metric_name, value in metrics.items():
    if isinstance(value, (int, np.integer)):
        print(f"{metric_name:20s}: {value}")
    else:
        print(f"{metric_name:20s}: {value:.4f}")

print("\nConfusion matrix (rows = actual, columns = predicted):")
print(cm_df)

print("\nClassification report:")
print(report)

print("\nFiles saved in:", OUTPUT_DIR.resolve())
print(" - Split4_Random_Forest_trained_model.joblib")
print(" - independent_test_metrics.csv")
print(" - independent_test_predictions.csv")
print(" - independent_test_confusion_matrix.csv")
print(" - independent_test_classification_report.txt")
print(" - random_forest_feature_importance.csv")
print(" - run_information.json")

print("\nCompleted. No cross-validation was performed.")
