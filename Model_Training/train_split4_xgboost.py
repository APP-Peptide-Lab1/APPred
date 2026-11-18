# ==============================================================
# SPLIT4 + XGBOOST
# Final model training and independent test evaluation
# ==============================================================

import os
import json
import joblib
import sklearn
import xgboost
import numpy as np
import pandas as pd

from datetime import datetime

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    matthews_corrcoef,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# ==============================================================
# 1. FILE PATHS
# ==============================================================

from pathlib import Path

# Repository root
REPO_DIR = Path(__file__).resolve().parents[1]

# Split4 processed datasets
BASE_DIR = REPO_DIR / "processed_datasets" / "split4"

TRAIN_FILE = BASE_DIR / "train_80_with_ID.csv"
TEST_FILE = BASE_DIR / "test_20_with_ID.csv"

# Save new training outputs separately
OUTPUT_DIR = (
    REPO_DIR
    / "Model_Training"
    / "Results"
    / "Split4_XGBoost"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================
# 2. COLUMN SETTINGS
# ==============================================================

ID_COLUMN = "Sample_ID"
LABEL_COLUMN = "Label"

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

# Expected 80 Split4 features

EXPECTED_FEATURES = [
    f"{aa}_part{part}"
    for part in range(1, 5)
    for aa in AMINO_ACIDS
]

print("\nTotal expected Split4 features:", len(EXPECTED_FEATURES))


# ==============================================================
# 3. LOAD DATASETS
# ==============================================================

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

print("\nTraining dataset shape:", train_df.shape)
print("Testing dataset shape:", test_df.shape)


# ==============================================================
# 4. CHECK REQUIRED COLUMNS
# ==============================================================

for dataset_name, df in [
    ("Training", train_df),
    ("Testing", test_df)
]:

    required_columns = [ID_COLUMN, LABEL_COLUMN]

    for col in required_columns:

        if col not in df.columns:

            raise ValueError(
                f"{col} column is missing from {dataset_name} dataset."
            )

    missing_features = [
        feature for feature in EXPECTED_FEATURES
        if feature not in df.columns
    ]

    if missing_features:

        raise ValueError(
            f"Missing features in {dataset_name} dataset: "
            f"{missing_features}"
        )

    extra_columns = [
        col for col in df.columns
        if col not in EXPECTED_FEATURES
        and col not in [ID_COLUMN, LABEL_COLUMN]
    ]

    if extra_columns:

        raise ValueError(
            f"Unexpected columns in {dataset_name} dataset: "
            f"{extra_columns}"
        )


# ==============================================================
# 5. EXTRACT SAMPLE IDs, FEATURES AND LABELS
# ==============================================================

# Sample_ID is retained for tracking only.
# It is NOT used as a model feature.

train_ids = train_df[ID_COLUMN].copy()
test_ids = test_df[ID_COLUMN].copy()

# Select exactly 80 Split4 features in the correct order.

X_train = train_df[EXPECTED_FEATURES].copy()
X_test = test_df[EXPECTED_FEATURES].copy()

y_train = train_df[LABEL_COLUMN].copy()
y_test = test_df[LABEL_COLUMN].copy()


# ==============================================================
# 6. CONVERT FEATURES TO NUMERIC VALUES
# ==============================================================

X_train = X_train.apply(pd.to_numeric, errors="coerce")
X_test = X_test.apply(pd.to_numeric, errors="coerce")


# ==============================================================
# 7. CONVERT LABELS
# ==============================================================

def convert_labels(labels):

    labels = pd.to_numeric(labels, errors="raise")

    unique_labels = set(labels.dropna().unique())

    if unique_labels == {-1, 1}:

        labels = labels.map({
            -1: 0,
            1: 1
        })

    elif unique_labels.issubset({0, 1}):

        labels = labels.astype(int)

    else:

        raise ValueError(
            f"Unexpected label values: {unique_labels}"
        )

    if labels.isna().any():

        raise ValueError("Missing values detected in labels.")

    return labels.astype(int)


y_train = convert_labels(y_train)
y_test = convert_labels(y_test)


# ==============================================================
# 8. DATA VALIDATION
# ==============================================================

print("\n---------------- DATA VALIDATION ----------------")

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("Training features:", X_train.shape[1])
print("Testing features:", X_test.shape[1])

print("\nTraining class distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting class distribution:")
print(y_test.value_counts().sort_index())

print("\nMissing values in training features:",
      X_train.isna().sum().sum())

print("Missing values in testing features:",
      X_test.isna().sum().sum())

print("\nFeature order identical:",
      list(X_train.columns) == list(X_test.columns))

if X_train.shape[1] != 80:
    raise ValueError("Training dataset does not contain 80 features.")

if X_test.shape[1] != 80:
    raise ValueError("Testing dataset does not contain 80 features.")

if X_train.isna().all().any():
    raise ValueError(
        "At least one training feature contains only missing values."
    )

if y_train.nunique() != 2 or y_test.nunique() != 2:
    raise ValueError("Both datasets must contain both classes.")


# ==============================================================
# 9. DEFINE XGBOOST CLASSIFIER
# ==============================================================

# Parameters retained from the earlier Split4-XGBoost workflow.

xgb_model = XGBClassifier(

    n_estimators=100,

    max_depth=6,

    learning_rate=0.3,

    subsample=1.0,

    colsample_bytree=1.0,

    objective="binary:logistic",

    eval_metric="logloss",

    random_state=42,

    n_jobs=-1

)


# ==============================================================
# 10. TRAIN MODEL USING COMPLETE 80% TRAINING DATASET
# ==============================================================

print("\n---------------- MODEL TRAINING ----------------")

print("Training Split4 + XGBoost model...")

xgb_model.fit(
    X_train,
    y_train
)

print("Model training completed successfully.")


# ==============================================================
# 11. SAVE TRAINED MODEL
# ==============================================================

MODEL_FILE = os.path.join(
    OUTPUT_DIR,
    "Split4_XGBoost_Model.json"
)

xgb_model.save_model(MODEL_FILE)

# Also save a joblib copy for convenient Python loading.

JOBLIB_FILE = os.path.join(
    OUTPUT_DIR,
    "Split4_XGBoost_Model.pkl"
)

joblib.dump(
    xgb_model,
    JOBLIB_FILE,
    compress=3
)

print("\nTrained XGBoost model saved:")
print(MODEL_FILE)

print(JOBLIB_FILE)


# ==============================================================
# 12. INDEPENDENT 20% TESTING
# ==============================================================

print("\n---------------- INDEPENDENT TESTING ----------------")

y_pred = xgb_model.predict(X_test)

# Probability of positive class (APP = 1)

y_prob = xgb_model.predict_proba(X_test)[:, 1]


# ==============================================================
# 13. CALCULATE PERFORMANCE METRICS
# ==============================================================

accuracy = accuracy_score(y_test, y_pred)

sensitivity = recall_score(
    y_test,
    y_pred,
    pos_label=1,
    zero_division=0
)

specificity = recall_score(
    y_test,
    y_pred,
    pos_label=0,
    zero_division=0
)

precision = precision_score(
    y_test,
    y_pred,
    pos_label=1,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    pos_label=1,
    zero_division=0
)

mcc = matthews_corrcoef(y_test, y_pred)

roc_auc = roc_auc_score(y_test, y_prob)


# ==============================================================
# 14. CONFUSION MATRIX
# ==============================================================

tn, fp, fn, tp = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
).ravel()


print("\n---------------- PERFORMANCE RESULTS ----------------")

print(f"Accuracy      : {accuracy:.3f}")
print(f"Sensitivity   : {sensitivity:.3f}")
print(f"Specificity   : {specificity:.3f}")
print(f"Precision     : {precision:.3f}")
print(f"F1-score      : {f1:.3f}")
print(f"MCC           : {mcc:.3f}")
print(f"ROC-AUC       : {roc_auc:.3f}")

print("\nConfusion Matrix:")

print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)


# ==============================================================
# 15. CLASSIFICATION REPORT
# ==============================================================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Non-APP", "APP"],
        digits=4,
        zero_division=0
    )
)


# ==============================================================
# 16. SAVE INDEPENDENT TEST PREDICTIONS
# ==============================================================

prediction_df = pd.DataFrame({

    "Sample_ID": test_ids,

    "Actual_Label": y_test,

    "Predicted_Label": y_pred,

    "APP_Probability": y_prob

})

PREDICTION_FILE = os.path.join(
    OUTPUT_DIR,
    "Independent_Test_Predictions.csv"
)

prediction_df.to_csv(
    PREDICTION_FILE,
    index=False
)

print("\nTest predictions saved:")
print(PREDICTION_FILE)


# ==============================================================
# 17. SAVE PERFORMANCE METRICS
# ==============================================================

metrics_df = pd.DataFrame({

    "Metric": [
        "Accuracy",
        "Sensitivity",
        "Specificity",
        "Precision",
        "F1-score",
        "MCC",
        "ROC-AUC",
        "TN",
        "FP",
        "FN",
        "TP"
    ],

    "Value": [
        accuracy,
        sensitivity,
        specificity,
        precision,
        f1,
        mcc,
        roc_auc,
        tn,
        fp,
        fn,
        tp
    ]

})

METRICS_FILE = os.path.join(
    OUTPUT_DIR,
    "Independent_Test_Performance.csv"
)

metrics_df.to_csv(
    METRICS_FILE,
    index=False
)


# ==============================================================
# 18. SAVE FEATURE NAMES
# ==============================================================

FEATURE_FILE = os.path.join(
    OUTPUT_DIR,
    "Split4_Feature_Names.json"
)

with open(FEATURE_FILE, "w") as f:

    json.dump(
        EXPECTED_FEATURES,
        f,
        indent=4
    )


# ==============================================================
# 19. SAVE FEATURE IMPORTANCE
# ==============================================================

importance_df = pd.DataFrame({

    "Feature": EXPECTED_FEATURES,

    "Importance": xgb_model.feature_importances_

})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

IMPORTANCE_FILE = os.path.join(
    OUTPUT_DIR,
    "XGBoost_Feature_Importance.csv"
)

importance_df.to_csv(
    IMPORTANCE_FILE,
    index=False
)

print("\nFeature importance saved:")
print(IMPORTANCE_FILE)


# ==============================================================
# 20. SAVE MODEL METADATA
# ==============================================================

metadata = {

    "model_name": "Split4_XGBoost",

    "feature_type": "Split4",

    "number_of_features": 80,

    "amino_acid_order": AMINO_ACIDS,

    "number_of_training_samples": int(len(X_train)),

    "number_of_independent_test_samples": int(len(X_test)),

    "positive_class": "APP",

    "positive_label": 1,

    "negative_class": "Non-APP",

    "negative_label": 0,

    "label_mapping": {
        "-1": 0,
        "1": 1
    },

    "preprocessing": "No scaling or imputation",

    "classifier": "XGBClassifier",

    "xgboost_parameters": xgb_model.get_params(),

    "random_state": 42,

    "sklearn_version": sklearn.__version__,

    "xgboost_version": xgboost.__version__,

    "numpy_version": np.__version__,

    "pandas_version": pd.__version__,

    "training_date": datetime.now().isoformat(),

    "performance": {

        "accuracy": float(accuracy),

        "sensitivity": float(sensitivity),

        "specificity": float(specificity),

        "precision": float(precision),

        "f1_score": float(f1),

        "mcc": float(mcc),

        "roc_auc": float(roc_auc),

        "TN": int(tn),

        "FP": int(fp),

        "FN": int(fn),

        "TP": int(tp)

    }

}

METADATA_FILE = os.path.join(
    OUTPUT_DIR,
    "Model_Metadata.json"
)

with open(METADATA_FILE, "w") as f:

    json.dump(
        metadata,
        f,
        indent=4,
        default=str
    )


# ==============================================================
# 21. FINAL SUMMARY
# ==============================================================

print("\n====================================================")
print("SPLIT4 + XGBOOST MODEL COMPLETED")
print("====================================================")

print("\nModel directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")

print("1. Split4_XGBoost_Model.json")
print("2. Split4_XGBoost_Model.pkl")
print("3. Split4_Feature_Names.json")
print("4. Model_Metadata.json")
print("5. Independent_Test_Predictions.csv")
print("6. Independent_Test_Performance.csv")
print("7. XGBoost_Feature_Importance.csv")

print("\nAll files saved successfully.")
