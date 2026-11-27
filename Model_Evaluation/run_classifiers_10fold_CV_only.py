#!/usr/bin/env python3

"""
Complete workflow:

1. Perform stratified 10-fold CV using ONLY the supplied training dataset.
2. Report CV metrics as mean +/- sample SD across folds.
3. Save fold-wise metrics and out-of-fold predictions.
4. Do NOT load, fit on, or evaluate an independent test dataset.

Sample_ID is retained for prediction tracking but excluded from model features.
"""

import os
import json
import warnings
import sys

import numpy as np
import pandas as pd
import sklearn


from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score
)

from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

try:
    import xgboost
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

# ============================================================
# GLOBAL RANDOM SEED FOR REPRODUCIBILITY
# ============================================================

GLOBAL_RANDOM_SEED = 42

np.random.seed(GLOBAL_RANDOM_SEED)
# ============================================================
# USER SETTINGS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

TRAIN_FILE = (
    ROOT_DIR
    / "processed_datasets"
    / "split4"
    / "train_80_with_ID.csv"
)

N_SPLITS = 10
RANDOM_STATE = 42

LABEL_CANDIDATES = [
    "Label", "label", "class", "Class", "target", "Target"
]

ID_COLUMN = "Sample_ID"

METRIC_NAMES = [
    "Accuracy",
    "Sensitivity",
    "Specificity",
    "Precision",
    "F1_score",
    "MCC",
    "ROC_AUC"
]


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def find_label_column(df, file_name):

    label_col = next(
        (col for col in LABEL_CANDIDATES if col in df.columns),
        None
    )

    if label_col is None:
        raise ValueError(
            f"Label column not found in {file_name}"
        )

    return label_col


def convert_labels(series, file_name):

    values = pd.to_numeric(series, errors="raise")

    unique_values = set(values.dropna().unique())

    if unique_values.issubset({-1, 1}):
        return values.map({-1: 0, 1: 1}).astype(int)

    if unique_values.issubset({0, 1}):
        return values.astype(int)

    raise ValueError(
        f"{file_name}: invalid labels: {unique_values}"
    )


def load_dataset(file_name):

    if not os.path.isfile(file_name):
        raise FileNotFoundError(file_name)

    df = pd.read_csv(file_name)

    label_col = find_label_column(df, file_name)

    # Sample_ID is compulsory
    id_columns = [
        col for col in df.columns
        if col.strip().lower() == ID_COLUMN.lower()
    ]

    if len(id_columns) != 1:
        raise ValueError(
            f"{file_name}: exactly one Sample_ID column is required."
        )

    id_col = id_columns[0]

    # Do not silently discard records
    if df[label_col].isna().any():
        raise ValueError(
            f"Missing labels found in {file_name}"
        )

    if df[id_col].isna().any():
        raise ValueError(
            f"Missing Sample_ID values in {file_name}"
        )

    sample_ids = df[id_col].astype(str).to_numpy()

    # IDs must be unique
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError(
            f"Duplicate Sample_ID values found in {file_name}"
        )

    y = convert_labels(df[label_col], file_name)

    # Exclude both Label and Sample_ID from model features
    X = df.drop(
        columns=[label_col, id_col]
    )

    X = X.apply(pd.to_numeric, errors="coerce")

    if X.shape[1] == 0:
        raise ValueError(
            f"No feature columns found in {file_name}"
        )

    return X, y.to_numpy(dtype=int), sample_ids


# Load ONLY the training dataset. The independent test file is not read.
X_train_df, y_train, train_ids = load_dataset(TRAIN_FILE)

X_train = X_train_df.to_numpy(dtype=float)

if not np.isfinite(X_train).any():
    raise ValueError("No finite training feature values found.")

if len(np.unique(y_train)) != 2:
    raise ValueError("Training dataset must contain both classes.")

if min(np.bincount(y_train)) < N_SPLITS:
    raise ValueError(
        f"Insufficient training samples for {N_SPLITS}-fold CV."
    )


print("=" * 80)
print("CROSS-VALIDATION ONLY — NO INDEPENDENT TESTING")
print("=" * 80)

print("Training file:", TRAIN_FILE)
print("Training shape:", X_train.shape)
print("Training class counts:",
      dict(zip(*np.unique(y_train, return_counts=True))))
print("Training IDs unique:", len(set(train_ids)) == len(train_ids))


# ============================================================
# CLASSIFIERS
# ============================================================

models = {

    "Logistic_Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression())
    ]),

    "ANN_MLP": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", MLPClassifier())
    ]),

    "KNN": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", KNeighborsClassifier())
    ]),

    "Random_Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier())
    ]),

    "Decision_Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", DecisionTreeClassifier())
    ]),

    "AdaBoost": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", AdaBoostClassifier())
    ]),

    "Naive_Bayes": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", GaussianNB())
    ]),

    "SVM": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", SVC())
    ])
}


if XGBOOST_AVAILABLE:

    models["XGBoost"] = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", XGBClassifier())
    ])

else:

    warnings.warn(
        "XGBoost is not installed. It will be skipped."
    )


# ============================================================
# POSITIVE CLASS SCORES
# ============================================================

def get_positive_scores(model, features):

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(features)

        classes = list(model.classes_)

        return probabilities[:, classes.index(1)]

    if hasattr(model, "decision_function"):

        scores = np.asarray(
            model.decision_function(features)
        ).ravel()

        classes = list(model.classes_)

        return scores if classes.index(1) == 1 else -scores

    return None


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, y_pred, y_score=None):

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    sensitivity = (
        tp / (tp + fn)
        if (tp + fn) else np.nan
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) else np.nan
    )

    try:

        auc = (
            roc_auc_score(y_true, y_score)
            if y_score is not None else np.nan
        )

    except ValueError:

        auc = np.nan

    return {

        "Accuracy": accuracy_score(y_true, y_pred),

        "Sensitivity": sensitivity,

        "Specificity": specificity,

        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),

        "F1_score": f1_score(
            y_true, y_pred, zero_division=0
        ),

        "MCC": matthews_corrcoef(y_true, y_pred),

        "ROC_AUC": auc,

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

cv_dir = os.path.join(
    OUTPUT_DIR,
    "training_10fold_CV"
)

os.makedirs(cv_dir, exist_ok=True)

cv_fold_rows = []
cv_summary_rows = []
cv_prediction_rows = []

parameter_dict = {}


# ============================================================
# STRATIFIED 10-FOLD CV
# ============================================================

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

cv_splits = list(
    cv.split(X_train, y_train)
)


# ============================================================
# CLASSIFIER LOOP
# ============================================================

for model_number, (model_name, estimator) in enumerate(models.items()):

    print("\n" + "=" * 70)
    print("Classifier:", model_name)
    print("=" * 70)

    fold_metric_values = {
        metric: []
        for metric in METRIC_NAMES
    }

    # --------------------------------------------------------
    # A. CROSS-VALIDATION
    # --------------------------------------------------------

    for fold_no, (train_idx, valid_idx) in enumerate(
        cv_splits,
        start=1
    ):

        fold_model = clone(estimator)

        X_fold_train = X_train[train_idx]
        X_fold_valid = X_train[valid_idx]

        y_fold_train = y_train[train_idx]
        y_fold_valid = y_train[valid_idx]

        fold_model.fit(
            X_fold_train,
            y_fold_train
        )

        fold_pred = fold_model.predict(
            X_fold_valid
        )

        fold_score = get_positive_scores(
            fold_model,
            X_fold_valid
        )

        metrics = calculate_metrics(
            y_fold_valid,
            fold_pred,
            fold_score
        )

        cv_fold_rows.append({

            "Classifier": model_name,
            "Fold": fold_no,

            "N_train": len(train_idx),
            "N_validation": len(valid_idx),

            **metrics
        })

        for metric in METRIC_NAMES:

            fold_metric_values[metric].append(
                metrics[metric]
            )

        # Save predictions with the correct peptide IDs
        for j, sample_index in enumerate(valid_idx):

            cv_prediction_rows.append({

                "Classifier": model_name,

                "Sample_ID": train_ids[sample_index],

                "Fold": fold_no,

                "Actual_Label": int(y_fold_valid[j]),

                "Predicted_Label": int(fold_pred[j]),

                "Positive_Class_Score": (
                    float(fold_score[j])
                    if fold_score is not None
                    else np.nan
                )
            })

    # --------------------------------------------------------
    # CV MEAN AND SD
    # --------------------------------------------------------

    cv_row = {
        "Classifier": model_name
    }

    for metric in METRIC_NAMES:

        vals = np.asarray(
            fold_metric_values[metric],
            dtype=float
        )

        mean_val = float(np.nanmean(vals))

        sd_val = (
            float(np.nanstd(vals, ddof=1))
            if np.isfinite(vals).sum() > 1
            else np.nan
        )

        cv_row[f"{metric}_Mean"] = mean_val
        cv_row[f"{metric}_SD"] = sd_val

        cv_row[f"{metric}_Mean_SD"] = (

            f"{mean_val:.3f} ± {sd_val:.3f}"

            if np.isfinite(mean_val)
            and np.isfinite(sd_val)

            else "NA"
        )

    cv_summary_rows.append(cv_row)

    # Save the estimator configuration used in cross-validation.
    parameter_dict[model_name] = {
        key: repr(value)
        for key, value in estimator.get_params(deep=True).items()
    }

    print("CV Accuracy:",
          cv_row["Accuracy_Mean_SD"])

    print("CV MCC:",
          cv_row["MCC_Mean_SD"])

    print("CV ROC-AUC:",
          cv_row["ROC_AUC_Mean_SD"])

# ============================================================
# SAVE CV RESULTS ONLY
# ============================================================

cv_fold_df = pd.DataFrame(cv_fold_rows)
cv_summary_df = pd.DataFrame(cv_summary_rows)
cv_prediction_df = pd.DataFrame(cv_prediction_rows)

# Fold-wise performance metrics
cv_fold_df.to_csv(
    os.path.join(cv_dir, "cv_fold_results.csv"),
    index=False,
    float_format="%.6f"
)

# Mean +/- SD across the ten CV folds
cv_summary_df.to_csv(
    os.path.join(cv_dir, "cv_summary_mean_SD.csv"),
    index=False,
    float_format="%.6f"
)

# One out-of-fold prediction per peptide per classifier.
# These predictions can be used directly for paired McNemar analysis.
cv_prediction_df.to_csv(
    os.path.join(cv_dir, "all_out_of_fold_predictions.csv"),
    index=False,
    float_format="%.10f"
)

# Retain the alternate filename used in the earlier workflow.
cv_prediction_df.to_csv(
    os.path.join(cv_dir, "cv_out_of_fold_predictions.csv"),
    index=False,
    float_format="%.10f"
)

# Save classifier configurations used in CV.
with open(
    os.path.join(OUTPUT_DIR, "model_parameters.json"),
    "w"
) as f:
    json.dump(parameter_dict, f, indent=4)

print("\n" + "=" * 80)
print("CROSS-VALIDATION COMPLETED")
print("=" * 80)
print("Results saved in:", cv_dir)
print("No independent test dataset was loaded or evaluated.")
