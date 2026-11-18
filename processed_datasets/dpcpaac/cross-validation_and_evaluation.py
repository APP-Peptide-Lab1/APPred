#!/usr/bin/env python3

"""
Complete workflow:

1. Perform stratified 5-fold CV using ONLY the 80% training dataset.
2. Report CV metrics as mean +/- sample SD across folds.
3. Refit each classifier on the COMPLETE 80% training dataset.
4. Evaluate the fitted model ONCE on the untouched 20% independent dataset.
5. Report independent-test metrics as estimate +/- stratified-bootstrap SE.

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

from pathlib import Path

# Repository and script directories
REPO_DIR = Path(__file__).resolve().parents[2]
FEATURE_DIR = Path(__file__).resolve().parent

# Input datasets
TRAIN_FILE = FEATURE_DIR / "train_80_with_ID.csv"
TEST_FILE = FEATURE_DIR / "test_20_with_ID.csv"

# Save new results separately to protect existing results
OUTPUT_DIR = (
    REPO_DIR
    / "Model_Evaluation"
    / "cross-validation_results"
    / "dpcpaac_rerun"
)
N_SPLITS = 5
RANDOM_STATE = 42
BOOTSTRAP_ITERATIONS = 1000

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


# Load training and test datasets
X_train_df, y_train, train_ids = load_dataset(TRAIN_FILE)

X_test_df, y_test, test_ids = load_dataset(TEST_FILE)


# ============================================================
# VALIDATE TRAINING AND TEST DATASETS
# ============================================================

# Check for overlapping training and test IDs
overlap = set(train_ids).intersection(set(test_ids))

if overlap:
    raise ValueError(
        f"Training and test IDs overlap: {list(overlap)[:5]}"
    )

# Training and test features must match
missing_test_columns = [
    col for col in X_train_df.columns
    if col not in X_test_df.columns
]

extra_test_columns = [
    col for col in X_test_df.columns
    if col not in X_train_df.columns
]

if missing_test_columns or extra_test_columns:
    raise ValueError(
        "Training and test feature columns do not match.\n"
        f"Missing test columns: {missing_test_columns}\n"
        f"Extra test columns: {extra_test_columns}"
    )

# Ensure identical feature ordering
X_test_df = X_test_df[X_train_df.columns]

X_train = X_train_df.to_numpy(dtype=float)
X_test = X_test_df.to_numpy(dtype=float)

if not np.isfinite(X_train).any():
    raise ValueError("No finite training feature values found.")

if len(np.unique(y_train)) != 2:
    raise ValueError("Training dataset must contain both classes.")

if len(np.unique(y_test)) != 2:
    raise ValueError("Test dataset must contain both classes.")

if min(np.bincount(y_train)) < N_SPLITS:
    raise ValueError("Insufficient training samples for 5-fold CV.")


print("=" * 80)
print("TRAINING CV + INDEPENDENT TEST EVALUATION")
print("=" * 80)

print("Training file:", TRAIN_FILE)
print("Training shape:", X_train.shape)

print("Test file:", TEST_FILE)
print("Test shape:", X_test.shape)

print("Training class counts:",
      dict(zip(*np.unique(y_train, return_counts=True))))

print("Test class counts:",
      dict(zip(*np.unique(y_test, return_counts=True))))

print("Training IDs unique:", len(set(train_ids)) == len(train_ids))
print("Test IDs unique:", len(set(test_ids)) == len(test_ids))

print("Overlapping IDs:", len(overlap))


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
# STRATIFIED BOOTSTRAP
# ============================================================

def bootstrap_standard_errors(
    y_true,
    y_pred,
    y_score,
    iterations=1000,
    random_state=42
):

    rng = np.random.default_rng(random_state)

    class0 = np.flatnonzero(y_true == 0)
    class1 = np.flatnonzero(y_true == 1)

    values = {
        metric: []
        for metric in METRIC_NAMES
    }

    for _ in range(iterations):

        idx0 = rng.choice(
            class0,
            size=len(class0),
            replace=True
        )

        idx1 = rng.choice(
            class1,
            size=len(class1),
            replace=True
        )

        indices = np.concatenate([idx0, idx1])

        rng.shuffle(indices)

        scores = (
            None
            if y_score is None
            else y_score[indices]
        )

        result = calculate_metrics(
            y_true[indices],
            y_pred[indices],
            scores
        )

        for metric in METRIC_NAMES:

            if np.isfinite(result[metric]):

                values[metric].append(result[metric])

    return {

        metric: (
            float(np.std(v, ddof=1))
            if len(v) > 1 else np.nan
        )

        for metric, v in values.items()
    }


def add_metric_summary_row(
    row,
    prefix,
    point_metrics,
    errors,
    error_label
):

    for metric in METRIC_NAMES:

        estimate = point_metrics[metric]
        error = errors[metric]

        row[f"{prefix}_{metric}"] = estimate

        row[f"{prefix}_{metric}_{error_label}"] = error

        row[f"{prefix}_{metric}_Formatted"] = (

            f"{estimate:.3f} ± {error:.3f}"

            if np.isfinite(estimate)
            and np.isfinite(error)

            else "NA"
        )


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

cv_dir = os.path.join(
    OUTPUT_DIR,
    "training_5fold_CV"
)

test_dir = os.path.join(
    OUTPUT_DIR,
    "independent_20_percent_test"
)

os.makedirs(cv_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)


cv_fold_rows = []
cv_summary_rows = []
cv_prediction_rows = []

test_summary_rows = []
test_prediction_rows = []
test_confusion_rows = []

parameter_dict = {}


# ============================================================
# STRATIFIED 5-FOLD CV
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

    # --------------------------------------------------------
    # B. FIT FINAL MODEL ON ALL 80% TRAINING DATA
    # --------------------------------------------------------

    final_model = clone(estimator)

    final_model.fit(
        X_train,
        y_train
    )

    test_pred = final_model.predict(
        X_test
    )

    test_score = get_positive_scores(
        final_model,
        X_test
    )

    test_metrics = calculate_metrics(
        y_test,
        test_pred,
        test_score
    )

    test_se = bootstrap_standard_errors(
        y_test,
        test_pred,
        test_score,
        iterations=BOOTSTRAP_ITERATIONS,
        random_state=RANDOM_STATE + model_number
    )

    test_row = {

        "Classifier": model_name,

        "N_train": len(y_train),

        "N_independent_test": len(y_test)
    }

    add_metric_summary_row(
        test_row,
        "Test",
        test_metrics,
        test_se,
        "SE"
    )

    for count in ["TN", "FP", "FN", "TP"]:

        test_row[count] = test_metrics[count]

    test_summary_rows.append(test_row)

    test_confusion_rows.append({

        "Classifier": model_name,

        "TN": test_metrics["TN"],
        "FP": test_metrics["FP"],
        "FN": test_metrics["FN"],
        "TP": test_metrics["TP"]
    })

    # Save independent test predictions with IDs
    for j in range(len(y_test)):

        test_prediction_rows.append({

            "Classifier": model_name,

            "Sample_ID": test_ids[j],

            "Actual_Label": int(y_test[j]),

            "Predicted_Label": int(test_pred[j]),

            "Positive_Class_Score": (
                float(test_score[j])
                if test_score is not None
                else np.nan
            )
        })

    parameter_dict[model_name] = {

        key: repr(value)

        for key, value in final_model.get_params(
            deep=True
        ).items()
    }

    print("CV Accuracy:",
          cv_row["Accuracy_Mean_SD"])

    print("CV MCC:",
          cv_row["MCC_Mean_SD"])

    print("CV ROC-AUC:",
          cv_row["ROC_AUC_Mean_SD"])

    print("Independent test Accuracy:",
          test_row["Test_Accuracy_Formatted"])

    print("Independent test MCC:",
          test_row["Test_MCC_Formatted"])


# ============================================================
# SAVE RESULTS
# ============================================================

cv_fold_df = pd.DataFrame(cv_fold_rows)

cv_summary_df = pd.DataFrame(cv_summary_rows)

cv_prediction_df = pd.DataFrame(cv_prediction_rows)

test_summary_df = pd.DataFrame(test_summary_rows)

test_prediction_df = pd.DataFrame(test_prediction_rows)

test_confusion_df = pd.DataFrame(test_confusion_rows)


# CV fold results
cv_fold_df.to_csv(
    os.path.join(cv_dir, "cv_fold_results.csv"),
    index=False,
    float_format="%.6f"
)


# CV summary
cv_summary_df.to_csv(
    os.path.join(cv_dir, "cv_summary_mean_SD.csv"),
    index=False,
    float_format="%.6f"
)


# IMPORTANT:
# This file contains all out-of-fold predictions.
# It retains Sample_ID for paired statistical testing.

cv_prediction_df.to_csv(
    os.path.join(
        cv_dir,
        "all_out_of_fold_predictions.csv"
    ),
    index=False,
    float_format="%.10f"
)

# Also save using the previous filename for convenience.
cv_prediction_df.to_csv(
    os.path.join(
        cv_dir,
        "cv_out_of_fold_predictions.csv"
    ),
    index=False,
    float_format="%.10f"
)


# Independent test summary
test_summary_df.to_csv(
    os.path.join(
        test_dir,
        "independent_test_summary_mean_SE.csv"
    ),
    index=False,
    float_format="%.6f"
)


# Independent test predictions
test_prediction_df.to_csv(
    os.path.join(
        test_dir,
        "independent_test_predictions.csv"
    ),
    index=False,
    float_format="%.10f"
)


# Confusion matrices
test_confusion_df.to_csv(
    os.path.join(
        test_dir,
        "independent_test_confusion_matrices.csv"
    ),
    index=False
)


# Model parameters
with open(
    os.path.join(OUTPUT_DIR, "model_parameters.json"),
    "w"
) as f:

    json.dump(
        parameter_dict,
        f,
        indent=4
    )


# Run information
with open(
    os.path.join(OUTPUT_DIR, "run_information.txt"),
    "w"
) as f:

    f.write(
        "80% training CV + independent 20% testing\n"
    )

    f.write(f"Training file: {TRAIN_FILE}\n")
    f.write(f"Test file: {TEST_FILE}\n")

    f.write(f"Training shape: {X_train.shape}\n")
    f.write(f"Test shape: {X_test.shape}\n")

    f.write(f"CV folds: {N_SPLITS}\n")
    f.write(f"Random state: {RANDOM_STATE}\n")

    f.write(
        f"Bootstrap iterations: {BOOTSTRAP_ITERATIONS}\n"
    )

    f.write(
        "Sample_ID excluded from all model features.\n"
    )

    f.write(
        "CV summary: mean and sample SD across folds.\n"
    )

    f.write(
        "Independent test: estimate and stratified bootstrap SE.\n"
    )

    f.write(
        "All preprocessing is fitted using training data only.\n"
    )

    f.write(f"Python: {sys.version}\n")
    f.write(f"NumPy: {np.__version__}\n")
    f.write(f"pandas: {pd.__version__}\n")
    f.write(f"scikit-learn: {sklearn.__version__}\n")

    if XGBOOST_AVAILABLE:
        f.write(f"XGBoost: {xgboost.__version__}\n")
    else:
        f.write("XGBoost: not installed\n")


# ============================================================
# FINAL DISPLAY
# ============================================================

print("\n" + "=" * 100)
print("A. 5-FOLD CV RESULTS: MEAN ± SD")
print("=" * 100)

cv_display = (
    ["Classifier"] +
    [f"{m}_Mean_SD" for m in METRIC_NAMES]
)

print(
    cv_summary_df[cv_display].to_string(index=False)
)


print("\n" + "=" * 100)
print("B. INDEPENDENT 20% TEST RESULTS: ESTIMATE ± SE")
print("=" * 100)

test_display = (
    ["Classifier"] +
    [f"Test_{m}_Formatted" for m in METRIC_NAMES] +
    ["TN", "FP", "FN", "TP"]
)

print(
    test_summary_df[test_display].to_string(index=False)
)


print("\n" + "=" * 100)

print("SUCCESS: ALL RESULTS SAVED")

print("Output directory:", os.path.abspath(OUTPUT_DIR))

print("CV predictions:",
      os.path.abspath(
          os.path.join(
              cv_dir,
              "all_out_of_fold_predictions.csv"
          )
      ))

print("Independent test predictions:",
      os.path.abspath(
          os.path.join(
              test_dir,
              "independent_test_predictions.csv"
          )
      ))
