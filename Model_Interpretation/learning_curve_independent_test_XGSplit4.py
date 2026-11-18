import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from xgboost import XGBClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score
)

# =====================================================
# CONFIGURATION
# =====================================================
from pathlib import Path

# Repository directory
REPO_DIR = Path(__file__).resolve().parents[1]

# Input datasets
TRAIN_FILE = REPO_DIR / "processed_datasets" / "split4" / "train_80_with_ID.csv"
TEST_FILE = REPO_DIR / "processed_datasets" / "split4" / "test_20_with_ID.csv"

# Output directory
OUTPUT_DIR = REPO_DIR / "Model_Interpretation" / "Results" / "Split4_XGBoost_Independent_Test_Learning_Curve"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_REPEATS = 20

TRAIN_SIZES = np.linspace(0.1, 1.0, 10)

# =====================================================
# LOAD DATA
# =====================================================

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

print("Training dataset:", train_df.shape)
print("Independent test dataset:", test_df.shape)

# =====================================================
# IDENTIFY LABEL AND FEATURES
# =====================================================

LABEL_COLUMN = "Label"

DROP_COLUMNS = [
    "ID",
    "Sample_ID",
    "Sequence",
    "Peptide",
    "Peptide_ID"
]

X_train = train_df.drop(
    columns=[LABEL_COLUMN] +
    [c for c in DROP_COLUMNS if c in train_df.columns]
)

X_test = test_df.drop(
    columns=[LABEL_COLUMN] +
    [c for c in DROP_COLUMNS if c in test_df.columns]
)

y_train = train_df[LABEL_COLUMN].copy()
y_test = test_df[LABEL_COLUMN].copy()

# Convert labels -1/+1 into 0/1
y_train = y_train.replace({-1: 0, 1: 1}).astype(int)
y_test = y_test.replace({-1: 0, 1: 1}).astype(int)

# Match feature columns
X_test = X_test.reindex(columns=X_train.columns)

# Convert features to numeric
X_train = X_train.apply(pd.to_numeric, errors="coerce")
X_test = X_test.apply(pd.to_numeric, errors="coerce")

# Remove features entirely missing in training data
valid_features = X_train.columns[
    X_train.notna().any(axis=0)
]

X_train = X_train[valid_features]
X_test = X_test[valid_features]

print("Final training features:", X_train.shape)
print("Final testing features:", X_test.shape)

# =====================================================
# METRIC FUNCTION
# =====================================================

def calculate_metrics(model, X, y):

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)[:, 1]

    return {
        "Accuracy": accuracy_score(y, predictions),

        "Sensitivity": recall_score(
            y, predictions, zero_division=0
        ),

        "Specificity": recall_score(
            y, predictions, pos_label=0,
            zero_division=0
        ),

        "Precision": precision_score(
            y, predictions, zero_division=0
        ),

        "F1_score": f1_score(
            y, predictions, zero_division=0
        ),

        "MCC": matthews_corrcoef(y, predictions),

        "ROC_AUC": roc_auc_score(y, probabilities)
    }


# =====================================================
# LEARNING CURVE
# =====================================================

results = []

total_samples = len(X_train)

sample_sizes = np.unique(
    np.round(TRAIN_SIZES * total_samples).astype(int)
)

print("\nTraining sample sizes:", sample_sizes)

for n_samples in sample_sizes:

    print(f"\nProcessing {n_samples} training peptides")

    for repetition in range(N_REPEATS):

        # Stratified sampling
        if n_samples == total_samples:

            indices = np.arange(total_samples)

        else:

            indices, _ = train_test_split(
                np.arange(total_samples),
                train_size=n_samples,
                stratify=y_train,
                random_state=RANDOM_STATE + repetition
            )

        X_subset = X_train.iloc[indices]
        y_subset = y_train.iloc[indices]

        # Median imputation
        imputer = SimpleImputer(
            strategy="median",
            keep_empty_features=True
        )

        X_subset_imp = imputer.fit_transform(X_subset)

        X_test_imp = imputer.transform(X_test)

        # =================================================
        # SPLIT4 + XGBOOST CLASSIFIER
        # =================================================

        model = XGBClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1,
            eval_metric="logloss"
        )

        model.fit(X_subset_imp, y_subset)

        # Training performance
        train_metrics = calculate_metrics(
            model,
            X_subset_imp,
            y_subset
        )

        # Independent test performance
        test_metrics = calculate_metrics(
            model,
            X_test_imp,
            y_test
        )

        row = {
            "Training_samples": n_samples,
            "Repetition": repetition + 1
        }

        for metric, value in train_metrics.items():
            row["Train_" + metric] = value

        for metric, value in test_metrics.items():
            row["Test_" + metric] = value

        results.append(row)


# =====================================================
# SAVE RAW RESULTS
# =====================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "learning_curve_raw_results.csv"
    ),
    index=False
)


# =====================================================
# SUMMARY: MEAN AND STANDARD DEVIATION
# =====================================================

metrics = [
    "Accuracy",
    "Sensitivity",
    "Specificity",
    "Precision",
    "F1_score",
    "MCC",
    "ROC_AUC"
]

summary = []

for size in sample_sizes:

    subset = results_df[
        results_df["Training_samples"] == size
    ]

    row = {
        "Training_samples": size
    }

    for metric in metrics:

        for dataset in ["Train", "Test"]:

            column = dataset + "_" + metric

            row[dataset + "_" + metric + "_Mean"] = (
                subset[column].mean()
            )

            row[dataset + "_" + metric + "_SD"] = (
                subset[column].std()
            )

    summary.append(row)

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "learning_curve_summary.csv"
    ),
    index=False
)


# =====================================================
# PLOT LEARNING CURVES
# =====================================================

for metric in metrics:

    plt.figure(figsize=(8, 6))

    for dataset in ["Train", "Test"]:

        mean = summary_df[
            dataset + "_" + metric + "_Mean"
        ]

        sd = summary_df[
            dataset + "_" + metric + "_SD"
        ]

        plt.plot(
            sample_sizes,
            mean,
            marker="o",
            label=dataset
        )

        plt.fill_between(
            sample_sizes,
            mean - sd,
            mean + sd,
            alpha=0.15
        )

    plt.xlabel("Number of Training Peptides")
    plt.ylabel(metric)

    plt.title(
        f"Split4-XGBoost Independent Test Learning Curve - {metric}"
    )

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"Learning_Curve_{metric}.png"
        ),
        dpi=300
    )

    plt.close()


# =====================================================
# COMPLETION
# =====================================================

print("\n======================================")
print("SPLIT4-XGBOOST LEARNING CURVE COMPLETED")
print("======================================")

print("Output directory:", OUTPUT_DIR)

print("\nSummary:")
print(summary_df.to_string(index=False))
