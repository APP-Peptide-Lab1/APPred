import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import binomtest

from sklearn.metrics import (
    accuracy_score,
    matthews_corrcoef,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)


# ==========================================================
# 1. SETTINGS
# ==========================================================
REPO_DIR = Path(__file__).resolve().parents[1]

FEATURE_DIRS = [
    "AAC",
    "DPC",
    "split2",
    "split4",
    "PCP",
    "PAAC",
    "dpcsp2",
    "dpcsp4",
    "dpcpaac"
]

EXPECTED_PREDICTIONS = 756
EXPECTED_CLASSIFIERS = 9
SIGNIFICANCE_LEVEL = 0.05

REPO_DIR = Path(__file__).resolve().parents[1]

OUTPUT_DIR = (
    REPO_DIR
    / "Model_Evaluation"
    / "McNemar_Test"
    / "Results"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REQUIRED_COLUMNS = [
    "Classifier",
    "Sample_ID",
    "Fold",
    "Actual_Label",
    "Predicted_Label"
]


# ==========================================================
# 2. HOLM-BONFERRONI CORRECTION
# ==========================================================

def holm_correction(p_values):

    p_values = np.asarray(p_values, dtype=float)

    n = len(p_values)

    order = np.argsort(p_values)

    adjusted = np.empty(n)

    running_max = 0.0

    for rank, idx in enumerate(order):

        value = (n - rank) * p_values[idx]

        running_max = max(running_max, value)

        adjusted[idx] = min(running_max, 1.0)

    return adjusted


# ==========================================================
# 3. LOAD OOF PREDICTIONS FROM ALL FEATURE SETS
# ==========================================================

print("\nLOADING OOF PREDICTIONS")
print("=" * 65)

all_predictions = []

for feature_dir in FEATURE_DIRS:

    folder = Path(feature_dir)

    oof_file = (
        REPO_DIR
    / "Model_Evaluation"
    / "cross-validation_results"
    / feature_dir
    / "all_out_of_fold_predictions.csv"
)

    if not oof_file.exists():

        raise FileNotFoundError(
            f"OOF prediction file not found: {oof_file}"
        )

    df = pd.read_csv(oof_file)

    # Check required columns
    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{oof_file} is missing columns: {missing}"
        )

    # Check missing values
    if df[
        ["Sample_ID", "Actual_Label",
         "Predicted_Label", "Fold"]
    ].isna().any().any():

        raise ValueError(
            f"Missing IDs, labels, predictions or folds in {oof_file}"
        )

    # Check duplicate IDs within each classifier
    duplicate_mask = df.duplicated(
        subset=["Classifier", "Sample_ID"],
        keep=False
    )

    if duplicate_mask.any():

        raise ValueError(
            f"Duplicate Classifier-Sample_ID combinations in {oof_file}"
        )

    # Check classifier count
    classifiers = df["Classifier"].unique()

    if len(classifiers) != EXPECTED_CLASSIFIERS:

        raise ValueError(
            f"{feature_dir}: Expected 9 classifiers, "
            f"but found {len(classifiers)}"
        )

    # Check predictions per classifier
    for classifier, group in df.groupby("Classifier"):

        if (
            len(group) != EXPECTED_PREDICTIONS
            or group["Sample_ID"].nunique() != EXPECTED_PREDICTIONS
        ):

            raise ValueError(
                f"Incorrect prediction count for {classifier} "
                f"in {oof_file}"
            )

    # Convert columns to numeric
    df["Actual_Label"] = pd.to_numeric(
        df["Actual_Label"], errors="raise"
    )

    df["Predicted_Label"] = pd.to_numeric(
        df["Predicted_Label"], errors="raise"
    )

    df["Fold"] = pd.to_numeric(
        df["Fold"], errors="raise"
    )

    # Standardize labels to -1 and +1
    actual_values = set(df["Actual_Label"].unique())
    predicted_values = set(df["Predicted_Label"].unique())

    if actual_values == {0, 1}:

        if not predicted_values.issubset({0, 1}):
            raise ValueError(
                f"Incompatible predicted labels in {oof_file}"
            )

        df["Actual_Label"] = df["Actual_Label"].replace({0: -1})
        df["Predicted_Label"] = df["Predicted_Label"].replace({0: -1})

    elif actual_values == {-1, 1}:

        if not predicted_values.issubset({-1, 1}):
            raise ValueError(
                f"Incompatible predicted labels in {oof_file}"
            )

    else:

        raise ValueError(
            f"Unexpected actual labels in {oof_file}: {actual_values}"
        )

    # Add feature-set and model identifiers
    df["Feature_Set"] = feature_dir

    df["Model"] = (
        feature_dir + "__" + df["Classifier"].astype(str)
    )

    # Append this feature set
    all_predictions.append(df)

    print(
        f"Loaded {feature_dir}: "
        f"{len(df)} rows, "
        f"{df['Sample_ID'].nunique()} unique IDs, "
        f"{len(classifiers)} classifiers"
    )


# Combine all nine feature sets
predictions = pd.concat(
    all_predictions,
    ignore_index=True
)

print("\nTOTAL OOF PREDICTIONS:", len(predictions))
print("TOTAL FEATURE SETS:", predictions["Feature_Set"].nunique())
print("TOTAL MODELS:", predictions["Model"].nunique())
# ==========================================================
# 4. VALIDATE ALL 81 MODELS
# ==========================================================

print("\nVALIDATING MODEL PREDICTIONS")
print("=" * 65)

models = sorted(predictions["Model"].unique())

if len(models) != 81:

    raise ValueError(
        f"Expected 81 models, but found {len(models)}."
    )

reference = None

for model in models:

    current = (
        predictions[
            predictions["Model"] == model
        ]
        .set_index("Sample_ID")
        .sort_index()
    )

    # Check prediction count
    if len(current) != EXPECTED_PREDICTIONS:

        raise ValueError(
            f"Incorrect prediction count for {model}"
        )

    # Check unique IDs
    if not current.index.is_unique:

        raise ValueError(
            f"Duplicate IDs found in {model}"
        )

    # Establish reference IDs, labels and folds
    if reference is None:

        reference = current[
            ["Actual_Label", "Fold"]
        ].copy()

    else:

        if not current.index.equals(reference.index):

            raise ValueError(
                f"Sample_ID mismatch detected in {model}"
            )

        if not np.array_equal(
            current["Actual_Label"].values,
            reference["Actual_Label"].values
        ):

            raise ValueError(
                f"Actual labels differ in {model}"
            )

        if not np.array_equal(
            current["Fold"].values,
            reference["Fold"].values
        ):

            raise ValueError(
                f"Fold assignments differ in {model}"
            )


print("VALIDATION PASSED")
print("Total models:", len(models))
print("Predictions per model:", EXPECTED_PREDICTIONS)
print("Unique peptide IDs:", reference.shape[0])
print("All models have matching IDs, labels and folds.")


# ==========================================================
# 5. CALCULATE POOLED OOF PERFORMANCE
# ==========================================================

print("\nCALCULATING MODEL PERFORMANCE")
print("=" * 65)

performance = []

for model in models:

    df = predictions[
        predictions["Model"] == model
    ]

    y_true = df["Actual_Label"].values

    y_pred = df["Predicted_Label"].values

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[-1, 1]
    ).ravel()

    sensitivity = (
        tp / (tp + fn)
        if (tp + fn) > 0 else 0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0 else 0
    )

    performance.append({

        "Model": model,

        "Feature_Set": df["Feature_Set"].iloc[0],

        "Classifier": df["Classifier"].iloc[0],

        "Accuracy": accuracy_score(
            y_true, y_pred
        ),

        "Sensitivity": sensitivity,

        "Specificity": specificity,

        "Precision": precision_score(
            y_true,
            y_pred,
            pos_label=1,
            zero_division=0
        ),

        "F1_score": f1_score(
            y_true,
            y_pred,
            pos_label=1,
            zero_division=0
        ),

        "MCC": matthews_corrcoef(
            y_true, y_pred
        ),

        "TN": tn,

        "FP": fp,

        "FN": fn,

        "TP": tp

    })


performance_df = pd.DataFrame(performance)


# ==========================================================
# 6. PAIRWISE EXACT MCNEMAR TEST
# ==========================================================

print("\nPERFORMING PAIRWISE MCNEMAR TEST")
print("=" * 65)

comparison_results = []

# Prepare predictions for faster access
model_data = {}

for model in models:

    df = (
        predictions[
            predictions["Model"] == model
        ]
        .set_index("Sample_ID")
        .sort_index()
    )

    actual = df["Actual_Label"].values

    predicted = df["Predicted_Label"].values

    model_data[model] = {

        "actual": actual,

        "predicted": predicted,

        "correct": actual == predicted

    }


for model_a, model_b in itertools.combinations(models, 2):

    a = model_data[model_a]

    b = model_data[model_b]

    correct_a = a["correct"]

    correct_b = b["correct"]

    # Model A correct, Model B wrong
    b_count = int(
        np.sum(correct_a & ~correct_b)
    )

    # Model A wrong, Model B correct
    c_count = int(
        np.sum(~correct_a & correct_b)
    )

    discordant = b_count + c_count

    if discordant == 0:

        p_value = 1.0

    else:

        p_value = binomtest(
            k=min(b_count, c_count),
            n=discordant,
            p=0.5,
            alternative="two-sided"
        ).pvalue

    accuracy_a = np.mean(correct_a)

    accuracy_b = np.mean(correct_b)

    comparison_results.append({

        "Model_A": model_a,

        "Model_B": model_b,

        "A_correct_B_wrong": b_count,

        "A_wrong_B_correct": c_count,

        "Discordant_pairs": discordant,

        "Accuracy_A": accuracy_a,

        "Accuracy_B": accuracy_b,

        "Accuracy_difference_A_minus_B": (
            accuracy_a - accuracy_b
        ),

        "P_value": p_value

    })


comparisons = pd.DataFrame(
    comparison_results
)


# ==========================================================
# 7. HOLM MULTIPLE-TEST CORRECTION
# ==========================================================

print("\nAPPLYING HOLM CORRECTION")
print("=" * 65)

comparisons["Holm_adjusted_p"] = holm_correction(
    comparisons["P_value"].values
)

comparisons["Significant"] = (
    comparisons["Holm_adjusted_p"]
    < SIGNIFICANCE_LEVEL
)


# ==========================================================
# 8. COUNT SIGNIFICANT WINS AND LOSSES
# ==========================================================

wins = {
    model: 0 for model in models
}

losses = {
    model: 0 for model in models
}

for _, row in comparisons.iterrows():

    if not row["Significant"]:

        continue

    if (
        row["A_correct_B_wrong"]
        > row["A_wrong_B_correct"]
    ):

        wins[row["Model_A"]] += 1

        losses[row["Model_B"]] += 1

    elif (
        row["A_correct_B_wrong"]
        < row["A_wrong_B_correct"]
    ):

        wins[row["Model_B"]] += 1

        losses[row["Model_A"]] += 1


performance_df["Significant_Wins"] = (
    performance_df["Model"].map(wins)
)

performance_df["Significant_Losses"] = (
    performance_df["Model"].map(losses)
)

performance_df["Net_Significant_Wins"] = (
    performance_df["Significant_Wins"]
    - performance_df["Significant_Losses"]
)


# ==========================================================
# 9. RANK MODELS
# ==========================================================

performance_df = performance_df.sort_values(

    by=[
        "Net_Significant_Wins",
        "Accuracy",
        "MCC"
    ],

    ascending=[
        False,
        False,
        False
    ]

).reset_index(drop=True)


performance_df.insert(
    0,
    "Rank",
    range(1, len(performance_df) + 1)
)


# ==========================================================
# 10. SAVE RESULTS
# ==========================================================

performance_df.to_csv(

    OUTPUT_DIR / "model_performance_ranking.csv",

    index=False

)

comparisons.to_csv(

    OUTPUT_DIR / "mcnemar_all_comparisons.csv",

    index=False

)

comparisons[
    comparisons["Significant"]
].to_csv(

    OUTPUT_DIR / "mcnemar_significant_comparisons.csv",

    index=False

)

predictions.to_csv(

    OUTPUT_DIR / "combined_OOF_predictions.csv",

    index=False

)


# ==========================================================
# 11. DISPLAY TOP 15 MODELS
# ==========================================================

print("\nTOP 15 MODELS")
print("=" * 100)

print(

    performance_df[

        [
            "Rank",

            "Model",

            "Accuracy",

            "Sensitivity",

            "Specificity",

            "MCC",

            "Significant_Wins",

            "Significant_Losses",

            "Net_Significant_Wins"

        ]

    ].head(15).to_string(index=False)

)


# ==========================================================
# 12. FINAL SUMMARY
# ==========================================================

print("\n" + "=" * 65)

print("MCNEMAR ANALYSIS COMPLETED")

print("=" * 65)

print(
    "Total models:",
    len(models)
)

print(
    "Total pairwise comparisons:",
    len(comparisons)
)

print(
    "Significant comparisons after Holm correction:",
    int(comparisons["Significant"].sum())
)

print(
    "Top-ranked model:",
    performance_df.iloc[0]["Model"]
)

print(
    "Top model accuracy:",
    round(performance_df.iloc[0]["Accuracy"], 4)
)

print(
    "Top model MCC:",
    round(performance_df.iloc[0]["MCC"], 4)
)

print(
    "Top model significant wins:",
    int(performance_df.iloc[0]["Significant_Wins"])
)

print(
    "Top model significant losses:",
    int(performance_df.iloc[0]["Significant_Losses"])
)

print(
    "\nResults directory:",
    OUTPUT_DIR.resolve()
)

print("\nAll analyses finished successfully.")
