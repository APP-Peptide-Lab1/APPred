#!/usr/bin/env python3

import os
import json
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier

from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# ==========================================================
# 1. SETTINGS
# ==========================================================

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "processed_datasets" / "split4"

TRAIN_FILE = DATA_DIR / "train_80_with_ID.csv"
TEST_FILE = DATA_DIR / "test_20_with_ID.csv"

OUTPUT_DIR = (
    Path(__file__).resolve().parent
    / "SHAP_Split4_bold_RandomForest"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
BACKGROUND_SIZE = 100

LABEL_CANDIDATES = [
    "Label", "label", "class",
    "Class", "target", "Target"
]

ID_CANDIDATES = {
    "id", "sample_id", "sequence_id",
    "peptide_id", "peptide",
    "sequence", "seq", "fasta_id"
}


# ==========================================================
# 2. LOAD DATA
# ==========================================================

print("\n" + "=" * 70)
print("LOADING DATA")
print("=" * 70)

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

print("Training shape:", train_df.shape)
print("Test shape:", test_df.shape)


# ==========================================================
# 3. IDENTIFY LABEL AND ID COLUMNS
# ==========================================================

def find_label_column(df):

    label_col = next(
        (col for col in LABEL_CANDIDATES if col in df.columns),
        None
    )

    if label_col is None:
        raise ValueError("Label column not found.")

    return label_col


def convert_labels(series):

    values = pd.to_numeric(series, errors="raise")

    unique_values = set(values.dropna().unique())

    if unique_values.issubset({-1, 1}):
        return values.map({-1: 0, 1: 1}).astype(int)

    if unique_values.issubset({0, 1}):
        return values.astype(int)

    raise ValueError(f"Unexpected labels: {unique_values}")


train_label_col = find_label_column(train_df)
test_label_col = find_label_column(test_df)

y_train = convert_labels(train_df[train_label_col])
y_test = convert_labels(test_df[test_label_col])

train_id_columns = ["Sample_ID"]
test_id_columns = ["Sample_ID"]

for required_id_col, df_name, df in [
    ("Sample_ID", "training", train_df),
    ("Sample_ID", "test", test_df),
]:

    if required_id_col not in df.columns:

        raise ValueError(
            f"{required_id_col} column is missing from the {df_name} CSV."
        )

print("\nIDENTIFIER COLUMN CHECK")

print("Detected ID columns:", train_id_columns)

print("Number of detected ID columns:",
      len(train_id_columns))

print("\nColumns excluded from training:")

excluded = [
    col for col in train_df.columns
    if col in train_id_columns or col == train_label_col
]

print(excluded)

print("\nExpected Split4 features:", 80)

print("Actual features:",
      len(train_df.columns) - len(excluded))


# ==========================================================
# 4. EXTRACT FEATURES
# ==========================================================

X_train_df = train_df.drop(
    columns=[train_label_col] + train_id_columns,
    errors="ignore"
)

X_test_df = test_df.drop(
    columns=[test_label_col] + test_id_columns,
    errors="ignore"
)

X_train_df = X_train_df.apply(
    pd.to_numeric, errors="coerce"
)

X_test_df = X_test_df.apply(
    pd.to_numeric, errors="coerce"
)

print("\nFEATURE CHECKING")

print("Original training features:", X_train_df.shape[1])
print("Original test features:", X_test_df.shape[1])

# Split4 should contain 80 features
# (4 partitions x 20 amino acids).

if X_train_df.shape[1] != 80:

    raise ValueError(
        f"Expected 80 Split4 features, found {X_train_df.shape[1]}. "
        "Check that the input files contain Split4 features only."
    )

if X_test_df.shape[1] != 80:

    raise ValueError(
        f"Expected 80 Split4 test features, found {X_test_df.shape[1]}."
    )

print("NA feature present:", "NA" in X_train_df.columns)

if X_train_df.columns.duplicated().any():

    raise ValueError("Duplicate feature names detected.")


# ==========================================================
# 5. IDENTIFY ALL-NaN FEATURES
# ==========================================================

print("\nCHECKING FEATURES WITH MISSING VALUES")

all_nan_features = X_train_df.columns[
    X_train_df.isna().all()
].tolist()

print("Features containing only NaN:", all_nan_features)

print("Number of all-NaN features:", len(all_nan_features))

for col in all_nan_features:

    print("\nFeature:", col)

    print(
        "Training non-missing:",
        X_train_df[col].notna().sum()
    )

    print(
        "Test non-missing:",
        X_test_df[col].notna().sum()
    )


# Save missing feature information

pd.DataFrame({

    "Feature": all_nan_features

}).to_csv(

    os.path.join(OUTPUT_DIR, "all_nan_features.csv"),
    index=False

)


# ==========================================================
# 6. REMOVE ALL-NaN FEATURES
# ==========================================================

# A feature with no observations in training
# cannot have its median estimated from training data.

X_train_df = X_train_df.dropna(
    axis=1,
    how="all"
)

feature_cols = X_train_df.columns.tolist()

# Match independent test columns to training columns

X_test_df = X_test_df.reindex(
    columns=feature_cols
)

print("\nFINAL FEATURE DIMENSIONS")

print("Original features:", len(train_df.columns) -
      len(train_id_columns) - 1)

print("Features removed:", len(all_nan_features))

print("Final model features:", len(feature_cols))

print("Training feature matrix:", X_train_df.shape)

print("Test feature matrix:", X_test_df.shape)

if X_train_df.shape[1] != X_test_df.shape[1]:

    raise ValueError("Training and test feature mismatch.")

if len(feature_cols) != X_train_df.shape[1]:

    raise ValueError("Feature-name alignment error.")

if "NA" in feature_cols:

    print("Valid dipeptide feature NA retained.")


# ==========================================================
# 7. CONVERT TO NUMPY
# ==========================================================

X_train = X_train_df.to_numpy(dtype=float)

X_test = X_test_df.to_numpy(dtype=float)

print("\nTraining peptides:", len(y_train))

print("Independent test peptides:", len(y_test))

print("\nTraining class counts:")

print(y_train.value_counts())

print("\nTest class counts:")

print(y_test.value_counts())


# ==========================================================
# 8. FIT MEDIAN IMPUTER
# ==========================================================

print("\nFITTING MEDIAN IMPUTER")

imputer = SimpleImputer(strategy="median")

X_train_imp = imputer.fit_transform(X_train)

X_test_imp = imputer.transform(X_test)

if X_train_imp.shape[1] != len(feature_cols):

    raise ValueError(
        "Imputer changed feature count unexpectedly."
    )

# Restore DataFrame feature names

X_train_imp = pd.DataFrame(
    X_train_imp,
    columns=feature_cols
)

X_test_imp = pd.DataFrame(
    X_test_imp,
    columns=feature_cols
)


# ==========================================================
# 9. TRAIN FINAL RANDOM FOREST CLASSIFIER
# ==========================================================

print("\nTRAINING FINAL RANDOM FOREST CLASSIFIER")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

model.fit(
    X_train_imp,
    y_train
)

print("Training completed.")

print("\nModel parameters:")
print(model.get_params())

joblib.dump(
    model,
    os.path.join(OUTPUT_DIR, "final_random_forest_model.pkl")
)

joblib.dump(
    imputer,
    os.path.join(OUTPUT_DIR, "median_imputer.pkl")
)

with open(
    os.path.join(OUTPUT_DIR, "feature_columns.json"),
    "w"
) as f:
    json.dump(feature_cols, f, indent=4)


# ==========================================================
# 10. INDEPENDENT TEST EVALUATION
# ==========================================================

print("\nINDEPENDENT TEST EVALUATION")

y_pred = model.predict(X_test_imp)

y_prob = model.predict_proba(X_test_imp)[:, 1]

tn, fp, fn, tp = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
).ravel()

metrics = {

    "Accuracy": accuracy_score(y_test, y_pred),

    "Sensitivity": recall_score(
        y_test, y_pred
    ),

    "Specificity": (
        tn / (tn + fp)
        if (tn + fp) else 0
    ),

    "Precision": precision_score(
        y_test, y_pred, zero_division=0
    ),

    "F1_score": f1_score(
        y_test, y_pred, zero_division=0
    ),

    "MCC": matthews_corrcoef(
        y_test, y_pred
    ),

    "ROC_AUC": roc_auc_score(
        y_test, y_prob
    ),

    "TN": int(tn),
    "FP": int(fp),
    "FN": int(fn),
    "TP": int(tp)

}

pd.DataFrame([metrics]).to_csv(
    os.path.join(
        OUTPUT_DIR,
        "independent_test_metrics.csv"
    ),
    index=False
)

print(pd.Series(metrics))


# ==========================================================
# 11. SHAP EXPLAINER
# ==========================================================

print("\nINITIALIZING SHAP")

background = X_train_imp.sample(
    n=min(BACKGROUND_SIZE, len(X_train_imp)),
    random_state=RANDOM_STATE
)

explainer = shap.TreeExplainer(

    model,

    data=background,

    feature_perturbation="interventional",

    model_output="probability"

)

print("\nCALCULATING SHAP VALUES")

# Explain independent test peptides

explanation = explainer(X_test_imp)

shap_values = explanation.values

positive_index = list(model.classes_).index(1)

if isinstance(shap_values, list):

    shap_values = shap_values[positive_index]

elif shap_values.ndim == 3:

    shap_values = shap_values[:, :, positive_index]

print("SHAP shape:", shap_values.shape)

if shap_values.shape[1] != len(feature_cols):

    raise ValueError(
        f"SHAP feature mismatch: "
        f"{shap_values.shape[1]} SHAP values vs "
        f"{len(feature_cols)} feature names."
    )


# ==========================================================
# 12. GLOBAL FEATURE IMPORTANCE
# ==========================================================

print("\nCALCULATING FEATURE IMPORTANCE")

importance = pd.DataFrame({

    "Feature": feature_cols,

    "Mean_Absolute_SHAP": np.mean(
        np.abs(shap_values),
        axis=0
    ),

    "Mean_SHAP": np.mean(
        shap_values,
        axis=0
    )

})

importance = importance.sort_values(
    "Mean_Absolute_SHAP",
    ascending=False
)

importance.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "SHAP_feature_importance.csv"
    ),
    index=False
)

print("\nTotal SHAP features:", len(importance))

print("\nTOP 20 FEATURES")

print(
    importance.head(20).to_string(index=False)
)


# ==========================================================
# 13. SHAP BEESWARM PLOT
# ==========================================================

print("\nGENERATING BEESWARM PLOT")

shap.summary_plot(

    shap_values,

    X_test_imp,

    max_display=20,

    show=False

)
ax = plt.gca()

# Make all axis labels bold
ax.set_xlabel(ax.get_xlabel(), fontweight='bold', fontsize=12)
ax.set_ylabel(ax.get_ylabel(), fontweight='bold', fontsize=12)

# Make all feature names bold
for label in ax.get_yticklabels():
    label.set_fontweight('bold')
    label.set_fontsize(11)

# Make x-axis tick labels bold
for label in ax.get_xticklabels():
    label.set_fontweight('bold')

# Make colorbar labels and ticks bold
fig = plt.gcf()

for axis in fig.axes:
    axis.tick_params(labelsize=10)
    for label in axis.get_yticklabels() + axis.get_xticklabels():
        label.set_fontweight('bold')

    if axis.get_ylabel():
        axis.set_ylabel(axis.get_ylabel(), fontweight='bold')
plt.tight_layout()

plt.savefig(

    os.path.join(
        OUTPUT_DIR,
        "SHAP_beeswarm.png"
    ),

    dpi=300,

    bbox_inches="tight"

)

plt.close()


# ==========================================================
# 14. SHAP GLOBAL IMPORTANCE BAR PLOT
# ==========================================================

print("GENERATING GLOBAL IMPORTANCE PLOT")

shap.summary_plot(

    shap_values,

    X_test_imp,

    plot_type="bar",

    max_display=20,

    show=False

)

plt.tight_layout()

plt.savefig(

    os.path.join(
        OUTPUT_DIR,
        "SHAP_global_importance.png"
    ),

    dpi=300,

    bbox_inches="tight"

)

plt.close()


# ==========================================================
# 15. DEPENDENCE PLOTS
# ==========================================================

print("GENERATING DEPENDENCE PLOTS")

top_features = importance.head(5)["Feature"].tolist()

for feature in top_features:

    shap.dependence_plot(

        feature,

        shap_values,

        X_test_imp,

        interaction_index=None,

        show=False

    )

    plt.tight_layout()

    plt.savefig(

        os.path.join(
            OUTPUT_DIR,
            f"SHAP_dependence_{feature}.png"
        ),

        dpi=300,

        bbox_inches="tight"

    )

    plt.close()


# ==========================================================
# 16. SAVE INDIVIDUAL SHAP VALUES
# ==========================================================

print("\nSAVING INDIVIDUAL SHAP VALUES")

shap_df = pd.DataFrame(

    shap_values,

    columns=feature_cols

)

shap_df.insert(

    0,

    "Sample_ID",

    test_df["Sample_ID"].astype(str).to_numpy()

)

shap_df.insert(

    1,

    "Actual_Label",

    y_test.to_numpy()

)

shap_df.insert(

    2,

    "Predicted_Label",

    y_pred

)

shap_df.insert(

    3,

    "Positive_Class_Probability",

    y_prob

)

shap_df.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "individual_SHAP_values.csv"
    ),

    index=False

)


# ==========================================================
# 17. SAVE FEATURE SUMMARY
# ==========================================================

summary = {

    "Original_features": int(

        train_df.shape[1] -
        len(train_id_columns) - 1

    ),

    "Removed_all_NaN_features": all_nan_features,

    "Final_model_features": len(feature_cols),

    "Training_samples": len(y_train),

    "Independent_test_samples": len(y_test),

    "SHAP_explained_samples": shap_values.shape[0],

    "SHAP_features": shap_values.shape[1]

}

with open(

    os.path.join(OUTPUT_DIR, "SHAP_summary.json"),

    "w"

) as f:

    json.dump(summary, f, indent=4)


# ==========================================================
# 18. FINISH
# ==========================================================

print("\n" + "=" * 70)

print("SPLIT4-RF SHAP ANALYSIS COMPLETED")

print("=" * 70)

print("Original features:", summary["Original_features"])

print("Removed features:", all_nan_features)

print("Final model features:", summary["Final_model_features"])

print("SHAP features:", summary["SHAP_features"])

print("\nOutput directory:", OUTPUT_DIR)

print("\nGenerated files:")

for filename in sorted(os.listdir(OUTPUT_DIR)):

    print(filename)
