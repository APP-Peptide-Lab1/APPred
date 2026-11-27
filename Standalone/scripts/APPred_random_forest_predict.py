#!/usr/bin/env python3

import argparse
import csv
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ==========================================================
# CONFIGURATION
# ==========================================================

APP_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = (
    APP_DIR / "Split4_Random_Forest_Independent_Test"
)

MODEL_FILE = (
    MODEL_DIR / "Split4_Random_Forest_trained_model.joblib"
)

THRESHOLD = 0.50

EXPECTED_FEATURE_COUNT = 80

POSITIVE_CLASS = 1


# ==========================================================
# READ S-FASTA FILE
# ==========================================================

def read_sfasta(filename):

    peptides = []

    with open(filename, "r") as handle:

        for line_number, line in enumerate(handle, 1):

            line = line.strip()

            if not line:
                continue

            if not line.startswith(">"):
                raise ValueError(
                    f"Unexpected sequence line at line {line_number}: "
                    f"{line}"
                )

            header = line[1:]

            if "##" not in header:
                raise ValueError(
                    f"Invalid S-FASTA header at line {line_number}: "
                    f"{header}"
                )

            peptide_id, sequence = header.split("##", 1)

            peptide_id = peptide_id.strip()
            sequence = sequence.strip().upper()

            if not peptide_id or not sequence:
                raise ValueError(
                    f"Missing peptide ID or sequence at line {line_number}"
                )

            peptides.append({
                "PeptideID": peptide_id,
                "Sequence": sequence
            })

    if not peptides:
        raise ValueError("No peptide sequences found.")

    return peptides


# ==========================================================
# READ FEATURE FILE
# ==========================================================

def read_features(filename):

    feature_rows = []

    with open(filename, "r") as handle:

        for line_number, line in enumerate(handle, 1):

            line = line.strip()

            if not line or line.startswith("#"):
                continue

            values = [
                value.strip()
                for value in line.split(",")
            ]

            if len(values) != EXPECTED_FEATURE_COUNT:

                raise ValueError(
                    f"Line {line_number}: Expected "
                    f"{EXPECTED_FEATURE_COUNT} features, "
                    f"but found {len(values)}."
                )

            try:

                # Preserve missing values for the trained imputer.
                row = [
                    float(value) if value else np.nan
                    for value in values
                ]

            except ValueError:

                raise ValueError(
                    f"Invalid numerical feature at line {line_number}"
                )

            if np.isinf(row).any():

                raise ValueError(
                    f"Infinite feature value at line {line_number}"
                )

            feature_rows.append(row)

    if not feature_rows:
        raise ValueError("No feature rows found.")

    return np.asarray(feature_rows, dtype=float)


# ==========================================================
# LOAD RANDOM FOREST PIPELINE
# ==========================================================

def load_model():

    if not MODEL_FILE.is_file():

        raise FileNotFoundError(
            f"Random Forest model not found: {MODEL_FILE}"
        )

    model = joblib.load(MODEL_FILE)

    if not hasattr(model, "feature_names_in_"):

        raise ValueError(
            "Model does not contain stored feature names."
        )

    if model.n_features_in_ != EXPECTED_FEATURE_COUNT:

        raise ValueError(
            f"Expected {EXPECTED_FEATURE_COUNT} model features, "
            f"but found {model.n_features_in_}."
        )

    feature_names = list(model.feature_names_in_)

    if len(feature_names) != EXPECTED_FEATURE_COUNT:

        raise ValueError(
            "Model feature-name count does not match 80."
        )

    if POSITIVE_CLASS not in model.classes_:

        raise ValueError(
            f"Positive class {POSITIVE_CLASS} is not present in model."
        )

    if 0 not in model.classes_:

        raise ValueError(
            "Negative class 0 is not present in model."
        )

    return model, feature_names


# ==========================================================
# MAIN PREDICTION
# ==========================================================

def main():

    parser = argparse.ArgumentParser(
        description="APPred: Split4 Random Forest prediction"
    )

    parser.add_argument(
        "--sfasta",
        required=True,
        help="Input S-FASTA file"
    )

    parser.add_argument(
        "--features",
        required=True,
        help="Split4 feature file generated by pro2aac_split.pl"
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Output TSV file"
    )

    args = parser.parse_args()

    # ------------------------------------------------------
    # Load peptide sequences
    # ------------------------------------------------------

    peptides = read_sfasta(args.sfasta)

    # ------------------------------------------------------
    # Load Split4 features
    # ------------------------------------------------------

    X = read_features(args.features)

    if len(peptides) != X.shape[0]:

        raise ValueError(
            f"Number of peptides ({len(peptides)}) does not "
            f"match number of feature rows ({X.shape[0]})."
        )

    # ------------------------------------------------------
    # Load trained Random Forest pipeline
    # ------------------------------------------------------

    model, feature_names = load_model()

    # ------------------------------------------------------
    # Create DataFrame in exact training feature order
    # ------------------------------------------------------

    X_df = pd.DataFrame(
        X,
        columns=feature_names
    )

    # ------------------------------------------------------
    # Predict APP probabilities
    # ------------------------------------------------------

    probabilities_all = model.predict_proba(X_df)

    positive_class_index = list(model.classes_).index(
        POSITIVE_CLASS
    )

    probabilities = probabilities_all[:, positive_class_index]

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    # ------------------------------------------------------
    # Generate output
    # ------------------------------------------------------

    output_path = Path(args.output)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_path, "w", newline="") as handle:

        writer = csv.writer(
            handle,
            delimiter="\t"
        )

        writer.writerow([
            "S.No.",
            "PeptideId",
            "Sequence",
            "Probability (%)",
            "Activity"
        ])

        for i, peptide in enumerate(peptides):

            probability_percent = probabilities[i] * 100

            if predictions[i] == POSITIVE_CLASS:

                activity = "Anti-proliferative"

            else:

                activity = "Non-Anti-proliferative"

            writer.writerow([
                i + 1,
                peptide["PeptideID"],
                peptide["Sequence"],
                f"{probability_percent:.2f}",
                activity
            ])

    print("Random Forest prediction completed successfully.")
    print("Number of peptides:", len(peptides))
    print("Number of features:", X.shape[1])
    print("Threshold:", THRESHOLD)
    print("Output file:", output_path)


# ==========================================================
# EXECUTION
# ==========================================================

if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print(
            "ERROR:",
            str(error),
            file=sys.stderr
        )

        sys.exit(1)
