#!/usr/bin/env python3

import argparse
from pathlib import Path
import pandas as pd


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

DPC_FEATURES = [
    aa1 + aa2
    for aa1 in AMINO_ACIDS
    for aa2 in AMINO_ACIDS
]

SP2_FEATURES = [
    f"SP2_part{part}_{aa}"
    for part in (1, 2)
    for aa in AMINO_ACIDS
]

FEATURE_NAMES = DPC_FEATURES + SP2_FEATURES


def read_feature_file(filename, label):
    path = Path(filename)

    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    df = pd.read_csv(
        path,
        comment="#",
        header=None,
        skipinitialspace=True
    )

    df = df.dropna(how="all")
    df = df.dropna(axis=1, how="all")

    if df.shape[1] != 440:
        raise ValueError(
            f"{path}: expected 440 features "
            f"(400 DPC + 40 SP2), found {df.shape[1]}."
        )

    df = df.apply(pd.to_numeric, errors="raise")

    if df.isnull().values.any():
        raise ValueError(f"Missing values found in {path}")

    df.columns = FEATURE_NAMES
    df["Label"] = label

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Prepare a labelled DPC + SP2 peptide feature dataset."
    )

    parser.add_argument("--positive", required=True,
                        help="Combined positive DPC + SP2 file")
    parser.add_argument("--negative", required=True,
                        help="Combined negative DPC + SP2 file")
    parser.add_argument("--output", required=True,
                        help="Output CSV filename")
    parser.add_argument("--force", action="store_true",
                        help="Allow overwriting an existing output file")

    args = parser.parse_args()

    output_file = Path(args.output).resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)

    if output_file.exists() and not args.force:
        raise FileExistsError(
            f"Output already exists: {output_file}\n"
            "Choose another filename or use --force to overwrite."
        )

    positive_df = read_feature_file(args.positive, label=1)
    negative_df = read_feature_file(args.negative, label=-1)

    combined_df = pd.concat(
        [positive_df, negative_df],
        ignore_index=True
    )

    combined_df.to_csv(output_file, index=False)

    print("\nDPC + SP2 dataset preparation completed.")
    print("Positive peptides:", len(positive_df))
    print("Negative peptides:", len(negative_df))
    print("Total peptides:", len(combined_df))
    print("Total columns:", len(combined_df.columns))
    print("Output file:", output_file)


if __name__ == "__main__":
    main()
