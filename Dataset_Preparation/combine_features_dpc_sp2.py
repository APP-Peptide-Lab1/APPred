#!/usr/bin/env python3

import argparse
from pathlib import Path
import pandas as pd


def read_features(filename):
    path = Path(filename)

    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    df = pd.read_csv(
        path,
        comment="#",
        header=None,
        skipinitialspace=True
    )

    df = df.dropna(axis=1, how="all")
    df = df.dropna(how="all")
    df = df.apply(pd.to_numeric, errors="raise")

    if df.empty:
        raise ValueError(f"No feature data found in {path}")

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Combine DPC and SP2 features for positive and negative peptides."
    )

    parser.add_argument("--dpc-positive", required=True,
                        help="Positive peptide DPC feature file")
    parser.add_argument("--sp2-positive", required=True,
                        help="Positive peptide SP2 feature file")
    parser.add_argument("--dpc-negative", required=True,
                        help="Negative peptide DPC feature file")
    parser.add_argument("--sp2-negative", required=True,
                        help="Negative peptide SP2 feature file")
    parser.add_argument("--out-dir", default=".",
                        help="Output directory (default: current directory)")
    parser.add_argument("--force", action="store_true",
                        help="Allow overwriting existing output files")

    args = parser.parse_args()

    output_dir = Path(args.out_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    positive_output = output_dir / "positive_dpc_sp2"
    negative_output = output_dir / "negative_dpc_sp2"

    outputs = [positive_output, negative_output]

    if not args.force:
        existing = [str(p) for p in outputs if p.exists()]
        if existing:
            raise FileExistsError(
                "Output files already exist:\n" +
                "\n".join(existing) +
                "\nChoose another --out-dir or use --force to overwrite."
            )

    dpc_pos = read_features(args.dpc_positive)
    sp2_pos = read_features(args.sp2_positive)
    dpc_neg = read_features(args.dpc_negative)
    sp2_neg = read_features(args.sp2_negative)

    if len(dpc_pos) != len(sp2_pos):
        raise ValueError("Positive DPC and SP2 files have different row counts.")

    if len(dpc_neg) != len(sp2_neg):
        raise ValueError("Negative DPC and SP2 files have different row counts.")

    positive = pd.concat(
        [dpc_pos.reset_index(drop=True),
         sp2_pos.reset_index(drop=True)],
        axis=1
    )

    negative = pd.concat(
        [dpc_neg.reset_index(drop=True),
         sp2_neg.reset_index(drop=True)],
        axis=1
    )

    positive.to_csv(positive_output, index=False, header=False)
    negative.to_csv(negative_output, index=False, header=False)

    print("Feature combination completed.")
    print("Positive dataset shape:", positive.shape)
    print("Negative dataset shape:", negative.shape)
    print("Positive output:", positive_output)
    print("Negative output:", negative_output)


if __name__ == "__main__":
    main()
