#!/usr/bin/env python3

import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path


# ==========================================================
# 1. APPLICATION PATHS
# ==========================================================

APP_DIR = Path(__file__).resolve().parent

SCRIPTS_DIR = APP_DIR / "scripts"

FASTA_CONVERTER = SCRIPTS_DIR / "fasta2sfasta.pl"

FEATURE_GENERATOR = SCRIPTS_DIR / "pro2aac_split.pl"

PREDICTOR = SCRIPTS_DIR / "APPred_random_forest_predict.py"

MODEL_FILE = (
    APP_DIR
    / "Split4_Random_Forest_Independent_Test"
    / "Split4_Random_Forest_trained_model.joblib"
)

RESULTS_DIR = APP_DIR / "results"


# ==========================================================
# 2. FASTA READING AND VALIDATION
# ==========================================================

VALID_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")


def read_and_validate_fasta(input_file):

    sequences = []

    current_id = None

    current_sequence = []

    with open(input_file, "r") as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            if line.startswith(">"):

                if current_id is not None:

                    sequences.append(
                        (current_id, "".join(current_sequence).upper())
                    )

                current_id = line[1:].strip()

                if not current_id:

                    raise ValueError(
                        "A FASTA record has an empty identifier."
                    )

                current_sequence = []

            else:

                if current_id is None:

                    raise ValueError(
                        "Invalid FASTA file: sequence found before FASTA header."
                    )

                current_sequence.append(line)

    if current_id is not None:

        sequences.append(
            (current_id, "".join(current_sequence).upper())
        )

    if not sequences:

        raise ValueError(
            "No peptide sequences found in the input file."
        )

    for peptide_id, sequence in sequences:

        if not sequence:

            raise ValueError(
                f"Empty sequence found: {peptide_id}"
            )

        if len(sequence) < 2 or len(sequence) > 60:

            raise ValueError(
                f"{peptide_id}: sequence length must be between "
                "2 and 60 amino acids."
            )

        invalid = set(sequence) - VALID_AMINO_ACIDS

        if invalid:

            raise ValueError(
                f"{peptide_id}: invalid amino acid(s): "
                f"{', '.join(sorted(invalid))}"
            )

    return sequences


# ==========================================================
# 3. RUN EXTERNAL COMMANDS
# ==========================================================

def run_command(command, working_directory):

    print("\nRunning:", " ".join(map(str, command)))

    result = subprocess.run(
        command,
        cwd=working_directory,
        text=True,
        capture_output=True
    )

    if result.stdout:
        print(result.stdout)

    if result.stderr:
        print(result.stderr)

    if result.returncode != 0:

        raise RuntimeError(
            f"Command failed with exit code {result.returncode}"
        )


# ==========================================================
# 4. MAIN APPRED PIPELINE
# ==========================================================

def main():

    parser = argparse.ArgumentParser(
        description="APPred: Anti-proliferative Peptide Prediction Tool"
    )

    parser.add_argument(
        "-i", "--input",
        required=True,
        help="Input peptide FASTA file"
    )

    parser.add_argument(
        "-o", "--output",
        default="APPred_results.csv",
        help="Output CSV file (default: APPred_results.csv)"
    )

    args = parser.parse_args()

    input_file = Path(args.input).resolve()

    output_file = Path(args.output).resolve()

    # ------------------------------------------------------
    # Check required files
    # ------------------------------------------------------

    required_files = [

        FASTA_CONVERTER,

        FEATURE_GENERATOR,

        PREDICTOR,

        MODEL_FILE

    ]

    for file_path in required_files:

        if not file_path.is_file():

            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

    if not input_file.is_file():

        raise FileNotFoundError(
            f"Input FASTA file not found: {input_file}"
        )

    # ------------------------------------------------------
    # Validate input sequences
    # ------------------------------------------------------

    print("\n==========================================")
    print(" APPred - Anti-proliferative Peptide Tool")
    print(" Split4 Random Forest Model")
    print("==========================================")

    sequences = read_and_validate_fasta(input_file)

    print(f"\nInput file: {input_file}")

    print(f"Number of peptides: {len(sequences)}")

    # ------------------------------------------------------
    # Create output and temporary directories
    # ------------------------------------------------------

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with tempfile.TemporaryDirectory(
        prefix="APPred_",
        dir=RESULTS_DIR
    ) as temporary_directory:

        work_dir = Path(temporary_directory)

        normalized_fasta = work_dir / "input.fasta"

        sfasta_file = work_dir / "seq.sfasta"

        feature_file = work_dir / "split4_features.txt"

        prediction_file = work_dir / "predictions.tsv"

        # --------------------------------------------------
        # Write normalized FASTA
        # --------------------------------------------------

        with open(normalized_fasta, "w") as file:

            for peptide_id, sequence in sequences:

                file.write(f">{peptide_id}\n")

                file.write(f"{sequence}\n")

        # --------------------------------------------------
        # Step 1: FASTA to S-FASTA
        # --------------------------------------------------

        print("\n[1/4] Converting FASTA to S-FASTA...")

        run_command(
            [
                "perl",
                str(FASTA_CONVERTER),
                "-i", str(normalized_fasta),
                "-o", str(sfasta_file)
            ],
            work_dir
        )

        if not sfasta_file.is_file() or sfasta_file.stat().st_size == 0:

            raise RuntimeError(
                "S-FASTA file was not generated."
            )

        # --------------------------------------------------
        # Step 2: Generate Split4 features
        # --------------------------------------------------

        print("\n[2/4] Generating Split4 features...")

        run_command(
            [
                "perl",
                str(FEATURE_GENERATOR),
                "-i", str(sfasta_file),
                "-o", str(feature_file),
                "-n", "4"
            ],
            work_dir
        )

        if not feature_file.is_file() or feature_file.stat().st_size == 0:

            raise RuntimeError(
                "Split4 feature file was not generated."
            )

        # --------------------------------------------------
        # Step 3: Random Forest prediction
        # --------------------------------------------------

        print(
            "\n[3/4] Running Split4 + Random Forest prediction..."
        )

        run_command(
            [
                sys.executable,
                str(PREDICTOR),
                "--sfasta", str(sfasta_file),
                "--features", str(feature_file),
                "--output", str(prediction_file)
            ],
            work_dir
        )

        if not prediction_file.is_file() or prediction_file.stat().st_size == 0:

            raise RuntimeError(
                "Prediction file was not generated."
            )

        # --------------------------------------------------
        # Step 4: Convert TSV results into CSV
        # --------------------------------------------------

        print("\n[4/4] Preparing final CSV results...")

        with open(prediction_file, "r", newline="") as infile:

            reader = csv.DictReader(
                infile,
                delimiter="\t"
            )

            if not reader.fieldnames:

                raise RuntimeError(
                    "Prediction file has no column headers."
                )

            with open(output_file, "w", newline="") as outfile:

                writer = csv.DictWriter(
                    outfile,
                    fieldnames=reader.fieldnames
                )

                writer.writeheader()

                writer.writerows(reader)

    # ------------------------------------------------------
    # Completion
    # ------------------------------------------------------

    print("\n==========================================")

    print(" APPred prediction completed successfully")

    print(" Model: Split4 Random Forest")

    print("==========================================")

    print(f"Number of peptides: {len(sequences)}")

    print(f"Output file: {output_file}")


# ==========================================================
# 5. RUN APPLICATION
# ==========================================================

if __name__ == "__main__":

    try:

        main()

    except Exception as error:

        print(
            "\nERROR:",
            error,
            file=sys.stderr
        )

        sys.exit(1)
