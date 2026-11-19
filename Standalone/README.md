# APPred
## Anti-proliferative Peptide Prediction Tool

APPred is a Linux command-line application for predicting the
anti-proliferative activity of peptide sequences using a trained
Split4 + XGBoost machine-learning model.

### Features

- Accepts FASTA files containing multiple peptide sequences.
- Automatic FASTA-to-S-FASTA conversion.
- Automatic Split4 feature generation.
- 80 features per peptide.
- Prediction using a trained XGBoost model.
- Results generated in CSV format.

### System Requirements

- Linux operating system
- Python 3.13
- Perl

### Python Dependencies

- NumPy 2.5.5
- Pandas 3.0.6
- XGBoost 3.4.2

### Installation

Extract the APPred package.

Open a terminal in the APPred directory:

    cd APPred_Standalone

Run:

    chmod +x install.sh
    ./install.sh

### Usage

Predict peptides:

    APPred -i input.fasta

Specify an output file:

    APPred -i input.fasta -o predictions.csv

Display help:

    APPred --help

### Input Format

Input sequences must be provided in FASTA format.

Example:

    >Peptide_1
    ACDEFGHIKLMNPQRSTVWY

    >Peptide_2
    GIGKFLHSAKKFGKAFVGEIMNS

Current sequence restrictions:

- Minimum length: 2 amino acids
- Maximum length: 60 amino acids
- Only the 20 standard amino acids are accepted.

### Output

Default output:

    APPred_results.csv

Output columns:

- S.No.
- PeptideId
- Sequence
- Probability (%)
- Activity

Activity categories:

- Anti-proliferative
- Non-Anti-proliferative

Classification threshold: 0.50.

### Prediction Method

APPred uses a trained Split4 + XGBoost model.

The workflow consists of:

1. FASTA-to-S-FASTA conversion.
2. Split4 feature generation.
3. Generation of 80 features.
4. XGBoost-based prediction.
5. CSV result generation.

Model training is not performed during prediction.

### Project Structure

APPred_Standalone/
    app.py
    APPred
    install.sh
    check_installation.sh
    requirements.txt
    README.md
    scripts/
    Final_Split4_XGBoost_Model/
    results/

### Important

Predictions are computational estimates and should be interpreted alongside experimental evidence.

The supplied model files and processing scripts must remain in their original directories.
