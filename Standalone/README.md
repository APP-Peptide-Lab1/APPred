# APPred
## Anti-proliferative Peptide Prediction Tool

APPred is a Linux command-line application for predicting the anti-proliferative activity of peptide sequences using a trained Split4 + Random Forest machine-learning model.

### Features

- Accepts FASTA files containing multiple peptide sequences.
- Automatic FASTA-to-S-FASTA conversion.
- Automatic Split4 feature generation.
- Generation of 80 features per peptide.
- Prediction using a trained Random Forest model.
- Results generated in CSV format.

### System Requirements

- Linux operating system
- Python 3.13
- Perl

### Python Dependencies

- NumPy 2.5.5
- Pandas 3.0.6
- Scikit-learn 1.9.1
- Joblib >= 1.4.2

All Python dependencies are installed automatically through `requirements.txt`.

### Installation

Extract the APPred package.

Open a terminal in the APPred directory:

    cd APPred_Standalone

Run the installation script:

    chmod +x install.sh
    ./install.sh

Verify the installation:

    ./check_installation.sh

The verification script checks the required dependencies, processing scripts and trained Random Forest model.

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

- Minimum length: 2 amino acids.
- Maximum length: 60 amino acids.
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

APPred uses a trained Split4 + Random Forest model implemented as a Scikit-learn Pipeline.

The prediction workflow consists of:

1. FASTA-to-S-FASTA conversion.
2. Split4 feature generation.
3. Generation of 80 features per peptide.
4. Random Forest-based prediction.
5. CSV result generation.

The trained model is loaded from:

    Split4_Random_Forest_Independent_Test/Split4_Random_Forest_trained_model.joblib

Model training is not performed during prediction.

### Project Structure

    APPred_Standalone/
    |
    ├── app.py
    ├── APPred
    ├── install.sh
    ├── check_installation.sh
    ├── requirements.txt
    ├── README.md
    |
    ├── scripts/
    |   ├── fasta2sfasta.pl
    |   ├── pro2aac_split.pl
    |   └── APPred_random_forest_predict.py
    |
    ├── Split4_Random_Forest_Independent_Test/
    |   └── Split4_Random_Forest_trained_model.joblib
    |
    └── results/

### Important

- Predictions are computational estimates and should be interpreted alongside experimental evidence.
- The supplied trained model and processing scripts must remain in their original directories.
- Do not rename or move the required model and processing files.