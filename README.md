# APPred
### Machine Learning-Based Classification of Anti-Proliferative Peptides

## Overview

APPred is a machine learning-based tool developed for the classification of anti-proliferative peptides (APPs). It uses peptide sequence-derived features and a trained XGBoost classifier to distinguish anti-proliferative peptides from negative-class peptides.

This repository provides the datasets, feature-generation scripts, model-training and evaluation scripts, final trained model, and standalone application required to use and reproduce the APPred workflow.

## Repository Contents

```text
APPred/
│
├── Dataset/
│   └── FASTA/
│       ├── Positive/
│       └── Negative/
│
├── Dataset_Preparation/
│   ├── combine_features_dpc_sp2.py
│   └── prepare_dpc_sp2.py
│
├── Feature_Generation/
│   ├── pro2aac.pl
│   ├── pro2aac_split.pl
│   └── pro2dpc.pl
│
├── processed_datasets/
│   ├── AAC/
│   ├── DPC/
│   ├── split2/
│   ├── split4/
│   ├── PCP/
│   ├── PAAC/
│   ├── dpcsp2/
│   ├── dpcsp4/
│   └── dpcpaac/
│
├── Model_Training/
│   └── train_split4_xgboost.py
│
├── Model_Evaluation/
│   ├── cross-validation_results/
│   └── run_mcnemar_all_models.py
│
├── Model_Interpretation/
│   ├── SHAP_Split4_XGBoost.py
│   └── learning_curve_independent_test_XGSplit4.py
│
├── Final_Model/
│   ├── Split4_XGBoost_Model.json
│   └── Split4_Feature_Names.json
│
└── Standalone/
    ├── app.py
    ├── APPred
    ├── install.sh
    ├── requirements.txt
    └── README.md
```

## Dataset

The dataset consists of experimentally validated anti-proliferative peptides and negative-class peptide sequences.

The dataset is divided into training and independent testing subsets:

- Training dataset: 80%
- Independent testing dataset: 20%

The same data partitions are provided in the repository to support reproducibility.

Original peptide sequences and their corresponding training and testing partitions are available under `Dataset/FASTA/`.

## Feature Representation

Multiple sequence-derived feature representations were investigated:

- Amino Acid Composition (AAC)
- Dipeptide Composition (DPC)
- Split-2 AAC
- Split-4 AAC
- Physicochemical Properties (PCP)
- Pseudo Amino Acid Composition (PAAC)
- Combined DPC and Split-2 AAC
- Combined DPC and Split-4 AAC
- Combined DPC and PAAC

The processed feature datasets are available in `processed_datasets/`.

The final selected model uses the Split-4 AAC feature representation, comprising 80 features (20 amino acids across four sequence segments).

## Model Training

The final selected classifier is an XGBoost model trained using the Split-4 feature representation.

The training script is available at:

`Model_Training/train_split4_xgboost.py`

The final trained model and corresponding feature names are provided in:

`Final_Model/`

Model training and evaluation scripts are included to support reproducibility.

## Model Evaluation

The repository includes scripts and results for model evaluation and comparison.

The evaluation workflow includes:

- Five-fold cross-validation
- Independent test-set evaluation
- Comparison of multiple machine learning classifiers
- Pairwise McNemar statistical testing
- Model interpretation using SHAP
- Learning-curve analysis

The corresponding scripts and available results are organised under `Model_Evaluation/` and `Model_Interpretation/`.

## Final Trained Model

The selected model is:

**Split4 + XGBoost**

Model files:

- `Final_Model/Split4_XGBoost_Model.json`
- `Final_Model/Split4_Feature_Names.json`

The model is also included in the standalone application directory.

## Standalone Application

A standalone implementation of APPred is provided in the `Standalone/` directory.

It includes:

- Application interface
- Prediction script
- Final trained XGBoost model
- Feature-name information
- Installation scripts
- Software requirements

For installation and usage instructions, refer to:

`Standalone/README.md`

## Software Requirements

The repository contains Python and Perl scripts.

Python dependencies required by the standalone application are listed in:

`Standalone/requirements.txt`

Additional software requirements for feature generation and model training may depend on the scripts being used.

## Reproducibility

To reproduce the workflow, users can:

1. Access the original peptide sequences and provided data partitions.
2. Generate or use the processed feature datasets.
3. Train and evaluate classifiers using the supplied scripts.
4. Use the final Split4-XGBoost model.
5. Run the standalone application for peptide classification.

The DPC + SP2 preparation scripts accept user-supplied feature files. Their input formats and usage instructions are provided through their command-line help options.

## Citation

If you use APPred in your research, please cite the associated publication:

**[Add the final publication reference here when available.]**

## Acknowledgements

We acknowledge the support and contributions of the researchers and institutions involved in the development of APPred.

## Contact

For questions regarding the software or dataset, please contact the corresponding author or the development team.
