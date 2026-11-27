# APPred
### Machine Learning-Based Classification of Anti-Proliferative Peptides

## Overview

APPred is a machine learning-based tool developed for the classification of anti-proliferative peptides (APPs). It uses peptide sequence-derived features and a trained Random Forest classifier to distinguish anti-proliferative peptides from negative-class peptides.

The selected model uses the Split-4 amino acid composition (Split-4 AAC) feature representation with a Random Forest classifier.

This repository provides the feature-generation scripts, processed datasets, model-training and evaluation scripts, model interpretation analyses, trained model, and standalone prediction application.

The repository is intended to support reproducibility of the APPred model development, evaluation, and application workflows.

## Repository Structure

```text
APPred/
│
├── Feature_Generation/
│   ├── pro2aac.pl
│   ├── pro2aac_split.pl
│   └── pro2dpc.pl
│
├── processed_datasets/
│   └── split4/
│       ├── prepare_sp4.py
│       ├── sfastaposi
│       ├── sfastanega
│       ├── sp4-posi
│       ├── sp4-nega
│       ├── train_80_with_ID.csv
│       └── test_20_with_ID.csv
│
├── Model_Training/
│   └── train_split4_random_forest_test_independent.py
│
├── Final_Model/
│   ├── Split4_Random_Forest_trained_model.joblib
│   └── random_forest_feature_importance.csv
│
├── Model_Evaluation/
│   ├── run_classifiers_10fold_CV_only.py
│   └── 10-fold_mcnemar_results/
│       ├── combined_OOF_predictions.csv
│       ├── mcnemar_all_comparisons.csv
│       ├── mcnemar_significant_comparisons.csv
│       └── model_performance_ranking.csv
│
├── Model_Interpretation/
│   ├── SHAP_analysis/
│   │   └── SHAP_Split4_RF.py
│   │
│   └── learning_curve/
│       └── learning_curve_independent_test.py
│
├── Standalone/
│   ├── app.py
│   ├── APPred
│   ├── install.sh
│   ├── check_installation.sh
│   ├── requirements.txt
│   ├── README.md
│   ├── scripts/
│   │   ├── APPred_random_forest_predict.py
│   │   ├── fasta2sfasta.pl
│   │   └── pro2aac_split.pl
│   └── Split4_Random_Forest_Independent_Test/
│
├── README.md
└── .gitignore
```

## Dataset

The dataset contains experimentally validated anti-proliferative peptides (positive samples) and negative-class peptide sequences.

The dataset was divided into two subsets:

- **Training dataset (80%):** Used for model development and internal validation.
- **Independent test dataset (20%):** Reserved for evaluating the generalization performance of the selected model.

The processed datasets are available in:

`processed_datasets/split4/`

The directory contains:

- `train_80_with_ID.csv`: Processed training dataset.
- `test_20_with_ID.csv`: Processed independent test dataset.
- `sfastaposi` and `sfastanega`: Sequence files in S-FASTA format.
- `sp4-posi` and `sp4-nega`: Generated Split-4 feature files.
- `prepare_sp4.py`: Script for preparing Split-4 feature data.

## Feature Generation

Peptide sequences are represented using sequence-derived numerical features.

The Perl scripts available in `Feature_Generation/` include:

- `pro2aac.pl`: Amino Acid Composition (AAC).
- `pro2aac_split.pl`: Split-based Amino Acid Composition.
- `pro2dpc.pl`: Dipeptide Composition (DPC).

### Split-4 Feature Representation

The Split-4 representation divides peptide sequences into four segments and calculates amino acid composition for each segment.

The processed Split-4 feature datasets used for model development are available in:

`processed_datasets/split4/`

## Model Development and Training

Multiple machine learning classifiers and feature representations were investigated during model development.

The classifier evaluation workflow includes:

1. Artificial Neural Network (ANN_MLP)
2. AdaBoost
3. Decision Tree
4. K-Nearest Neighbors (KNN)
5. Logistic Regression
6. Naive Bayes
7. Random Forest
8. Support Vector Machine (SVM)
9. XGBoost

The selected model uses the Split-4 feature representation with a Random Forest classifier.

### Final Model Training

The final Random Forest model is trained using the complete 80% training dataset and evaluated using the independent 20% test dataset.

Training and independent testing are performed using:

`Model_Training/train_split4_random_forest_test_independent.py`

The trained model and associated feature importance information are provided in:

`Final_Model/`

Files:

- `Split4_Random_Forest_trained_model.joblib`
- `random_forest_feature_importance.csv`

## Model Evaluation

The evaluation workflow includes ten-fold cross-validation, independent testing, and statistical comparison of classifier performance.

### 1. Ten-fold Cross-validation

Ten-fold stratified cross-validation is used to evaluate and compare the nine machine learning classifiers using the 80% training dataset.

The evaluation script is:

`Model_Evaluation/run_classifiers_10fold_CV_only.py`

Out-of-fold predictions are generated for statistical comparison of classifier performance.

### 2. Independent Test Evaluation

The independent 20% test dataset is used to evaluate the generalization performance of the selected Split-4 Random Forest model.

The evaluation script is:

`Model_Training/train_split4_random_forest_test_independent.py`

The analysis generates:

- Independent test performance metrics.
- Confusion matrix.
- Classification report.
- Individual peptide predictions.
- Random Forest feature importance.
- Run information.

### 3. Statistical Comparison Using McNemar's Test

Pairwise McNemar statistical testing is used to compare the classification performance of different machine learning classifiers based on their out-of-fold predictions.

The available results are stored in:

`Model_Evaluation/10-fold_mcnemar_results/`

The directory contains:

- `combined_OOF_predictions.csv`: Combined out-of-fold predictions.
- `mcnemar_all_comparisons.csv`: Pairwise McNemar test results.
- `mcnemar_significant_comparisons.csv`: Statistically significant comparisons.
- `model_performance_ranking.csv`: Classifier performance ranking.

## Model Interpretation

Model interpretation analyses are performed to investigate the contribution of sequence-derived features and examine model behaviour.

### 1. SHAP Analysis

SHapley Additive exPlanations (SHAP) is used to interpret the Random Forest model and assess the contribution of individual features to model predictions.

Script:

`Model_Interpretation/SHAP_analysis/SHAP_Split4_RF.py`

### 2. Learning Curve Analysis

Learning-curve analysis is performed to examine model performance as the size of the training dataset increases.

Script:

`Model_Interpretation/learning_curve/learning_curve_independent_test.py`

## Final Selected Model

The final selected APPred model is:

**Split-4 AAC + Random Forest**

The trained model is provided as a Joblib file:

`Final_Model/Split4_Random_Forest_trained_model.joblib`

The feature importance file is also provided to support interpretation of the selected model.

## Standalone APPred Application

A standalone version of APPred is available in the `Standalone/` directory.

It provides the required scripts, trained model, and installation files to run peptide classification independently.

The standalone application includes:

- Random Forest prediction script.
- FASTA-to-S-FASTA conversion script.
- Split-4 feature-generation script.
- Trained Random Forest model.
- Installation and environment-check scripts.

For installation, configuration, and usage instructions, refer to:

`Standalone/README.md`

## Software Requirements

APPred uses Python and Perl-based scripts.

The standalone application's Python dependencies and installation instructions are provided in:

- `Standalone/requirements.txt`
- `Standalone/install.sh`
- `Standalone/check_installation.sh`
- `Standalone/README.md`

Perl is required to execute the Perl-based sequence conversion and feature-generation scripts.

Additional Python packages may be required for model training, evaluation, and interpretation. Users should install the dependencies required by the corresponding scripts before running these analyses.

## Reproducibility

This repository provides the processed datasets, feature-generation scripts, model-training and evaluation scripts, interpretation workflows, and trained Random Forest model to support reproducibility of APPred.

The analysis scripts use paths relative to the repository structure. Therefore, users should preserve the directory organisation when running the scripts.

The independent test dataset is kept separate from the training dataset and is used for independent evaluation of the selected model.

For standalone installation and prediction, follow the instructions provided in `Standalone/README.md`.
