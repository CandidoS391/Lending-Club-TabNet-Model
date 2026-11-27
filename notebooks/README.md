# Notebooks

This directory contains the Jupyter notebooks developed for
the LendingClub loan default prediction project, covering
both traditional machine learning and deep learning approaches.
The notebooks were developed and executed using Google Colab
and Kaggle.

## Notebook Descriptions

### `loan-predictory-dl-version.ipynb`

This notebook covers the implementation, training, and evaluation of TabNet for binary loan-status classification. Its contents include:

- Dataset loading, cleaning, and preprocessing.
- Training, validation, and testing partitions.
- Baseline TabNet implementation and training.
- Model evaluation and classification metrics.
- Global feature importance and sequential attention mask visualization.
- Randomized hyperparameter search.
- Baseline and tuned model comparison.
- Model checkpointing and preservation of experimental results.

### `loan_predictor_ml_model.ipynb`

This notebook contains the original LendingClub loan default prediction project developed as part of ACM DAS. It establishes a traditional machine learning baseline for the subsequent deep learning implementation.

Its contents include:

- Dataset loading, exploratory data analysis, and feature selection.
- Data cleaning, numerical standardization, and categorical encoding.
- Stratified training and testing partitions.
- Implementation and training of three traditional machine learning classifiers:
  - Logistic Regression
  - Random Forest
  - XGBoost
- Handling class imbalance through model-specific weighting strategies.
- Model evaluation using ROC-AUC, confusion matrices, precision, recall, accuracy, and F1-score.

The notebook was developed and executed using Google Colab. Its experimental results serve as reference points for evaluating the subsequent TabNet implementation, with differences in data preparation and experimental configurations taken into consideration.


## Execution Environment

The notebooks are designed to run on Kaggle, with GPU acceleration recommended for model training.

The original LendingClub dataset, trained model checkpoints, preprocessing pipeline, and associated experimental artifacts are stored on Kaggle and are not included in this repository.

## Dependencies

The primary dependencies include:

- PyTorch
- PyTorch TabNet
- NumPy
- pandas
- scikit-learn
- Matplotlib
- Joblib

For additional information regarding the project objectives, dataset, architecture, and technical report, refer to the [main repository README](../README.md).
