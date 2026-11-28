# Notebooks

This directory contains the Jupyter notebooks developed for the LendingClub loan default prediction project, covering both traditional machine learning and deep learning approaches.

The traditional machine learning implementation originates from a collaborative ACM DAS project, while the TabNet implementation represents an independent deep learning extension.

## Notebook Descriptions

### [`loan_predictor_ml_model.ipynb`](loan_predictor_ml_model.ipynb)

This notebook contains the original LendingClub loan default prediction project developed as part of ACM DAS. It establishes traditional machine learning reference points for the subsequent deep learning implementation.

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

### [`loan-predictor-dl-version.ipynb`](loan-predictor-dl-version.ipynb)

This notebook covers the independent implementation, training, and evaluation of TabNet for binary loan-status classification.

Its contents include:

- Dataset loading, cleaning, and preprocessing.
- Stratified training, validation, and testing partitions.
- Baseline TabNet implementation and training.
- Model evaluation and classification metrics.
- Global feature importance and sequential attention mask visualization.
- Randomized hyperparameter search across three additional configurations.
- Baseline and validation-selected model comparison.
- Model checkpointing and preservation of experimental results.

The notebook was developed and executed using Kaggle Notebooks with GPU acceleration.

## Execution Environment

| Notebook | Platform | Computational Resources |
|---|---|---|
| `loan_predictor_ml_model.ipynb` | Google Colab | CPU |
| `loan-predictor-dl-version.ipynb` | Kaggle | GPU recommended |

Both notebooks contain saved execution outputs documenting their experimental results.

To reproduce the experiments, the original LendingClub dataset must be obtained separately, and the dataset paths must be adjusted to match the execution environment.

Trained TabNet model checkpoints, the fitted preprocessing pipeline, hyperparameter search results, feature importance measurements, and associated experimental artifacts are preserved through Kaggle notebook outputs.

The original dataset and saved model artifacts are not included in this repository.

## Dependencies

### Shared Dependencies

- NumPy
- pandas
- scikit-learn
- Matplotlib
- Joblib

### Traditional Machine Learning

- XGBoost

### Deep Learning

- PyTorch
- PyTorch TabNet (`pytorch-tabnet`)

## Experimental Comparison

The notebooks use the same nine original predictors and binary loan-status classification objective. However, differences in preprocessing, training partitions, and class-balancing strategies should be taken into consideration when comparing their experimental results.

The accompanying technical report provides a comprehensive comparison of all evaluated models, including their predictive performance, training configurations, interpretability, and experimental limitations.

## Additional Documentation

- [Main Repository README](../README.md)
- [Technical Report (PDF)](../report/main.pdf)
- [LaTeX Source](../report/main.tex)
- [Citation Metadata](../CITATION.cff)

---

*These notebooks are intended for educational and technical exploration purposes, not production lending decisions.*