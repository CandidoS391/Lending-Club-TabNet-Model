# Notebooks

This directory contains the Jupyter notebooks developed for the LendingClub loan default prediction project using TabNet. All notebooks are developed and executed using Kaggle.

## Notebook Descriptions

### `tabnet_training.ipynb`

This notebook covers the implementation, training, and evaluation of TabNet for binary loan-status classification. Its contents include:

- Dataset loading, cleaning, and preprocessing.
- Training, validation, and testing partitions.
- Baseline TabNet implementation and training.
- Model evaluation and classification metrics.
- Global feature importance and sequential attention mask visualization.
- Randomized hyperparameter search.
- Baseline and tuned model comparison.
- Model checkpointing and preservation of experimental results.

### Analysis Notebook (Planned)

A separate analysis notebook may be developed to support the accompanying technical report. It will utilize the previously saved model checkpoints and experimental results to conduct further analysis and generate additional visualizations without requiring model retraining.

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
