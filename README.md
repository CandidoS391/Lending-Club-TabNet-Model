# LendingClub Loan Default Prediction Using TabNet

This repository houses an experimental deep learning project investigating the use of **TabNet**, an attention-based neural network architecture designed for tabular data, to predict loan repayment outcomes using historical LendingClub data.

Developed as part of an exploratory deep learning initiative within UCR's **Associated Computing Machinery: Data Analytics Society (DAS)**.

## Project Overview

This project investigates whether a specialized deep learning architecture can effectively model and predict loan default risk using borrower financial characteristics and loan information. The prediction task is formulated as a binary classification problem:

- **Fully Paid (0):** The borrower successfully repaid the loan.
- **Charged Off (1):** The loan was written off as a loss.

The project builds upon an earlier LendingClub classification exercise that explored traditional machine learning approaches, including Logistic Regression, Random Forest, and XGBoost.

Rather than reproducing these models, this extension focuses on neural network architecture, training, feature selection, and interpretability.

## Dataset

This project utilizes historical LendingClub loan data from
2007 through the fourth quarter of 2018, consisting of loan
characteristics, borrower financial information, and loan
repayment outcomes.

- **Original Data Provider:** LendingClub Corporation
- **Dataset Source:** [All Lending Club Loan Data (Kaggle)](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
- **Dataset Period:** 2007–2018 Q4

The original dataset is not included in this repository.
Data preprocessing, model training, and experimentation
are conducted using Kaggle Notebooks.

For the initial TabNet experiments, nine input features were selected:

| Category | Features |
|---|---|
| Loan Characteristics | `loan_amnt`, `term`, `int_rate`, `grade` |
| Borrower Information | `emp_length`, `home_ownership`, `annual_inc` |
| Financial Information | `dti` |
| Loan Purpose | `purpose` |

Only loans with a final status of `Fully Paid` or `Charged Off` are considered.

The dataset is processed using pandas and scikit-learn, including missing-value handling, categorical encoding, numerical standardization, and stratified data splitting.

**Note:** The original dataset is not included in this repository. Data loading and model training are performed through Kaggle.

## Model Architecture

The project uses **TabNet**, introduced by Arık and Pfister (2021), an architecture designed specifically for learning from tabular data.

Unlike conventional feedforward neural networks, TabNet performs sequential, learned feature selection using attention masks.

Its principal components include:

- **Attentive Transformers:** Learn sparse feature-selection masks at each decision step.
- **Feature Transformers:** Process selected features through nonlinear transformations and Gated Linear Units.
- **Sequential Decision Steps:** Allow the model to construct representations across multiple feature-selection stages.
- **Decision Aggregation:** Combines information from the decision steps to produce a final prediction.

The initial implementation uses three decision steps with 16-dimensional attention and decision representations.

## Experiments

The project currently includes:

1. **Baseline TabNet:** Train and evaluate an initial architecture.
2. **Feature Importance:** Investigate the relative importance of encoded borrower and loan characteristics.
3. **Attention Visualization:** Examine the feature-selection masks generated across decision steps.
4. **Hyperparameter Optimization:** Evaluate three additional configurations varying architectural and optimization parameters.
5. **Model Evaluation:** Compare baseline and tuned configurations using classification metrics.

## Preliminary Results

The initial TabNet model produced the following results on the held-out test partition:

| Metric | Baseline TabNet |
|---|---:|
| ROC-AUC | 0.7083 |
| Average Precision (PR-AUC) | 0.3672 |
| Accuracy | 0.63 |
| Charged-Off Precision | 0.30 |
| Charged-Off Recall | 0.68 |
| Charged-Off F1-score | 0.42 |

Initial feature-importance analysis suggests that the model places substantial emphasis on interest rate and selected loan-purpose categories.

The results are preliminary and should not be interpreted as evidence of suitability for real-world lending decisions.

## Tools and Technologies

- Python
- PyTorch
- PyTorch TabNet
- pandas and NumPy
- scikit-learn
- Matplotlib
- Kaggle Notebooks (GPU training)

## References

Arık, S. Ö., & Pfister, T. (2021). *TabNet: Attentive Interpretable Tabular Learning*. Proceedings of the AAAI Conference on Artificial Intelligence, 35(8), 6679–6687.

https://arxiv.org/abs/1908.07442

---

*Disclaimer: This project is intended for educational and research exploration purposes, it is not a production-centered credit-risk assessment.*
