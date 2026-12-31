# LendingClub Loan Default Prediction Using TabNet

[![License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![Citation: CFF](https://img.shields.io/badge/Citation-CFF-orange.svg)](CITATION.cff)

This repository houses an independent machine learning and deep learning project investigating loan repayment outcomes using historical LendingClub data, with particular emphasis on **TabNet**, an attention-based neural network architecture designed for tabular data.

The project builds upon an earlier collaborative loan classification project developed within the University of California, Riverside's Association for Computing Machinery — Data Analytics Society (ACM DAS), extending its traditional machine learning implementation through deep learning, hyperparameter optimization, and model interpretability.

## Technical Report

**Loan Default Prediction Using Traditional Machine Learning and TabNet**

The accompanying technical report documents the dataset, preprocessing methodology, model architectures, experimental configurations, classification results, feature importance, attention visualization, and limitations of the evaluated approaches.

- [Read the Technical Report (PDF)](report/main.pdf)
- [LaTeX Source](report/main.tex)
- [Bibliographic References](report/references.bib)

## Project Overview

This project investigates whether a specialized deep learning architecture can effectively model and predict loan default risk using borrower financial characteristics and loan information.

The prediction task is formulated as a binary classification problem:

- **Fully Paid (0):** The borrower successfully repaid the loan.
- **Charged Off (1):** The loan was written off as a loss.

The original project establishes traditional machine learning reference points through Logistic Regression, Random Forest, and XGBoost. The independent deep learning extension investigates TabNet's predictive performance, sequential feature-selection mechanism, training behavior, and interpretability.

## Dataset

This project utilizes historical LendingClub loan data from 2007 through the fourth quarter of 2018, consisting of loan characteristics, borrower financial information, and loan repayment outcomes.

- **Original Data Provider:** LendingClub Corporation
- **Public Dataset Reference:** [All Lending Club Loan Data (Kaggle)](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
- **Dataset Period:** 2007–2018 Q4

Only loans with a final status of `Fully Paid` or `Charged Off` are considered.

Following data filtering and cleaning, the dataset contains approximately 1.27 million observations.

| Loan Status |  Observations |  Proportion |
| ----------- | ------------: | ----------: |
| Fully Paid  |     1,019,356 |      80.47% |
| Charged Off |       247,426 |      19.53% |
| **Total**   | **1,266,782** | **100.00%** |

Nine input features were selected for both the traditional machine learning and deep learning implementations:

| Category              | Features                                     |
| --------------------- | -------------------------------------------- |
| Loan Characteristics  | `loan_amnt`, `term`, `int_rate`, `grade`     |
| Borrower Information  | `emp_length`, `home_ownership`, `annual_inc` |
| Financial Information | `dti`                                        |
| Loan Purpose          | `purpose`                                    |

The dataset is processed using pandas and scikit-learn, including missing-value handling, categorical encoding, numerical standardization, and stratified data splitting.

The original dataset is not included in this repository. Traditional machine learning experiments were conducted using Google Colab, while deep learning experiments were conducted using Kaggle Notebooks.

## Traditional Machine Learning

The original loan classification project implements three traditional machine learning classifiers:

- **Logistic Regression:** Establishes a linear classification baseline using balanced class weights.
- **Random Forest:** Constructs an ensemble of 300 decision trees using balanced subsample class weights.
- **XGBoost:** Implements gradient-boosted decision trees with positive-class weighting to address class imbalance.

Each classifier is evaluated using ROC-AUC, confusion matrices, accuracy, precision, recall, and F1-score.

The experimental results provide reference points for evaluating the subsequent TabNet implementation.

## Deep Learning Architecture — TabNet

The deep learning extension uses **TabNet**, introduced by Arık and Pfister (2021), an architecture designed specifically for learning from tabular data.

Unlike conventional feedforward neural networks, TabNet performs sequential, learned feature selection using attention masks.

Its principal components include:

- **Attentive Transformers:** Learn sparse feature-selection masks at each decision step.
- **Feature Transformers:** Process selected features through nonlinear transformations and Gated Linear Units.
- **Sequential Decision Steps:** Allow the model to construct representations across multiple feature-selection stages.
- **Decision Aggregation:** Combines information from the decision steps to produce a final prediction.

The baseline implementation uses three decision steps with 16-dimensional attention and decision representations.

### Baseline Configuration

| Parameter               | Value     |
| ----------------------- | --------- |
| Decision Width          | 16        |
| Attention Width         | 16        |
| Decision Steps          | 3         |
| Relaxation Parameter    | 1.3       |
| Sparsity Coefficient    | 0.001     |
| Mask Function           | Sparsemax |
| Optimizer               | Adam      |
| Learning Rate           | 0.02      |
| Batch Size              | 1024      |
| Virtual Batch Size      | 128       |
| Maximum Epochs          | 50        |
| Early Stopping Patience | 10        |

## Experiments

The deep learning extension consists of the following experiments:

1. **Baseline TabNet:** Training and evaluation of the initial TabNet architecture.
2. **Feature Importance:** Investigation of the relative importance of encoded borrower and loan characteristics.
3. **Attention Visualization:** Examination of feature-selection masks generated across sequential decision steps.
4. **Hyperparameter Optimization:** Evaluation of three additional configurations varying architectural and optimization parameters.
5. **Model Evaluation:** Comparison of baseline TabNet, validation-selected TabNet, and the traditional machine learning classifiers.

## Experimental Results

The following table summarizes the recorded classification results from both notebooks.

| Model               |    ROC-AUC |   Accuracy |  Precision |     Recall |   F1-score |
| ------------------- | ---------: | ---------: | ---------: | ---------: | ---------: |
| Logistic Regression |     0.7049 |     0.6639 |     0.3168 |     0.6234 |     0.4201 |
| Random Forest       |     0.7116 | **0.6681** | **0.3205** |     0.6244 |     0.4236 |
| XGBoost             | **0.7164** |     0.6420 |     0.3099 |     0.6785 | **0.4254** |
| Baseline TabNet     |     0.7083 |     0.6331 |     0.3033 |     0.6771 |     0.4189 |
| Tuned TabNet        |     0.7077 |     0.6329 |     0.3035 | **0.6790** |     0.4195 |

Precision, recall, and F1-score refer specifically to the charged-off class.

### TabNet Hyperparameter Optimization

Three additional TabNet configurations were evaluated through randomized hyperparameter search, varying decision and attention widths, decision steps, learning rates, sparsity coefficients, and relaxation parameters.

| Metric                | Baseline TabNet | Tuned TabNet |
| --------------------- | --------------: | -----------: |
| ROC-AUC               |          0.7083 |       0.7077 |
| Average Precision     |          0.3672 |       0.3650 |
| Accuracy              |          0.6331 |       0.6329 |
| Charged-Off Precision |          0.3033 |       0.3035 |
| Charged-Off Recall    |          0.6771 |       0.6790 |
| Charged-Off F1-score  |          0.4189 |       0.4195 |

The validation-selected configuration achieves marginally higher charged-off recall and F1-score, but does not improve upon the baseline model's ROC-AUC or average precision.

### Feature Importance and Interpretability

The baseline TabNet model's global feature importance indicates a substantial concentration on interest rate and loan purpose.



Together, these two predictors account for approximately 90.84% of the model's reported global feature importance.

Sequential attention visualization further illustrates how the model selects different encoded features across its three decision steps.

The sampled attention masks exhibit increasingly concentrated feature selection, with the third decision step placing its selection weight on interest rate within the displayed observations.

These findings describe the learned behavior of the fitted model and should not be interpreted as evidence of causal relationships or the inherent irrelevance of other predictors.

### Principal Findings

- XGBoost achieves the highest recorded ROC-AUC and charged-off F1-score.
- Random Forest achieves the highest recorded accuracy and charged-off precision.
- Both TabNet configurations achieve competitive charged-off recall, with the tuned configuration recording the highest recall.
- The limited TabNet hyperparameter search does not improve predictive discrimination over the baseline configuration.
- TabNet provides an explicit feature-selection and attention-visualization mechanism, despite not outperforming the tree-based classifiers in ROC-AUC.

The traditional machine learning and deep learning implementations differ in training partitions, preprocessing details, and class-balancing strategies. Consequently, the results represent a comparison of the implemented workflows rather than a controlled benchmark isolating model architecture.

Further discussion and experimental limitations are documented in the accompanying technical report.

## Jupyter Notebooks

### [`loan_predictor_ml_model.ipynb`](notebooks/loan_predictor_ml_model.ipynb)

The original traditional machine learning implementation, developed as part of ACM DAS and executed using Google Colab.

The notebook contains dataset preprocessing, feature selection, traditional classifier training, class imbalance handling, classification metrics, and experimental results for Logistic Regression, Random Forest, and XGBoost.

### [`loan-predictor-dl-version.ipynb`](notebooks/loan-predictor-dl-version.ipynb)

The independent deep learning extension, developed and executed using Kaggle.

The notebook contains TabNet implementation and training, model evaluation, global feature importance, sequential attention visualization, randomized hyperparameter optimization, and model checkpointing.

Additional notebook documentation is available in the [notebooks directory](notebooks/README.md).

## Repository Structure

```text
.
├── notebooks/
│   ├── README.md
│   ├── loan_predictor_ml_model.ipynb
│   └── loan-predictor-dl-version.ipynb
├── report/
│   ├── main.tex
│   ├── main.pdf
│   ├── references.bib
│   └── figures/
│       ├── training_history.png
│       ├── grouped_importance.png
│       └── attention_masks.png
├── CITATION.cff
├── .gitignore
└── README.md
```

## Tools and Technologies

- Python
- PyTorch
- PyTorch TabNet
- scikit-learn
- XGBoost
- pandas and NumPy
- Matplotlib
- Google Colab
- Kaggle Notebooks
- LaTeX

## Reproducibility

Both Jupyter notebooks document the experimental configurations and associated classification results.

The traditional machine learning implementation was executed using Google Colab, while TabNet training was performed using Kaggle's GPU environment.

Trained TabNet checkpoints, the fitted preprocessing pipeline, hyperparameter search results, feature importance measurements, and associated experimental artifacts are preserved through Kaggle notebook outputs.

The original LendingClub dataset and saved model artifacts are not redistributed through this repository.

The technical report can be compiled from its LaTeX source using:

```bash
cd report
latexmk -pdf main.tex
```

## Citation

If you reference this project, its implementation, or its experimental findings, please cite the accompanying technical report:

Seneriches, C., IV. (2026). *Loan Default Prediction Using Traditional Machine Learning and TabNet*. Independent technical report.

- [Technical Report](report/main.pdf)
- [Citation Metadata](CITATION.cff)

Citation information is also available through GitHub's **Cite this repository** feature.

## Licensing

This project's source code is licensed under the MIT License.
See [LICENSE](LICENSE) for details.

Third-party datasets and dependencies remain subject to their
respective licensing terms.

### BibTeX

```bibtex
@misc{seneriches2026loan,
  author = {Seneriches, IV, Candido},
  title = {Loan Default Prediction Using Traditional Machine Learning and {TabNet}},
  year = {2026},
  month = nov,
  howpublished = {Independent technical report},
  url = {https://github.com/CandidoS391/Lending-Club-TabNet-Model/blob/main/report/main.pdf}
}
```

## Acknowledgments

The author acknowledges the original ACM Data Analytics Society project at the University of California, Riverside, and its contributors for establishing the traditional machine learning implementation upon which the independent deep learning extension was developed.

## References

1. Arık, S. Ö., & Pfister, T. (2021). *TabNet: Attentive Interpretable Tabular Learning*. Proceedings of the AAAI Conference on Artificial Intelligence, 35(8), 6679–6687. [arXiv:1908.07442](https://arxiv.org/abs/1908.07442).

2. Breiman, L. (2001). *Random Forests*. Machine Learning, 45, 5–32. [DOI](https://doi.org/10.1023/A:1010933404324).

3. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. [arXiv:1603.02754](https://arxiv.org/abs/1603.02754).

4. Martins, A. F. T., & Astudillo, R. F. (2016). *From Softmax to Sparsemax: A Sparse Model of Attention and Multi-Label Classification*. Proceedings of the 33rd International Conference on Machine Learning. [arXiv:1602.02068](https://arxiv.org/abs/1602.02068).

5. LendingClub Corporation. *Historical LendingClub Loan Data (2007–2018 Q4)*. [Public Dataset Distribution](https://www.kaggle.com/datasets/wordsforthewise/lending-club).

---

*Disclaimer: This project is intended for educational and technical exploration purposes. It is not a validated financial risk assessment system and is not intended for production lending decisions.*

