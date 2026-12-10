# readmission-risk-model
This project explores hospital readmission prediction using both real-world and synthetic (generative) healthcare data. The goal is to evaluate the effectiveness and reliability of machine learning models trained on synthetic datasets compared to those trained on actual clinical records.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sadia-Sultana-Tithi/readmission-risk-model/blob/main/prediction.ipynb)

## Contents
- `diabetic_data.csv`: *Diabetes 130-US Hospitals (1999–2008)* dataset (UCI), 101,766 encounters
- `prediction.ipynb`: the full analysis, with outputs:
  1. Cleaning: one encounter per patient; target = readmitted within 30 days
  2. Synthetic data from **Gaussian Copula**, **CTGAN** and **TVAE** (SDV), fitted on the training split only
  3. **Fidelity**: SDMetrics quality report, distributions, correlations, real-vs-synthetic detectability
  4. **Privacy**: distance to closest record (DCR)
  5. **Utility**: Train-Synthetic-Test-Real with logistic regression, random forest and XGBoost
  6. **Reliability**: bootstrap CIs, calibration, subgroup performance, feature-importance agreement
  7. **Augmentation**: real + synthetic

## Key results (XGBoost, real held-out test set)
| Training data | ROC-AUC | PR-AUC | Recall @ top 10% |
|---|---|---|---|
| Real | 0.657 | 0.185 | 25.1% |
| Gaussian Copula | 0.568 | 0.116 | 15.3% |
| CTGAN | 0.564 | 0.114 | 14.7% |
| TVAE | 0.546 | 0.101 | 12.4% |
| Real + CTGAN | 0.642 | 0.169 | 23.2% |

The synthetic data looks realistic on standard fidelity scores, but it loses most of the weak multivariate signal that predicts readmission. Models trained on it lose about 0.09–0.11 AUC, and their explanations differ from those of the real-data model.

## Run it
Open the notebook in Colab with the badge above and choose *Runtime → Run all*. The data loads from this repo. A CPU runtime takes about 35 minutes (mostly CTGAN); a GPU runtime is faster.
