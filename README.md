# Heart Disease Clinical Prediction — 4-Notebook Kaggle Series

> *630,000 patient records. Four notebooks. One deployable screening tool.*

[![Kaggle](https://img.shields.io/badge/Kaggle-Notebooks-20BEFF?logo=kaggle)](https://www.kaggle.com/alexycactus)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-✓-orange)](https://xgboost.readthedocs.io)
[![LightGBM](https://img.shields.io/badge/LightGBM-✓-9b59b6)](https://lightgbm.readthedocs.io)
[![CatBoost](https://img.shields.io/badge/CatBoost-✓-2ecc71)](https://catboost.ai)

---

## The Series

| # | Notebook | Key topics |
|---|----------|------------|
| 1 | [Exploratory Data Analysis](https://www.kaggle.com/code/alexycactus/heart-disease-1-clinical-eda) | Clinical glossary, bivariate analysis, class balance, correlation |
| 2 | [Feature Engineering](https://www.kaggle.com/code/alexycactus/heart-disease-2-feature-engineering) | Imputation, derived clinical features, mutual information selection |
| 3 | [Modeling](https://www.kaggle.com/code/alexycactus/heart-disease-3-modeling-explainability) | 5-fold CV, model comparison, SHAP explainability |
| 4 | [Ensemble & Calibration](https://www.kaggle.com/code/alexycactus/heart-disease-4-ensemble-calibration) | Optuna tuning, rank averaging, stacking, probability calibration |

---

## Results

| Model | AUC-ROC |
|-------|---------|
| Baseline (DummyClassifier) | ~0.500 |
| XGBoost | 0.9552 |
| LightGBM | 0.9550 |
| CatBoost | 0.9552 |
| Stacked Ensemble | 0.9553 |

**Probability calibration (Brier score):** Uncalibrated 0.0832 → Isotonic regression 0.0814

### What makes this series different
- **Clinical framing throughout** — every feature and metric explained in hospital terms
- **Recall-first evaluation** — in medical screening, a missed diagnosis costs more than a false alarm
- **SHAP at two levels** — global feature importance and individual patient waterfall plots
- **Probability calibration** — model outputs treated as actual risk scores, not just rankings
- **5 engineered clinical features** — including age-normalised max HR, Framingham-style risk proxy, and rate-pressure product

---

## Tech Stack

| Layer | Tools |
|-------|-------|
| Data & Features | pandas, numpy, scikit-learn |
| Models | XGBoost, LightGBM, CatBoost |
| Explainability | SHAP |
| Tuning | Optuna (TPE sampler) |
| Calibration | sklearn CalibratedClassifierCV |
| Visualisation | matplotlib, seaborn, plotly |

## Dataset

630,000 patient records (train) + 270,000 (test) from the
[Heart Devices dataset](https://www.kaggle.com/datasets/algozee/heart-decices/data) on Kaggle.
Features include vitals, lab results, and stress-test findings.

**No download needed** — open any notebook on Kaggle and run it directly.

---

## About

Built by **Alexy Louis** as part of a Kaggle notebook series exploring clinical ML end-to-end.

[Kaggle](https://www.kaggle.com/alexycactus) · [GitHub](https://github.com/Smooth-Cactus0)
