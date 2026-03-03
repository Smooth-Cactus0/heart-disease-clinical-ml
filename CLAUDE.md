# CLAUDE.md — Heart Disease Prediction (Kaggle)

## Project Goal
Publish 4 comprehensive, beginner-friendly Kaggle notebooks on heart disease prediction to earn upvotes toward Expert/Master tier.

## Design Document
Full series design: `docs/plans/2026-03-03-heart-disease-notebooks-design.md`

---

## Series Structure

| Notebook | File | Status |
|----------|------|--------|
| 1 — EDA | `notebooks/nb1_eda.ipynb` | planned |
| 2 — Feature Engineering | `notebooks/nb2_feature_engineering.ipynb` | planned |
| 3 — Modeling | `notebooks/nb3_modeling.ipynb` | planned |
| 4 — Ensemble & Calibration | `notebooks/nb4_ensemble_calibration.ipynb` | planned |

---

## Dataset

| File | Rows | Columns |
|------|------|---------|
| `train.csv` | 630,000 | 15 (incl. target) |
| `test.csv` | 270,000 | 14 |

**Target:** `Heart Disease` — binary (`Presence` / `Absence`)

**Features:**
- Numeric: Age, BP, Cholesterol, Max HR, ST depression
- Categorical: Sex, Chest pain type, FBS over 120, EKG results, Exercise angina, Slope of ST, Number of vessels fluro, Thallium

---

## Writing Guidelines

### Persona
Expert ML practitioner who understands clinical context. Teaching while doing. Decisions are justified with both ML reasoning and medical domain knowledge.

### Audience
Intermediate Kagglers — assumes basic Python/pandas, explains the *why* behind every choice.

### Tone Rules
- Natural, human prose — not textbook-style
- Clinical framing for motivation ("why does this matter in a hospital?")
- Never explain `df.head()` — do explain why we check class balance in medical data
- Each notebook opens with a clinical framing paragraph
- Each notebook ends with a "Try this yourself" prompt

### Didactic Philosophy
- Show pattern on ONE model, invite reader to extend to others
- Leave explicit room for improvement as a "challenge" — this invites forks and comments
- Variety in visualizations: never use the same chart type twice in a row

---

## Model Stack
- **XGBoost** — baseline gradient booster, explainability showcase
- **LightGBM** — speed on large data, Optuna tuning in NB4
- **CatBoost** — native categorical handling

## Evaluation Metrics
- Primary: AUC-ROC
- Secondary: F1, Recall (recall prioritized — clinical framing: missed diagnosis > false alarm)
- NB4 adds: probability calibration (reliability diagrams)

---

## Key Clinical Context (reference for text cells)
- Cholesterol > 240 mg/dL = clinically high risk
- FBS > 120 mg/dL = elevated fasting blood sugar
- Max HR age-predicted maximum = 220 - Age
- Thallium stress test: 3=normal, 6=fixed defect, 7=reversible defect
- Chest pain type 4 = asymptomatic (counter-intuitively highest risk)
- ST depression > 2mm = significant ischemia indicator

---

## Common Commands

```bash
# Start Jupyter
jupyter notebook notebooks/

# Install dependencies
pip install xgboost lightgbm catboost shap optuna scikit-learn pandas numpy matplotlib seaborn plotly
```

---

## File Structure
```
heart_disease_pred/
├── CLAUDE.md
├── train.csv
├── test.csv
├── notebooks/
│   ├── nb1_eda.ipynb
│   ├── nb2_feature_engineering.ipynb
│   ├── nb3_modeling.ipynb
│   └── nb4_ensemble_calibration.ipynb
└── docs/
    └── plans/
        └── 2026-03-03-heart-disease-notebooks-design.md
```
