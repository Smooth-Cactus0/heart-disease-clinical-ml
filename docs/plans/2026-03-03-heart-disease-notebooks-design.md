# Heart Disease Prediction — Clinical ML Series
## Design Document
**Date:** 2026-03-03
**Goal:** Publish 4 upvote-worthy Kaggle notebooks to progress toward Expert/Master tier

---

## Series Overview

**Series title:** *Heart Disease Prediction — A Clinical ML Series*

**Persona:** An experienced ML practitioner reasoning through clinical data, teaching as they go. Decisions are justified with both ML reasoning and medical context.

**Target audience:** Intermediate Kagglers — assumes basic Python/pandas knowledge, explains the *why* behind every choice, skips syntax basics.

**Dataset:**
- `train.csv`: 630,000 rows × 15 columns
- `test.csv`: 270,000 rows × 14 columns
- Target: `Heart Disease` — binary (`Presence` / `Absence`)
- Features: Age, Sex, Chest pain type, BP, Cholesterol, FBS over 120, EKG results, Max HR, Exercise angina, ST depression, Slope of ST, Number of vessels fluro, Thallium

**Model stack:** XGBoost + LightGBM + CatBoost (gradient boosting focused)

**Didactic philosophy:** Show the pattern on one model, invite the reader to extend it. Each notebook ends with a "Try this yourself" prompt to encourage forks and comments.

---

## Notebook Series

| # | Title | Core Value |
|---|-------|------------|
| 1 | EDA — Understanding the Patient Data | Statistical + visual exploration with clinical context |
| 2 | Feature Engineering — Building Better Signals | Encoding, imputation, derived features from domain knowledge |
| 3 | Modeling — XGBoost, LightGBM & CatBoost | Three gradient boosters compared; explainability deep-dive on one |
| 4 | Ensemble & Calibration — Building a Screening Tool | Hyperparameter tuning, blending, probability calibration |

**Shared structure across all notebooks:**
- Opens with a short clinical framing paragraph
- Consistent section headers for cross-notebook navigation
- Ends with a "What's next / Try this yourself" section

---

## Notebook 1: EDA — Understanding the Patient Data

**Opening narrative:** "We've just received patient data from a clinical trial. Before we build anything, we need to understand what we're looking at — not just statistically, but medically."

### Sections

1. **Dataset at a Glance**
   - Shape, dtypes, `describe()`
   - Clinical glossary: what each feature means medically
   - e.g. Thallium: nuclear stress test (3=normal, 6=fixed defect, 7=reversible defect)

2. **Target Distribution**
   - Class balance check
   - Framing: "in a real screening program, what % of patients would we flag?"

3. **Missing Values Audit**
   - Heatmap + per-column counts
   - Clinical context: *why* clinical data goes missing (patient refused test, equipment unavailable)
   - Sets up imputation decisions in Notebook 2

4. **Univariate Analysis**
   - Distributions for all numeric features: histograms + KDE plots
   - Count plots for categoricals
   - Annotate with clinical reference ranges (e.g. cholesterol > 240 = high risk)
   - **Emphasis on variety:** use histograms, KDE, violin plots, boxplots, bar charts

5. **Bivariate Analysis**
   - Each feature vs. target
   - Violin plots + boxplots side-by-side for numeric features
   - Grouped bar charts for categoricals
   - Which features visually separate Presence/Absence most cleanly?

6. **Correlation Analysis**
   - Heatmap of all features
   - Flag multicollinear pairs relevant for Feature Engineering

7. **Key Findings Summary**
   - 5–6 bullet points written as a "report to the clinical team"

**Outro:** *"Now that we understand the data, in the next notebook we'll transform these raw clinical measurements into features a machine learning model can actually use."*

---

## Notebook 2: Feature Engineering — Building Better Signals

**Opening narrative:** "Raw clinical measurements are useful, but ML models often learn better from transformed and enriched signals. Here we turn domain knowledge into features."

### Sections

1. **Recap & Setup** — 3-line summary of EDA findings that drive decisions here

2. **Handling Missing Values**
   - Three strategies side-by-side: mean/median imputation, KNN imputation, flag-then-fill (`_was_missing` binary column)
   - Explain trade-offs; apply the best one
   - Visualize before/after distributions

3. **Encoding Categoricals**
   - Label encoding vs. one-hot encoding
   - Why tree models handle both, but consistent representation matters

4. **Outlier Treatment**
   - IQR capping on BP, Cholesterol, ST depression
   - Clinical justification: "a cholesterol of 600 is likely a data entry error"

5. **Derived Features**
   - Age-risk buckets (clinical thresholds)
   - BP × Cholesterol interaction term
   - Max HR as % of age-predicted maximum (220 - Age)
   - 2–3 additional clinically motivated features

6. **Feature Selection**
   - Mutual information scores
   - Correlation filter
   - Visualized as ranked bar chart

7. **Final Feature Set**
   - Clean summary table: original → engineered → selected

**Outro:** *"With our features ready, the next notebook puts them to work across three of the most powerful algorithms in tabular ML."*

---

## Notebook 3: Modeling — XGBoost, LightGBM & CatBoost

**Opening narrative:** "We have clean, well-engineered features. Now we train three gradient boosting models — the workhorses of modern tabular ML — and understand not just how well they predict, but why they make each prediction."

### Sections

1. **Cross-Validation Strategy**
   - Stratified k-fold (k=5)
   - Why stratified matters for medical data

2. **Baseline**
   - Majority-class predictor
   - Sets the floor — "what does improvement actually mean?"

3. **XGBoost** — train, CV score, brief explanation vs. vanilla gradient boosting

4. **LightGBM** — train, CV score, leaf-wise vs. level-wise growth, why it's faster on 630K rows

5. **CatBoost** — train, CV score, native categorical handling and why that matters for Chest Pain Type / Thallium

6. **Model Comparison Table**
   - Accuracy, F1, AUC, Precision, Recall across all three
   - Clinical interpretation: "recall matters more than precision in screening"

7. **Deep Explainability — XGBoost**
   - Confusion matrix
   - ROC curve
   - SHAP summary plot
   - SHAP waterfall for a single patient prediction

**Outro:** *"We've seen how each model performs and what XGBoost relies on to predict. Can you run the same SHAP analysis on LightGBM or CatBoost? Do they agree on which features matter most?"*

---

## Notebook 4: Ensemble & Calibration — Building a Screening Tool

**Opening narrative:** "Individual models are powerful, but a clinical screening tool needs two more things: the best possible performance from tuned models, and probabilities that actually mean something. If our model says '80% risk', a clinician needs to trust that number."

### Sections

1. **Why Calibration Matters**
   - Reliability diagram: raw model probabilities vs. actual outcomes
   - The "uncalibrated model" problem visualized — the hook that makes this notebook memorable

2. **Hyperparameter Tuning — LightGBM with Optuna**
   - 50-trial study
   - Optimization history plot
   - Key parameters explained: `num_leaves`, `learning_rate`, `min_child_samples`
   - **Outro nudge:** *"Try running this same study on XGBoost or CatBoost — do you get bigger gains?"*

3. **Rank Averaging Ensemble**
   - Combine all three trained models
   - Why rank averaging is more robust than simple probability averaging

4. **Stacking Ensemble**
   - Model predictions as meta-features
   - Logistic Regression meta-learner
   - Marginal gain over rank averaging

5. **Probability Calibration**
   - Platt scaling vs. isotonic regression on final ensemble
   - Reliability diagram before/after
   - Clinical framing: "a well-calibrated model is one a doctor can actually reason with"

6. **Final Submission**
   - Generate predictions
   - Full pipeline reflection

**Outro:** *"You now have a fully calibrated clinical screening pipeline. The natural next step is deploying this as an interactive tool — that's a project for another day."*

---

## Visualization Inventory (across all notebooks)

To ensure variety and teaching value:

| Chart type | Used in |
|------------|---------|
| Histogram + KDE | NB1 univariate |
| Violin plot | NB1 bivariate, NB3 |
| Boxplot | NB1 bivariate, NB2 outliers |
| Count/bar chart | NB1 categoricals |
| Heatmap | NB1 missing values, NB1 correlation |
| Pair plot | NB1 multivariate |
| Grouped bar (feature vs. target) | NB1 bivariate |
| Ranked bar (feature importance) | NB2, NB3 |
| ROC curve | NB3 |
| Confusion matrix | NB3 |
| SHAP summary plot | NB3 |
| SHAP waterfall | NB3 |
| Optuna history plot | NB4 |
| Reliability diagram | NB4 |
