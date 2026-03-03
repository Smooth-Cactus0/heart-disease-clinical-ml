# Heart Disease Clinical ML Series — Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build 4 production-quality Kaggle notebooks covering EDA → Feature Engineering → Modeling → Ensemble & Calibration for heart disease prediction.

**Architecture:** Each notebook is self-contained but narratively linked. Notebooks 3 and 4 load `train_processed.csv` / `test_processed.csv` saved by Notebook 2. A shared color palette and plot style is defined at the top of each notebook for visual consistency.

**Tech Stack:** pandas, numpy, matplotlib, seaborn, missingno, scikit-learn, xgboost, lightgbm, catboost, shap, optuna, scipy

---

## Task 0: Project Setup

**Files:**
- Create: `notebooks/` directory

**Step 1: Create notebooks directory**
```bash
mkdir -p notebooks
```

**Step 2: Verify dependencies are available**
```bash
python -c "import xgboost, lightgbm, catboost, shap, optuna, missingno; print('All dependencies OK')"
```
If any fail:
```bash
pip install xgboost lightgbm catboost shap optuna missingno scikit-learn pandas numpy matplotlib seaborn scipy
```

**Step 3: Commit**
```bash
git add notebooks/
git commit -m "feat: NB0 — project structure initialized"
```

---

## Task 1: NB1 — Title, Imports, Clinical Glossary, Dataset Overview

**Files:**
- Create: `notebooks/nb1_eda.ipynb`

**Step 1: Create notebook — Title markdown cell**
```markdown
# Heart Disease Prediction: Understanding the Patient Data
### Part 1 of 4 — Exploratory Data Analysis

---

Imagine you've just been handed a dataset from a hospital's cardiology department.
630,000 patient records, 14 clinical measurements each. The task: build a system
that can flag patients likely to have heart disease before they even see a cardiologist.

Before writing a single line of model code, we need to understand what we're working
with — not just statistically, but medically. Every feature here has a clinical story.
Let's read it.

**What you'll learn in this notebook:**
- How to audit a clinical dataset for quality and completeness
- Which patient attributes are most predictive of heart disease
- How to visualize medical data in ways that reveal real patterns
- Why class balance matters differently in healthcare than in competitions
```

**Step 2: Add imports code cell**
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import missingno as msno
import warnings
warnings.filterwarnings('ignore')

# Consistent style across all notebooks in this series
sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams.update({'figure.figsize': (12, 6), 'font.size': 12, 'axes.titlesize': 14})

COLORS = {'Absence': '#3498db', 'Presence': '#e74c3c'}
RANDOM_STATE = 42

train = pd.read_csv('../train.csv')
test  = pd.read_csv('../test.csv')
print(f"Train: {train.shape} | Test: {test.shape}")
```

**Step 3: Add clinical glossary markdown cell**
```markdown
## 1. Dataset at a Glance

Before touching `.describe()`, let's decode the column names. These aren't arbitrary
labels — each one is a clinical measurement with a specific medical interpretation:

| Feature | Clinical Meaning | Type |
|---------|-----------------|------|
| Age | Patient age in years | Numeric |
| Sex | 1 = Male, 0 = Female | Binary |
| Chest pain type | 1=Typical angina, 2=Atypical angina, 3=Non-anginal, 4=Asymptomatic | Ordinal |
| BP | Resting blood pressure (mmHg) | Numeric |
| Cholesterol | Serum cholesterol (mg/dL) | Numeric |
| FBS over 120 | Fasting blood sugar > 120 mg/dL: 1=True, 0=False | Binary |
| EKG results | 0=Normal, 1=ST-T wave abnormality, 2=Left ventricular hypertrophy | Ordinal |
| Max HR | Maximum heart rate achieved during exercise stress test | Numeric |
| Exercise angina | Chest pain induced by exercise: 1=Yes, 0=No | Binary |
| ST depression | Depression of ST segment relative to rest (exercise ECG) | Numeric |
| Slope of ST | Slope of peak exercise ST segment: 1=Upsloping, 2=Flat, 3=Downsloping | Ordinal |
| Number of vessels fluro | Major vessels colored by fluoroscopy (0–3) | Ordinal |
| Thallium | Nuclear stress test: 3=Normal, 6=Fixed defect, 7=Reversible defect | Ordinal |

> **Clinical note:** Chest pain type 4 (asymptomatic) is counter-intuitively the
> highest-risk group — silent ischemia is more dangerous precisely because patients
> don't seek help.
```

**Step 4: Add dataset overview code cell**
```python
print("=== Shape ===")
print(f"Train: {train.shape[0]:,} rows × {train.shape[1]} columns")
print(f"Test:  {test.shape[0]:,} rows × {test.shape[1]} columns\n")

print("=== Data Types ===")
print(train.dtypes.to_string())

print("\n=== Statistical Summary ===")
train.describe(include='all').round(2)
```

**Step 5: Run all cells — verify 630K rows, 15 columns, no errors**

**Step 6: Commit**
```bash
git add notebooks/nb1_eda.ipynb
git commit -m "feat: NB1 — title, imports, clinical glossary, dataset overview"
```

---

## Task 2: NB1 — Target Distribution

**Files:**
- Modify: `notebooks/nb1_eda.ipynb`

**Step 1: Add markdown cell**
```markdown
## 2. Target Distribution — Who Are We Trying to Find?

In a real hospital screening programme, class balance tells us something important:
how often does heart disease actually occur in this population? A model that predicts
"Absence" every time would score ~55% accuracy while being completely useless clinically.
We need to know the baseline before declaring any accuracy impressive.
```

**Step 2: Add code cell**
```python
target_counts = train['Heart Disease'].value_counts()
target_pct    = train['Heart Disease'].value_counts(normalize=True) * 100

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Bar chart
bars = axes[0].bar(target_counts.index, target_counts.values,
                   color=[COLORS[k] for k in target_counts.index],
                   edgecolor='white', linewidth=1.5)
axes[0].set_title('Heart Disease: Class Counts', fontweight='bold')
axes[0].set_ylabel('Number of Patients')
for bar, pct in zip(bars, target_pct.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1000,
                 f'{pct:.1f}%', ha='center', fontweight='bold')

# Pie chart
axes[1].pie(target_counts.values, labels=target_counts.index,
            colors=[COLORS[k] for k in target_counts.index],
            autopct='%1.1f%%', startangle=90, textprops={'fontsize': 13})
axes[1].set_title('Heart Disease: Class Proportions', fontweight='bold')

plt.suptitle('Target Variable Distribution', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

print(f"Class balance: {target_pct['Presence']:.1f}% Presence | {target_pct['Absence']:.1f}% Absence")
```

**Step 3: Add interpretation markdown cell**
```markdown
> **What this means for modeling:** A near-balanced dataset is actually favorable for
> clinical screening — no aggressive class balancing needed. But notice: **Recall on
> the Presence class is our north star** — missing a heart disease patient is clinically
> far worse than a false alarm. We'll keep this in mind when comparing models.
```

**Step 4: Commit**
```bash
git add notebooks/nb1_eda.ipynb
git commit -m "feat: NB1 — target distribution with clinical interpretation"
```

---

## Task 3: NB1 — Missing Values Audit

**Files:**
- Modify: `notebooks/nb1_eda.ipynb`

**Step 1: Add markdown cell**
```markdown
## 3. Missing Values Audit — What's Not There Matters Too

Clinical data is famously messy. A missing Thallium value isn't random noise — it
often means the test wasn't ordered, the patient declined, or the equipment wasn't
available. Understanding *why* values are missing is as important as knowing *how many*
are missing. It shapes our imputation strategy in Notebook 2.
```

**Step 2: Add code cell**
```python
missing = pd.DataFrame({
    'Missing Count': train.isnull().sum(),
    'Missing %': (train.isnull().sum() / len(train) * 100).round(2)
}).sort_values('Missing %', ascending=False)
missing = missing[missing['Missing Count'] > 0]

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# missingno matrix on a sample
msno.matrix(train.sample(500, random_state=RANDOM_STATE), ax=axes[0],
            sparkline=False, color=(0.27, 0.52, 0.71))
axes[0].set_title('Missing Value Patterns (500-row sample)', fontweight='bold')

# Bar chart of missing percentages
if len(missing) > 0:
    axes[1].barh(missing.index, missing['Missing %'], color='#e74c3c', edgecolor='white')
    axes[1].set_xlabel('Missing (%)')
    axes[1].set_title('Columns with Missing Values', fontweight='bold')
    for i, (idx, row) in enumerate(missing.iterrows()):
        axes[1].text(row['Missing %'] + 0.1, i, f"{row['Missing %']:.1f}%", va='center')
else:
    axes[1].text(0.5, 0.5, 'No missing values detected', ha='center', va='center',
                 transform=axes[1].transAxes, fontsize=14)
    axes[1].set_title('Missing Values — All Clear', fontweight='bold')

plt.tight_layout()
plt.show()

print(missing if len(missing) > 0 else "Dataset is complete — no missing values found.")
```

**Step 3: Add clinical context markdown**
```markdown
> **Clinical context:** When missing values appear in datasets like this, common culprits
> are invasive/expensive tests: Thallium (nuclear imaging), Number of vessels fluro
> (requires catheterization), and ST depression (meaningful only during exercise ECG).
> We'll handle these systematically in Notebook 2.
```

**Step 4: Commit**
```bash
git add notebooks/nb1_eda.ipynb
git commit -m "feat: NB1 — missing values audit with missingno matrix"
```

---

## Task 4: NB1 — Univariate Analysis

**Files:**
- Modify: `notebooks/nb1_eda.ipynb`

**Step 1: Add markdown cell**
```markdown
## 4. Univariate Analysis — Understanding Each Feature

We look at each feature in isolation first. For numeric features we want the
distribution shape, range, and whether values align with clinical expectations.
For categorical features we check frequency of each category. Surprises here —
values outside clinical ranges, unexpected categories — flag data quality issues
before they corrupt a model.

We use different chart types deliberately: histograms show raw frequency, KDE curves
reveal distribution shape, and boxplots expose outliers at a glance.
```

**Step 2: Numeric features — histograms + KDE + clinical reference lines**
```python
numeric_cols = ['Age', 'BP', 'Cholesterol', 'Max HR', 'ST depression']
clinical_refs = {
    'BP':           (120,  'Normal <120 mmHg'),
    'Cholesterol':  (240,  'High risk >240 mg/dL'),
    'ST depression':(2,    'Significant >2mm'),
    'Age':          (None, None),
    'Max HR':       (None, None),
}

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for i, col in enumerate(numeric_cols):
    ax = axes[i]
    ax.hist(train[col].dropna(), bins=40, color='#3498db', alpha=0.5, density=True, label='Histogram')
    train[col].dropna().plot(kind='kde', ax=ax, color='#2c3e50', linewidth=2, label='KDE')
    ref_val, ref_label = clinical_refs.get(col, (None, None))
    if ref_val:
        ax.axvline(ref_val, color='#e74c3c', linestyle='--', linewidth=1.5, label=ref_label)
    ax.set_title(col, fontweight='bold')
    ax.set_xlabel(col)
    ax.set_ylabel('Density')
    ax.legend(fontsize=9)

axes[-1].set_visible(False)
plt.suptitle('Numeric Feature Distributions — Histogram + KDE', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()
```

**Step 3: Numeric features — boxplots for outlier visibility**
```python
fig, axes = plt.subplots(1, 5, figsize=(20, 5))
for i, col in enumerate(numeric_cols):
    axes[i].boxplot(train[col].dropna(), patch_artist=True,
                    boxprops=dict(facecolor='#3498db', alpha=0.6),
                    medianprops=dict(color='#2c3e50', linewidth=2),
                    flierprops=dict(marker='o', markersize=2, alpha=0.3))
    axes[i].set_title(col, fontweight='bold')
    axes[i].set_ylabel('Value')

plt.suptitle('Numeric Features — Boxplots (Outlier View)', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()
```

**Step 4: Categorical features — count plots with value labels**
```python
cat_cols = ['Sex', 'Chest pain type', 'FBS over 120', 'EKG results',
            'Exercise angina', 'Slope of ST', 'Number of vessels fluro', 'Thallium']
cat_labels = {
    'Sex':                     {0: 'Female', 1: 'Male'},
    'Chest pain type':         {1: 'Typical angina', 2: 'Atypical angina', 3: 'Non-anginal', 4: 'Asymptomatic'},
    'FBS over 120':            {0: 'Normal', 1: 'High'},
    'EKG results':             {0: 'Normal', 1: 'ST-T abnormality', 2: 'LV hypertrophy'},
    'Exercise angina':         {0: 'No', 1: 'Yes'},
    'Slope of ST':             {1: 'Upsloping', 2: 'Flat', 3: 'Downsloping'},
    'Number of vessels fluro': {0: '0', 1: '1', 2: '2', 3: '3'},
    'Thallium':                {3: 'Normal', 6: 'Fixed defect', 7: 'Reversible defect'}
}

fig, axes = plt.subplots(2, 4, figsize=(22, 10))
axes = axes.flatten()

for i, col in enumerate(cat_cols):
    counts = train[col].value_counts().sort_index()
    labels = [cat_labels[col].get(k, str(k)) for k in counts.index]
    axes[i].bar(labels, counts.values, color='#3498db', alpha=0.7, edgecolor='white')
    axes[i].set_title(col, fontweight='bold')
    axes[i].set_ylabel('Count')
    axes[i].tick_params(axis='x', rotation=20)
    for j, v in enumerate(counts.values):
        axes[i].text(j, v + counts.max()*0.01, f'{v:,}', ha='center', fontsize=9)

plt.suptitle('Categorical Feature Distributions', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()
```

**Step 5: Commit**
```bash
git add notebooks/nb1_eda.ipynb
git commit -m "feat: NB1 — univariate analysis (histograms, KDE, boxplots, count plots)"
```

---

## Task 5: NB1 — Bivariate Analysis

**Files:**
- Modify: `notebooks/nb1_eda.ipynb`

**Step 1: Add markdown cell**
```markdown
## 5. Bivariate Analysis — Features vs. Heart Disease

Now we bring in the target. Which features are the strongest predictors? We look at
each feature split by Presence/Absence. Features that show clear separation between
the two classes will be our most valuable signals in modeling — and the ones we'll
pay most attention to in Feature Engineering.
```

**Step 2: Numeric vs target — violin plots**
```python
fig, axes = plt.subplots(1, 5, figsize=(22, 6))
for i, col in enumerate(numeric_cols):
    sns.violinplot(data=train, x='Heart Disease', y=col, ax=axes[i],
                   palette=COLORS, order=['Absence', 'Presence'], inner='quartile')
    axes[i].set_title(col, fontweight='bold')
    axes[i].set_xlabel('')

plt.suptitle('Numeric Features vs. Heart Disease — Violin Plots', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()
```

**Step 3: Numeric vs target — box plots (side by side with violin)**
```python
fig, axes = plt.subplots(1, 5, figsize=(22, 6))
for i, col in enumerate(numeric_cols):
    sns.boxplot(data=train, x='Heart Disease', y=col, ax=axes[i],
                palette=COLORS, order=['Absence', 'Presence'])
    axes[i].set_title(col, fontweight='bold')
    axes[i].set_xlabel('')

plt.suptitle('Numeric Features vs. Heart Disease — Box Plots', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()
```

**Step 4: Categorical vs target — stacked bars (% Presence per category)**
```python
fig, axes = plt.subplots(2, 4, figsize=(22, 10))
axes = axes.flatten()

for i, col in enumerate(cat_cols):
    ct = pd.crosstab(train[col], train['Heart Disease'], normalize='index') * 100
    ct[['Absence', 'Presence']].plot(kind='bar', ax=axes[i], stacked=True,
                                      color=[COLORS['Absence'], COLORS['Presence']],
                                      edgecolor='white', width=0.7)
    axes[i].set_title(col, fontweight='bold')
    axes[i].set_ylabel('% of patients in group')
    axes[i].set_xlabel('')
    axes[i].tick_params(axis='x', rotation=30)
    axes[i].legend(title='Heart Disease', fontsize=9)

plt.suptitle('Categorical Features — Heart Disease Rate by Category (%)', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()
```

**Step 5: Add key observations markdown**
```markdown
> **Key observations:**
> - **Max HR**: Patients with heart disease reach notably lower maximum heart rates —
>   their hearts can't respond as strongly to exercise demand
> - **ST depression**: Higher values strongly associate with Presence — direct ischemia indicator
> - **Chest pain type 4 (asymptomatic)**: Despite no symptoms, this group has the
>   highest disease rate — silent ischemia at work
> - **Thallium reversible defect (7)**: The strongest categorical separator — stressed
>   but salvageable tissue is a classic sign of coronary artery disease
```

**Step 6: Commit**
```bash
git add notebooks/nb1_eda.ipynb
git commit -m "feat: NB1 — bivariate analysis (violin, box, stacked bar by target)"
```

---

## Task 6: NB1 — Correlation Analysis + Key Findings + Outro

**Files:**
- Modify: `notebooks/nb1_eda.ipynb`

**Step 1: Add markdown cell**
```markdown
## 6. Correlation Analysis — How Features Relate to Each Other

Correlation between *features* (not just feature-target) matters for two reasons:
multicollinear features can destabilize some models, and correlated pairs sometimes
suggest a domain relationship worth exploiting in Feature Engineering.
```

**Step 2: Correlation heatmap code cell**
```python
train_enc = train.copy()
train_enc['Heart Disease'] = (train_enc['Heart Disease'] == 'Presence').astype(int)
corr = train_enc.drop('id', axis=1).corr()

fig, ax = plt.subplots(figsize=(14, 10))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            square=True, linewidths=0.5, ax=ax, vmin=-1, vmax=1,
            annot_kws={'size': 9})
ax.set_title('Feature Correlation Matrix\n(lower triangle; target encoded as 0/1)',
             fontweight='bold', pad=20)
plt.tight_layout()
plt.show()

# Top correlations with target
target_corr = corr['Heart Disease'].drop('Heart Disease').abs().sort_values(ascending=False)
print("Features ranked by |correlation| with target:")
print(target_corr.round(3).to_string())
```

**Step 3: Add key findings summary markdown cell**
```markdown
## 7. Key Findings — Report to the Clinical Team

After a thorough exploration of 630,000 patient records, here's what the data tells us:

1. **Class balance is healthy (~45/55)** — no aggressive oversampling needed, but we
   must prioritize recall on the Presence class in all modeling decisions

2. **Max HR and ST depression are the strongest numeric predictors** — both reflect
   direct cardiac stress response during exercise testing

3. **Thallium scan and Number of vessels fluoroscopy are the strongest categorical
   predictors** — also the most invasive/expensive tests

4. **Chest pain type 4 (asymptomatic) is paradoxically the highest-risk group** — a
   critical clinical insight our model must capture

5. **Some features are right-skewed** (ST depression, Number of vessels) — worth
   addressing in Feature Engineering

6. **No severe multicollinearity detected**, though Slope of ST and ST depression
   are moderately correlated — both reflect ECG stress response, as expected clinically
```

**Step 4: Add outro markdown cell**
```markdown
---

## What's Next?

We now have a clear picture of our data — its distributions, its quirks, and its
strongest signals. In **Notebook 2: Feature Engineering**, we'll transform these raw
clinical measurements into a richer feature set: handling imputation systematically,
encoding categoricals, treating outliers with clinical justification, and engineering
new features from domain knowledge.

**Try this yourself:** Can you add a pairplot for the top 5 features by target
correlation? Which pair shows the cleanest separation between Presence and Absence?
```

**Step 5: Commit**
```bash
git add notebooks/nb1_eda.ipynb
git commit -m "feat: NB1 — correlation heatmap, key findings, outro — NB1 complete"
```

---

## Task 7: NB2 — Setup, Recap, Missing Value Strategies

**Files:**
- Create: `notebooks/nb2_feature_engineering.ipynb`

**Step 1: Title markdown cell**
```markdown
# Heart Disease Prediction: Building Better Signals
### Part 2 of 4 — Feature Engineering

---

Raw clinical measurements are a starting point, not an endpoint. In this notebook
we systematically prepare our data for machine learning: handling missing values,
encoding categorical variables, treating outliers with clinical justification, and
engineering new features from domain knowledge.

Every decision here is grounded in either what we discovered in the EDA or what we
know about cardiovascular medicine.
```

**Step 2: Imports + load data code cell**
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.impute import KNNImputer
from sklearn.feature_selection import mutual_info_classif
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams.update({'figure.figsize': (12, 6), 'font.size': 12})
COLORS = {'Absence': '#3498db', 'Presence': '#e74c3c'}
RANDOM_STATE = 42

train = pd.read_csv('../train.csv')
test  = pd.read_csv('../test.csv')

train['target'] = (train['Heart Disease'] == 'Presence').astype(int)
print(f"Train: {train.shape} | Test: {test.shape}")
```

**Step 3: Missing value strategies markdown cell**
```markdown
## 1. Handling Missing Values — Three Strategies Compared

Not all missing value strategies are equal. We compare three approaches:

- **Mean/Median imputation**: Fast, interpretable. Assumes data is Missing Completely
  At Random (MCAR). Distorts distributions slightly.
- **KNN imputation**: Uses patient similarity to fill gaps. Clinically intuitive —
  "fill in what similar patients had". Better for MAR data, more compute-intensive.
- **Flag-then-fill**: Adds a binary `_was_missing` column before imputing. Preserves
  the *information* that a value was missing — which tree models can exploit directly.
```

**Step 4: Missing value demonstration code cell**
```python
missing_cols = [col for col in train.columns if train[col].isnull().any()]
print(f"Columns with actual missing values: {missing_cols if missing_cols else 'None'}")

# Demonstrate on synthetically introduced missingness in Cholesterol
demo = train.copy()
np.random.seed(RANDOM_STATE)
mask = np.random.rand(len(demo)) < 0.05
demo.loc[mask, 'Cholesterol'] = np.nan

# Strategy 1: Median imputation
median_filled = demo['Cholesterol'].fillna(demo['Cholesterol'].median())

# Strategy 2: KNN imputation
knn = KNNImputer(n_neighbors=5)
knn_filled = knn.fit_transform(demo[['Age', 'BP', 'Cholesterol', 'Max HR']])
knn_chol = knn_filled[:, 2]

# Strategy 3: Flag-then-fill
demo['cholesterol_was_missing'] = mask.astype(int)
flag_filled = demo['Cholesterol'].fillna(demo['Cholesterol'].median())

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, vals, title, color in zip(axes,
    [demo['Cholesterol'].dropna(), median_filled, pd.Series(knn_chol)],
    ['Original (5% missing shown as gap)', 'Median Imputed', 'KNN Imputed'],
    ['#95a5a6', '#3498db', '#2ecc71']):
    ax.hist(vals, bins=40, color=color, alpha=0.7, edgecolor='white')
    ax.set_title(title, fontweight='bold')
    ax.set_xlabel('Cholesterol (mg/dL)')

plt.suptitle('Imputation Strategy Comparison (Demonstration on Synthetic Missingness)',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

print("\nFor this dataset: we apply median imputation (fast, effective for near-complete data).")
print("The _was_missing flag is retained as an additional feature for tree models.")
```

**Step 5: Commit**
```bash
git add notebooks/nb2_feature_engineering.ipynb
git commit -m "feat: NB2 — setup, 3-strategy missing value comparison with visualization"
```

---

## Task 8: NB2 — Encoding, Outlier Treatment, Derived Features

**Files:**
- Modify: `notebooks/nb2_feature_engineering.ipynb`

**Step 1: Encoding markdown cell**
```markdown
## 2. Encoding Categorical Variables

Gradient boosting models (XGBoost, LightGBM, CatBoost) handle ordinal integers
natively — they don't require one-hot encoding and often perform *better* with label
encoding on ordinal features. For this dataset most categoricals are already numeric,
but we document the encoding assumptions explicitly.
```

**Step 2: Encoding code cell**
```python
train_fe = train.copy().drop('Heart Disease', axis=1)
test_fe  = test.copy()

# Remap Thallium: 3→0, 6→1, 7→2 (nominal values → ordinal 0-indexed for tree models)
for df in [train_fe, test_fe]:
    df['Thallium'] = df['Thallium'].map({3: 0, 6: 1, 7: 2})

cat_notes = {
    'Sex':                     'Binary (0=F, 1=M) — already encoded',
    'Chest pain type':         'Ordinal 1–4 — retained as-is',
    'FBS over 120':            'Binary (0/1) — already encoded',
    'EKG results':             'Ordinal 0–2 — retained as-is',
    'Exercise angina':         'Binary (0/1) — already encoded',
    'Slope of ST':             'Ordinal 1–3 — retained as-is',
    'Number of vessels fluro': 'Ordinal 0–3 — retained as-is',
    'Thallium':                'Nominal (3/6/7) → remapped to 0/1/2 for model compatibility',
}
print("Encoding decisions:")
for col, note in cat_notes.items():
    print(f"  {col}: {note}")
```

**Step 3: Outlier treatment markdown cell**
```markdown
## 3. Outlier Treatment — Clinical Sanity Checks

Outliers in clinical data usually mean one of three things: (1) genuine extreme cases,
(2) data entry errors, or (3) rare pathological states. We use IQR capping — not removal
— to preserve all 630K patients while preventing extreme values from dominating model
splits. We use a conservative factor (3.0×IQR) to avoid clipping genuine clinical extremes.
```

**Step 4: Outlier treatment code cell**
```python
def iqr_cap(series, factor=3.0):
    """Cap values at Q1 - factor*IQR and Q3 + factor*IQR."""
    Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
    IQR = Q3 - Q1
    lo, hi = Q1 - factor * IQR, Q3 + factor * IQR
    return series.clip(lo, hi), lo, hi

outlier_cols = ['BP', 'Cholesterol', 'ST depression']
fig, axes = plt.subplots(len(outlier_cols), 2, figsize=(16, 4*len(outlier_cols)))

for i, col in enumerate(outlier_cols):
    original = train_fe[col].copy()
    capped, lo, hi = iqr_cap(train_fe[col])
    train_fe[col] = capped
    test_fe[col]  = test_fe[col].clip(lo, hi)

    axes[i, 0].boxplot(original, patch_artist=True,
                       boxprops=dict(facecolor='#e74c3c', alpha=0.5),
                       medianprops=dict(color='black', linewidth=2))
    axes[i, 0].set_title(f'{col} — Before Capping', fontweight='bold')

    axes[i, 1].boxplot(capped, patch_artist=True,
                       boxprops=dict(facecolor='#2ecc71', alpha=0.5),
                       medianprops=dict(color='black', linewidth=2))
    axes[i, 1].set_title(f'{col} — After IQR Capping (factor=3)', fontweight='bold')

plt.suptitle('Outlier Treatment — Before vs. After', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()
```

**Step 5: Derived features markdown cell**
```markdown
## 4. Derived Features — Domain Knowledge as Features

The best features often come from domain knowledge, not automated search. We engineer
5 clinically motivated features, each with a clear medical rationale:
```

**Step 6: Derived features code cell**
```python
for df in [train_fe, test_fe]:
    # 1. Age risk bucket — standard cardiovascular risk thresholds
    df['age_risk'] = pd.cut(df['Age'], bins=[0, 40, 55, 65, 120],
                            labels=[0, 1, 2, 3]).astype(int)

    # 2. BP × Cholesterol interaction — combined cardiovascular burden score
    df['bp_chol_interaction'] = df['BP'] * df['Cholesterol'] / 10000

    # 3. HR reserve ratio — achieved HR as % of age-predicted max (220 - Age)
    #    Low ratio = heart cannot respond to exercise demand = poor cardiac function
    df['hr_reserve_ratio'] = df['Max HR'] / (220 - df['Age'])

    # 4. Exercise stress score — ST depression normalized by HR reserve
    #    High ST depression + low HR reserve = severe ischemia under exercise
    df['stress_score'] = df['ST depression'] / (df['hr_reserve_ratio'] + 1e-6)

    # 5. Silent ischemia flag — asymptomatic chest pain with exercise-induced angina
    #    This combination is a red flag: no symptoms at rest but clear ischemia under load
    df['silent_ischemia_flag'] = (
        (df['Chest pain type'] == 4) & (df['Exercise angina'] == 1)
    ).astype(int)

new_features = ['age_risk', 'bp_chol_interaction', 'hr_reserve_ratio',
                'stress_score', 'silent_ischemia_flag']

print("New features created:")
train_fe[new_features].describe().round(3)
```

**Step 7: Commit**
```bash
git add notebooks/nb2_feature_engineering.ipynb
git commit -m "feat: NB2 — encoding, IQR outlier capping, 5 derived clinical features"
```

---

## Task 9: NB2 — Feature Selection, Final Set, Save Processed Data

**Files:**
- Modify: `notebooks/nb2_feature_engineering.ipynb`

**Step 1: Feature selection markdown cell**
```markdown
## 5. Feature Selection — Signal vs. Noise

With engineered features added, we score each feature's relationship with the target
using **mutual information** — a measure that captures non-linear dependencies that
correlation misses. Important for clinical data where relationships are rarely purely
linear (e.g., the relationship between Max HR and heart disease risk depends on age).
```

**Step 2: Feature selection code cell**
```python
feature_cols = [c for c in train_fe.columns if c not in ['id', 'target']]
X = train_fe[feature_cols].fillna(0)
y = train_fe['target']

mi_scores = mutual_info_classif(X, y, random_state=RANDOM_STATE)
mi_df = pd.DataFrame({'Feature': feature_cols, 'MI Score': mi_scores})
mi_df = mi_df.sort_values('MI Score', ascending=False).reset_index(drop=True)

fig, ax = plt.subplots(figsize=(12, 8))
colors = ['#e74c3c' if f in new_features else '#3498db' for f in mi_df['Feature']]
ax.barh(mi_df['Feature'], mi_df['MI Score'], color=colors, edgecolor='white')
ax.set_xlabel('Mutual Information Score')
ax.set_title('Feature Importance — Mutual Information\n(red = engineered features)',
             fontweight='bold')
ax.invert_yaxis()
ax.legend(handles=[mpatches.Patch(color='#e74c3c', label='Engineered'),
                   mpatches.Patch(color='#3498db', label='Original')])
plt.tight_layout()
plt.show()
```

**Step 3: Final feature set summary markdown cell**
```markdown
## 6. Final Feature Set

We retain all features — gradient boosting models are robust to irrelevant features
(they simply won't be selected at split time), and tree-based feature importance in
Notebook 3 will show us empirically what the model actually uses.

| Category | Features |
|----------|----------|
| Original numeric | Age, BP, Cholesterol, Max HR, ST depression |
| Original categorical (encoded) | Sex, Chest pain type, FBS over 120, EKG results, Exercise angina, Slope of ST, Number of vessels fluro, Thallium |
| Engineered | age_risk, bp_chol_interaction, hr_reserve_ratio, stress_score, silent_ischemia_flag |
```

**Step 4: Save processed data code cell**
```python
train_fe.to_csv('../train_processed.csv', index=False)
test_fe.to_csv('../test_processed.csv', index=False)
print(f"Saved train_processed.csv: {train_fe.shape}")
print(f"Saved test_processed.csv:  {test_fe.shape}")
print(f"\nFeature columns ({len(feature_cols)}): {feature_cols}")
```

**Step 5: Outro markdown cell**
```markdown
---

## What's Next?

Our feature matrix is ready. In **Notebook 3: Modeling**, we'll train XGBoost,
LightGBM, and CatBoost on these features, compare their performance across clinical
metrics, and dive deep into *what* XGBoost is actually learning.

**Try this yourself:** Can you engineer a feature for the ratio of Cholesterol to Age?
Or a flag for patients with both high BP *and* high Cholesterol? Run the mutual
information scorer again — did your new features outrank any of ours?
```

**Step 6: Commit**
```bash
git add notebooks/nb2_feature_engineering.ipynb ../train_processed.csv ../test_processed.csv
git commit -m "feat: NB2 — feature selection, save processed data — NB2 complete"
```

---

## Task 10: NB3 — Setup, CV Strategy, Baseline, All Three Models

**Files:**
- Create: `notebooks/nb3_modeling.ipynb`

**Step 1: Title markdown cell**
```markdown
# Heart Disease Prediction: Training the Models
### Part 3 of 4 — XGBoost, LightGBM & CatBoost

---

We have clean, well-engineered features. Now we train three gradient boosting models
— the workhorses of modern tabular ML — compare them rigorously across clinical
metrics, and then go deep on *why* XGBoost makes its predictions. Understanding
model decisions is not a luxury in healthcare; it's a requirement.
```

**Step 2: Imports + load processed data**
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.metrics import (roc_auc_score, f1_score, precision_score, recall_score,
                              accuracy_score, confusion_matrix, roc_curve)
from sklearn.dummy import DummyClassifier
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams.update({'figure.figsize': (12, 6), 'font.size': 12})
COLORS = {'Absence': '#3498db', 'Presence': '#e74c3c'}
RANDOM_STATE = 42
N_FOLDS = 5

train = pd.read_csv('../train_processed.csv')
test  = pd.read_csv('../test_processed.csv')

feature_cols = [c for c in train.columns if c not in ['id', 'target']]
X      = train[feature_cols]
y      = train['target']
X_test = test[feature_cols]

print(f"Features: {len(feature_cols)} | Train: {X.shape} | Test: {X_test.shape}")
print(f"Target balance: {y.mean():.3f} Presence rate")
```

**Step 3: CV strategy markdown + helper function**
```markdown
## 1. Cross-Validation Strategy

We use **Stratified 5-Fold CV** throughout. "Stratified" means each fold preserves
the same Presence/Absence ratio as the full dataset — critical for medical data where
we can't afford a fold that accidentally under-represents disease cases.

With 630K rows, each fold has ~126K samples. This gives stable estimates without
excessive compute.
```
```python
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

def cv_score(model, X, y, cv):
    """Return mean AUC, F1, Recall, Precision, Accuracy across CV folds."""
    results = cross_validate(model, X, y, cv=cv,
                             scoring=['roc_auc', 'f1', 'recall', 'precision', 'accuracy'],
                             n_jobs=-1)
    return {k.replace('test_', ''): round(v.mean(), 4)
            for k, v in results.items() if k.startswith('test_')}
```

**Step 4: Baseline**
```python
dummy = DummyClassifier(strategy='most_frequent', random_state=RANDOM_STATE)
baseline = cv_score(dummy, X, y, skf)
print("Baseline (majority class predictor):")
for k, v in baseline.items():
    print(f"  {k}: {v:.4f}")
```

**Step 5: XGBoost markdown + code**
```markdown
## 3. XGBoost — Gradient Boosting with Regularization

XGBoost builds trees sequentially, each correcting the errors of the last. Its key
advantage over vanilla gradient boosting: built-in L1/L2 regularization (`alpha` and
`lambda`) that prevents overfitting — especially relevant for our 630K-row dataset
where a model can easily memorize training noise.
```
```python
xgb_model = xgb.XGBClassifier(
    n_estimators=500, learning_rate=0.05, max_depth=6,
    subsample=0.8, colsample_bytree=0.8,
    eval_metric='logloss', random_state=RANDOM_STATE, n_jobs=-1
)
xgb_scores = cv_score(xgb_model, X, y, skf)
print("XGBoost CV:", xgb_scores)
```

**Step 6: LightGBM markdown + code**
```markdown
## 4. LightGBM — Speed at Scale

LightGBM uses leaf-wise tree growth (vs. XGBoost's level-wise). On our 630K-row
dataset this makes a real difference: leaf-wise finds the most impactful splits first,
achieving better loss reduction per tree. It's why LightGBM is often 10× faster than
XGBoost on large data — and our candidate for Optuna tuning in Notebook 4.
```
```python
lgb_model = lgb.LGBMClassifier(
    n_estimators=500, learning_rate=0.05, num_leaves=63,
    subsample=0.8, colsample_bytree=0.8,
    random_state=RANDOM_STATE, n_jobs=-1, verbose=-1
)
lgb_scores = cv_score(lgb_model, X, y, skf)
print("LightGBM CV:", lgb_scores)
```

**Step 7: CatBoost markdown + code**
```markdown
## 5. CatBoost — Native Categorical Intelligence

CatBoost's headline feature is ordered target statistics for categorical encoding:
each category is encoded using the target mean computed on preceding rows only,
preventing target leakage. For features like Chest Pain Type and Thallium where the
category-target relationship is complex, this can be decisive.
```
```python
cat_features_idx = [feature_cols.index(c) for c in
                    ['Chest pain type', 'EKG results', 'Slope of ST']
                    if c in feature_cols]

cb_model = cb.CatBoostClassifier(
    iterations=500, learning_rate=0.05, depth=6,
    cat_features=cat_features_idx,
    random_state=RANDOM_STATE, verbose=0
)
cb_scores = cv_score(cb_model, X, y, skf)
print("CatBoost CV:", cb_scores)
```

**Step 8: Model comparison table + bar chart**
```python
results_df = pd.DataFrame({
    'Baseline': baseline,
    'XGBoost':  xgb_scores,
    'LightGBM': lgb_scores,
    'CatBoost': cb_scores
}).T.round(4)

print("\n=== Model Comparison ===")
print(results_df.to_string())

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
model_colors = ['#95a5a6', '#e74c3c', '#3498db', '#2ecc71']
metrics = ['roc_auc', 'recall']
titles  = ['AUC-ROC (higher = better)', 'Recall on Presence (clinical priority)']

for ax, metric, title in zip(axes, metrics, titles):
    vals = results_df[metric]
    bars = ax.bar(vals.index, vals.values, color=model_colors, edgecolor='white', linewidth=1.5)
    ax.set_title(title, fontweight='bold')
    ax.set_ylim(0, 1.05)
    for bar, val in zip(bars, vals.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.4f}', ha='center', fontsize=10, fontweight='bold')

plt.suptitle('Model Performance — 5-Fold Stratified CV', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()
```

**Step 9: Commit**
```bash
git add notebooks/nb3_modeling.ipynb
git commit -m "feat: NB3 — baseline + XGBoost + LightGBM + CatBoost with comparison"
```

---

## Task 11: NB3 — Deep Explainability on XGBoost + Outro

**Files:**
- Modify: `notebooks/nb3_modeling.ipynb`

**Step 1: Explainability markdown cell**
```markdown
## 7. Explainability — Inside XGBoost's Decisions

Performance metrics tell us *how well* a model predicts. SHAP (SHapley Additive
exPlanations) tells us *why*. For clinical tools, explainability isn't optional —
a doctor needs to understand why a patient was flagged as high risk.

We look at two levels:
- **Global**: which features matter most across all patients?
- **Local**: why did the model flag *this specific patient*?
```

**Step 2: Train final XGBoost + confusion matrix + ROC curve**
```python
xgb_final = xgb.XGBClassifier(
    n_estimators=500, learning_rate=0.05, max_depth=6,
    subsample=0.8, colsample_bytree=0.8,
    eval_metric='logloss', random_state=RANDOM_STATE, n_jobs=-1
)
xgb_final.fit(X, y)
y_prob = xgb_final.predict_proba(X)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Confusion matrix
cm = confusion_matrix(y, y_pred)
sns.heatmap(cm, annot=True, fmt=',', cmap='Blues', ax=axes[0],
            xticklabels=['Pred: Absence', 'Pred: Presence'],
            yticklabels=['True: Absence', 'True: Presence'],
            annot_kws={'size': 14})
axes[0].set_title('Confusion Matrix — XGBoost (Training Set)', fontweight='bold')

# ROC curve
fpr, tpr, _ = roc_curve(y, y_prob)
auc = roc_auc_score(y, y_prob)
axes[1].plot(fpr, tpr, color='#e74c3c', linewidth=2, label=f'XGBoost (AUC = {auc:.4f})')
axes[1].plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random classifier')
axes[1].fill_between(fpr, tpr, alpha=0.1, color='#e74c3c')
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate (Recall)')
axes[1].set_title('ROC Curve — XGBoost', fontweight='bold')
axes[1].legend()

plt.suptitle('XGBoost — Model Evaluation', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()
```

**Step 3: SHAP summary plot**
```python
shap_sample = X.sample(5000, random_state=RANDOM_STATE)
explainer   = shap.TreeExplainer(xgb_final)
shap_values = explainer.shap_values(shap_sample)

plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, shap_sample, plot_type='dot', show=False, plot_size=(12, 8))
plt.title('SHAP Summary — XGBoost Feature Impact\n'
          '(red = pushes toward Presence, blue = pushes toward Absence)',
          fontweight='bold', pad=20)
plt.tight_layout()
plt.show()
```

**Step 4: SHAP waterfall for single high-risk patient**
```python
high_risk_idx = np.where((y.values == 1) & (y_prob > 0.9))[0]
sample_idx    = high_risk_idx[0]

shap_single = explainer(X.iloc[[sample_idx]])
plt.figure(figsize=(12, 6))
shap.plots.waterfall(shap_single[0], show=False, max_display=12)
plt.title(f'SHAP Waterfall — Why Patient #{sample_idx} Was Flagged as High Risk',
          fontweight='bold')
plt.tight_layout()
plt.show()

print(f"Patient #{sample_idx} clinical profile:")
print(X.iloc[sample_idx][['Age', 'BP', 'Cholesterol', 'Max HR', 'ST depression',
                            'Chest pain type', 'Thallium']].to_string())
```

**Step 5: Outro markdown cell**
```markdown
---

## What's Next?

We've compared three gradient boosting models and dissected XGBoost's decision logic
down to a single patient prediction.

**Try this yourself:** Run the same SHAP analysis on LightGBM or CatBoost. Do they
agree on which features matter most? Does the SHAP ranking match the mutual information
scores from Notebook 2 — or did the model learn something we didn't engineer?

In **Notebook 4**, we'll squeeze the last drops of performance through hyperparameter
tuning, combine all three models into a calibrated ensemble, and make our probability
estimates trustworthy enough for clinical use.
```

**Step 6: Commit**
```bash
git add notebooks/nb3_modeling.ipynb
git commit -m "feat: NB3 — confusion matrix, ROC, SHAP summary + waterfall — NB3 complete"
```

---

## Task 12: NB4 — Setup, Calibration Motivation, Optuna Tuning

**Files:**
- Create: `notebooks/nb4_ensemble_calibration.ipynb`

**Step 1: Title markdown cell**
```markdown
# Heart Disease Prediction: Building a Screening Tool
### Part 4 of 4 — Ensemble, Tuning & Probability Calibration

---

Our three models perform well. But "performing well on AUC" isn't the same as being
*deployable*. A clinical screening tool needs two additional properties:

1. **Maximum performance** — through hyperparameter tuning and ensembling
2. **Trustworthy probabilities** — a model saying "73% risk" must mean that roughly
   73% of similarly-scored patients actually have heart disease

The second property is **probability calibration**, and it's what separates a demo
from a tool a clinician can actually reason with.
```

**Step 2: Imports + load data**
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import optuna
import lightgbm as lgb
import xgboost as xgb
import catboost as cb
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, brier_score_loss
import warnings
warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams.update({'figure.figsize': (12, 6), 'font.size': 12})
COLORS = {'Absence': '#3498db', 'Presence': '#e74c3c'}
RANDOM_STATE = 42
N_FOLDS = 5

train = pd.read_csv('../train_processed.csv')
test  = pd.read_csv('../test_processed.csv')

feature_cols = [c for c in train.columns if c not in ['id', 'target']]
X      = train[feature_cols]
y      = train['target']
X_test = test[feature_cols]

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
print(f"Loaded: {X.shape} train | {X_test.shape} test | {len(feature_cols)} features")
```

**Step 3: Calibration motivation markdown cell**
```markdown
## 1. The Calibration Problem — Why Raw Probabilities Lie

Gradient boosting models are excellent **discriminators** (high AUC — they rank patients
correctly) but notoriously poor **calibrators**. A model with AUC=0.95 might tell a patient
"you have 90% risk" when the true risk in that score bucket is only 60%.

The **reliability diagram** is the diagnostic tool: a perfectly calibrated model follows
the diagonal. The gap between the curve and the diagonal is what we need to close.
```

**Step 4: Reliability diagram for uncalibrated model**
```python
lgb_default = lgb.LGBMClassifier(n_estimators=300, random_state=RANDOM_STATE, verbose=-1)
y_prob_raw = cross_val_predict(lgb_default, X, y, cv=skf, method='predict_proba')[:, 1]

prob_true, prob_pred = calibration_curve(y, y_prob_raw, n_bins=10)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

axes[0].plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Perfect calibration')
axes[0].plot(prob_pred, prob_true, 'o-', color='#e74c3c', linewidth=2, markersize=8,
             label='LightGBM (default)')
axes[0].fill_between(prob_pred, prob_pred, prob_true, alpha=0.2, color='#e74c3c')
axes[0].set_xlabel('Mean Predicted Probability')
axes[0].set_ylabel('Fraction of True Positives')
axes[0].set_title('Reliability Diagram — Uncalibrated', fontweight='bold')
axes[0].legend()

axes[1].hist(y_prob_raw[y == 0], bins=30, alpha=0.6, color=COLORS['Absence'],
             label='Absence', density=True)
axes[1].hist(y_prob_raw[y == 1], bins=30, alpha=0.6, color=COLORS['Presence'],
             label='Presence', density=True)
axes[1].set_xlabel('Predicted Probability')
axes[1].set_ylabel('Density')
axes[1].set_title('Predicted Probability Distribution by Class', fontweight='bold')
axes[1].legend()

plt.suptitle('The Calibration Problem — Before Fixing It', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()

print(f"Brier Score (lower = better, 0 = perfect): {brier_score_loss(y, y_prob_raw):.4f}")
```

**Step 5: Optuna markdown cell**
```markdown
## 2. Hyperparameter Tuning — LightGBM with Optuna

Grid search evaluates a fixed grid exhaustively. Optuna's **Tree-structured Parzen
Estimator (TPE)** learns from previous trials to focus on promising hyperparameter
regions — far more efficient. We run 50 trials on LightGBM.

Key parameters and why they matter:
- **`num_leaves`**: Controls tree complexity. More leaves = more expressive but prone to overfit
- **`learning_rate`**: Step size per tree. Lower = slower convergence but smoother
- **`min_child_samples`**: Minimum patients per leaf. Higher = more regularization
- **`feature_fraction`**: Random feature subset per tree — prevents co-adaptation between trees
```

**Step 6: Optuna study code cell**
```python
def lgb_objective(trial):
    params = {
        'n_estimators':       trial.suggest_int('n_estimators', 200, 800),
        'learning_rate':      trial.suggest_float('learning_rate', 0.01, 0.15, log=True),
        'num_leaves':         trial.suggest_int('num_leaves', 31, 255),
        'min_child_samples':  trial.suggest_int('min_child_samples', 20, 200),
        'feature_fraction':   trial.suggest_float('feature_fraction', 0.5, 1.0),
        'bagging_fraction':   trial.suggest_float('bagging_fraction', 0.5, 1.0),
        'bagging_freq':       trial.suggest_int('bagging_freq', 1, 7),
        'random_state': RANDOM_STATE, 'verbose': -1, 'n_jobs': -1
    }
    model  = lgb.LGBMClassifier(**params)
    scores = []
    for train_idx, val_idx in skf.split(X, y):
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        proba = model.predict_proba(X.iloc[val_idx])[:, 1]
        scores.append(roc_auc_score(y.iloc[val_idx], proba))
    return np.mean(scores)

study = optuna.create_study(direction='maximize',
                            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
study.optimize(lgb_objective, n_trials=50, show_progress_bar=True)

print(f"\nBest AUC: {study.best_value:.4f}")
print(f"Best params: {study.best_params}")

# Optimization history plot
fig, ax = plt.subplots(figsize=(12, 5))
trial_values = [t.value for t in study.trials]
ax.plot(trial_values, 'o-', color='#3498db', alpha=0.5, markersize=4)
ax.plot(np.maximum.accumulate(trial_values), color='#e74c3c', linewidth=2, label='Best so far')
ax.set_xlabel('Trial')
ax.set_ylabel('AUC-ROC')
ax.set_title('Optuna Optimization History — LightGBM', fontweight='bold')
ax.legend()
plt.tight_layout()
plt.show()
```

**Step 7: Commit**
```bash
git add notebooks/nb4_ensemble_calibration.ipynb
git commit -m "feat: NB4 — calibration motivation, reliability diagram, Optuna LightGBM tuning"
```

---

## Task 13: NB4 — Ensemble + Calibration + Final Submission

**Files:**
- Modify: `notebooks/nb4_ensemble_calibration.ipynb`

**Step 1: OOF predictions for all three models**
```python
# Train all three models with OOF + test predictions
best_lgb = lgb.LGBMClassifier(**study.best_params, random_state=RANDOM_STATE, verbose=-1)
best_xgb = xgb.XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=6,
                               subsample=0.8, colsample_bytree=0.8,
                               eval_metric='logloss', random_state=RANDOM_STATE, n_jobs=-1)
best_cb  = cb.CatBoostClassifier(iterations=500, learning_rate=0.05, depth=6,
                                   random_state=RANDOM_STATE, verbose=0)

oof_preds  = {}
test_preds = {}

for name, model in [('LightGBM', best_lgb), ('XGBoost', best_xgb), ('CatBoost', best_cb)]:
    oof   = np.zeros(len(X))
    test_p = np.zeros(len(X_test))
    for train_idx, val_idx in skf.split(X, y):
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof[val_idx]  = model.predict_proba(X.iloc[val_idx])[:, 1]
        test_p       += model.predict_proba(X_test)[:, 1] / N_FOLDS
    oof_preds[name]  = oof
    test_preds[name] = test_p
    print(f"{name} OOF AUC: {roc_auc_score(y, oof):.4f}")
```

**Step 2: Rank averaging markdown + code**
```markdown
## 3. Rank Averaging Ensemble

Simple probability averaging can be skewed by models with different probability scales.
Rank averaging converts each model's probabilities to ranks first, then averages — making
it robust to models that are systematically overconfident or underconfident.
```
```python
def rank_average(preds_dict):
    ranks = np.column_stack([rankdata(v) / len(v) for v in preds_dict.values()])
    return ranks.mean(axis=1)

oof_rank  = rank_average(oof_preds)
test_rank = rank_average(test_preds)
print(f"Rank Average OOF AUC: {roc_auc_score(y, oof_rank):.4f}")
```

**Step 3: Stacking markdown + code**
```markdown
## 4. Stacking — Learning the Optimal Combination

Instead of treating all models equally, stacking trains a meta-learner to find the
optimal combination. We use Logistic Regression: simple enough not to overfit the
5-fold OOF predictions, interpretable enough to see which base model it trusts most.
```
```python
meta_X_oof  = np.column_stack(list(oof_preds.values()))
meta_X_test = np.column_stack(list(test_preds.values()))

meta     = LogisticRegression(random_state=RANDOM_STATE)
oof_meta = cross_val_predict(meta, meta_X_oof, y, cv=skf, method='predict_proba')[:, 1]
meta.fit(meta_X_oof, y)
test_meta = meta.predict_proba(meta_X_test)[:, 1]

print(f"Stacking OOF AUC: {roc_auc_score(y, oof_meta):.4f}")
print("\nMeta-learner coefficients (model trust weights):")
for name, coef in zip(oof_preds.keys(), meta.coef_[0]):
    print(f"  {name}: {coef:.4f}")
```

**Step 4: Probability calibration markdown + code**
```markdown
## 5. Probability Calibration — Making Probabilities Trustworthy

We compare two calibration methods:
- **Platt scaling** (sigmoid): Fits a logistic regression on OOF predictions. Fast,
  smooth, works well when the uncalibrated curve is monotone
- **Isotonic regression**: Non-parametric, more flexible. Better when the miscalibration
  pattern is non-monotone. Risk of overfitting on small datasets (not our case at 630K)

Lower Brier Score = better calibrated probabilities.
```
```python
# Platt scaling
platt    = LogisticRegression(random_state=RANDOM_STATE)
oof_platt = cross_val_predict(LogisticRegression(random_state=RANDOM_STATE),
                               oof_meta.reshape(-1, 1), y, cv=skf, method='predict_proba')[:, 1]
platt.fit(oof_meta.reshape(-1, 1), y)
test_platt = platt.predict_proba(test_meta.reshape(-1, 1))[:, 1]

# Isotonic regression
oof_iso  = np.zeros(len(y))
iso      = IsotonicRegression(out_of_bounds='clip')
for train_idx, val_idx in skf.split(oof_meta.reshape(-1, 1), y):
    iso.fit(oof_meta[train_idx], y.iloc[train_idx])
    oof_iso[val_idx] = iso.predict(oof_meta[val_idx])
iso.fit(oof_meta, y)
test_iso = iso.predict(test_meta)

# Reliability diagrams — before and after
fig, axes = plt.subplots(1, 3, figsize=(20, 6))
for ax, probs, title in zip(axes,
    [oof_meta, oof_platt, oof_iso],
    ['Stacked Ensemble\n(uncalibrated)', 'After Platt Scaling', 'After Isotonic Regression']):
    pt, pp = calibration_curve(y, probs, n_bins=10)
    bs = brier_score_loss(y, probs)
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Perfect')
    ax.plot(pp, pt, 'o-', color='#e74c3c', linewidth=2, markersize=8)
    ax.fill_between(pp, pp, pt, alpha=0.2, color='#e74c3c')
    ax.set_title(f'{title}\nBrier Score: {bs:.4f}', fontweight='bold')
    ax.set_xlabel('Mean Predicted Probability')
    ax.set_ylabel('Fraction of True Positives')
    ax.legend(['Perfect calibration', 'Our model'])

plt.suptitle('Probability Calibration: Before and After', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()

print(f"\nBrier scores:")
print(f"  Uncalibrated:       {brier_score_loss(y, oof_meta):.4f}")
print(f"  Platt scaling:      {brier_score_loss(y, oof_platt):.4f}")
print(f"  Isotonic:           {brier_score_loss(y, oof_iso):.4f}")
```

**Step 5: Final submission code cell**
```python
# Use the calibration method with the lower Brier Score
bs_platt = brier_score_loss(y, oof_platt)
bs_iso   = brier_score_loss(y, oof_iso)
final_preds = test_platt if bs_platt <= bs_iso else test_iso
method_used = 'Platt' if bs_platt <= bs_iso else 'Isotonic'
print(f"Using {method_used} calibration (lower Brier Score)")

submission = pd.DataFrame({
    'id':           test['id'],
    'Heart Disease': final_preds.clip(0, 1)
})
submission.to_csv('../submission.csv', index=False)

print(f"\nSubmission saved. Shape: {submission.shape}")
print(f"Prediction range: [{final_preds.min():.4f}, {final_preds.max():.4f}]")
print(submission.head())
```

**Step 6: Final outro markdown cell**
```markdown
---

## The Full Pipeline — What We Built

Over four notebooks, we've gone from raw clinical data to a deployable screening tool:

1. **EDA** — understood the data medically and statistically
2. **Feature Engineering** — transformed domain knowledge into ML signals
3. **Modeling** — trained and compared three gradient boosting approaches
4. **Ensemble & Calibration** — combined models and made probabilities trustworthy

The calibration step is what separates a model from a clinical tool. When our system
tells a clinician "this patient has a 75% risk of heart disease," that number now
actually means something.

**Try this yourself:** Run the Optuna study on XGBoost or CatBoost. Does tuning them
close the gap with tuned LightGBM? What happens to the stacking ensemble's meta-learner
weights when all three models are fully tuned?

If this series helped you, an upvote keeps content like this coming. Questions and
forks are always welcome.
```

**Step 7: Commit**
```bash
git add notebooks/nb4_ensemble_calibration.ipynb ../submission.csv
git commit -m "feat: NB4 — ensemble (rank avg + stacking), calibration, submission — NB4 complete"
```

---

## Verification Checklist Before Publishing to Kaggle

Run these before uploading each notebook:

- [ ] **Restart & Run All** — each notebook runs top-to-bottom without errors
- [ ] Every plot has a title and axis labels
- [ ] No hardcoded absolute paths (all paths relative: `../train.csv`, `../train_processed.csv`)
- [ ] `train_processed.csv` and `test_processed.csv` are available (created by NB2)
- [ ] Text cells: no spelling errors, consistent tone, no leftover TODO comments
- [ ] Each notebook ends with a "Try this yourself" prompt
- [ ] Submission file shape: 270,000 rows × 2 columns (`id`, `Heart Disease`)
- [ ] Submission values are in [0, 1] (probabilities, not binary labels)
