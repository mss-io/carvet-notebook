# Mini Notebook Guide: Smog Rating (Second Output)

This guide builds a **separate, short notebook** that predicts `Smog rating` from the same 7 vehicle specs used in the main notebook. Each block is one notebook cell, in order: **Markdown cell** blocks go in Markdown cells, **Code cell** blocks go in Code cells.

All numbers come from running this code on our dataset. Your Colab output may differ slightly for the tree models (different scikit-learn version, like the Decision Tree in the main notebook). If a number differs, update the markdown to match **your** output.

Heading levels follow the main notebook: `> ##` title, `###` main steps, `####` sub-sections.

## Before you start: decisions this notebook makes

| Decision | Choice | Why |
|---|---|---|
| Rows used | Model years 2017 to 2026 only (9,128 rows) | Smog rating is missing for every vehicle before 2017 |
| Predictors | Same 7 specs as the main model | Same reasons: known before testing, no leakage |
| Model type | **Classification** (classes 1 to 8) | The rating is a score on a fixed scale, not a measurement. Users see "smog rating 5", not "4.87" |
| Split | 80/20, stratified on the rating | Ratings 2 and 8 are rare (under 2% each), so stratifying keeps them in both sets |
| Validation | Stratified 5-fold cross-validation | Same idea as the main notebook, but keeps every class in every fold |

Phase 1 said the project uses supervised regression. This notebook is a classification problem, so the intro cell says so openly.

---

## Title and intro

**Markdown cell**
````markdown
> ## Vehicle Smog Rating Prediction Model


---
### DATA 440 - Group 3 - Project Phase 2 (Second Output)
---

**Dataset**: Fuel Consumption Ratings, Natural Resources Canada ([Open Government Portal](https://open.canada.ca/data/en/dataset/98f1a129-f628-4ce4-b24d-6f16bf24dd64))

**Target Variable**: Smog rating (1 = worst, 10 = best)

**Problem Type**: Supervised Classification
````

**Markdown cell**
````markdown
**About this notebook:** Our main notebook predicts `Combined (L/100 km)`. This notebook adds a second output: the **smog rating**, which scores how much smog-forming pollution a vehicle produces. Fuel consumption and CO2 tell buyers about fuel cost and climate impact. The smog rating adds local air quality.

**Differences from the main model:**
- Smog ratings only exist for model years **2017 to 2026**, so this model uses a smaller part of the dataset.
- The rating is a whole number on a fixed scale (only 1 to 8 appear in our data), so we treat it as **classification**, not regression. In Phase 1 we described the project as regression. That still applies to the main fuel consumption model.
- We use the **same 7 predictors** as the main model, for the same reasons.
````

**Markdown cell**
````markdown
### Content
---

1.   Load and Prepare the Data
     1. Load Dataset
     2. Which Years Have a Smog Rating?
     3. Keep Rated Rows, Select Columns and Remove Duplicates
2.   Exploring Data (EDA)
     1. Distribution of Smog Ratings
     2. Smog Rating by Model Year
     3. Smog Rating by Fuel Type and Cylinders
     4. Engine Size by Smog Rating
3.   Correlation and Feature Importance
     1. Pearson Correlation Heatmap
     2. Feature Importance Heatmap
4.   Train/Test Split
5.   Pipeline and Stratified K-Fold Cross-Validation
     1. Preprocessing Pipeline
     2. Stratified K-Fold and the Metrics
     3. Which Ratings Does the Random Forest Confuse?
6.   Summary
````

**Markdown cell**
````markdown
#### Import Required Libraries
````

**Code cell**
```python
# Libraries for data handling (pandas, numpy) and charts (matplotlib, seaborn)
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

RANDOM_STATE = 42   # fixed seed so results are the same every run
```

---

## Step 1: Load and prepare the data

**Markdown cell**
````markdown
### 1. Load and Prepare the Data

#### 1.1. Load Dataset
We load the same four files as the main notebook.
````

**Code cell**
```python
# Load and merge the four internal combustion files (same as the main notebook)
storage_options = {'User-Agent': 'Mozilla/5.0'}
base = 'https://s3.mss.io/sait/data440/project/'

ice1_df = pd.read_csv(base + '1995-2014-ice.csv', storage_options=storage_options)
ice2_df = pd.read_csv(base + '2015-2024-ice.csv', storage_options=storage_options)
ice3_df = pd.read_csv(base + '2025-ice.csv', storage_options=storage_options, encoding='cp1252')
ice4_df = pd.read_csv(base + '2026-ice.csv', storage_options=storage_options)

df = pd.concat([ice1_df, ice2_df, ice3_df, ice4_df], ignore_index=True)
print('Shape:', df.shape)
```
Expected: `Shape: (29215, 15)`

**Markdown cell**
````markdown
#### 1.2. Which Years Have a Smog Rating?
````

**Code cell**
```python
# Count rated and missing smog ratings for each model year
rated = df.groupby('Model year')['Smog rating'].agg(Rated='count', Total='size')
rated['Missing'] = rated['Total'] - rated['Rated']
rated.loc[2013:]   # show the most recent years, where the change happens
```

**Markdown cell**
````markdown
**Observation:** Every vehicle from 1995 to 2016 is missing a smog rating, and every vehicle from 2017 to 2026 has one. So the missing values are not random: the rating simply did not exist in this dataset before 2017. Filling in 20,087 missing values would mean inventing most of the target, so instead we only use the 2017 to 2026 vehicles (9,128 rows).
````

**Markdown cell**
````markdown
#### 1.3. Keep Rated Rows, Select Columns and Remove Duplicates

We keep the same 7 predictors as the main model and the smog rating as the target. Fuel consumption, CO2 and CO2 rating are left out because they are test results that do not exist for an untested vehicle (same reason as the main model). `Model` is left out because it has too many values.

Dropping `Model` creates duplicate rows (same specs, same rating), which we remove so the same row cannot end up in both training and test.
````

**Code cell**
```python
# Keep only rated vehicles, the 7 specs and the target
features = ['Model year', 'Make', 'Vehicle class', 'Engine size (L)',
            'Cylinders', 'Transmission', 'Fuel type']
target = 'Smog rating'

smog_df = df.loc[df[target].notna(), features + [target]].copy()
print('Rated rows:', len(smog_df))

# Remove exact duplicates created by dropping 'Model'
before = len(smog_df)
smog_df = smog_df.drop_duplicates().reset_index(drop=True)
print(f'Rows before: {before:,} | after: {len(smog_df):,} | removed: {before - len(smog_df):,}')

# The rating was stored as a decimal (5.0) because of the missing values; make it a whole number
smog_df[target] = smog_df[target].astype(int)

# Same specs but different smog rating: the model cannot get these all right
conflicts = (smog_df.groupby(features)[target].nunique() > 1).sum()
print('Groups of identical specs with different ratings:', conflicts)
```
Expected: `Rated rows: 9128`, `Rows before: 9,128 | after: 5,124 | removed: 4,004`, conflicts `323`.

**Markdown cell**
````markdown
**Observation:** 4,004 rows were duplicates, leaving 5,124 rows. That is a lot more duplication than in the main notebook, because many models share the same specs and the same rating. In 323 cases, vehicles with identical specs have **different** smog ratings. This means the 7 specs do not hold all the information that decides the rating, so we should expect lower accuracy than the fuel consumption model.
````

---

## Step 2: EDA

**Markdown cell**
````markdown
### 2. Exploring Data (EDA)

#### 2.1. Distribution of Smog Ratings
````

**Code cell**
```python
# Bar chart of how many vehicles have each smog rating
counts = smog_df[target].value_counts().sort_index()
print((counts / len(smog_df) * 100).round(1).rename('Percent'))

plt.figure(figsize=(9, 5))
sns.countplot(data=smog_df, x=target, color='steelblue')
plt.title('Number of Vehicles per Smog Rating (2017 to 2026)')
plt.xlabel('Smog rating (1 = worst, 10 = best)')
plt.ylabel('Count')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()
```

**Markdown cell**
````markdown
**Observation:** Only ratings 1 to 8 appear. The classes are very unbalanced: rating 5 is the most common (28.0%), followed by 3 (21.3%), 6 (20.0%) and 7 (18.1%), while ratings 2 (1.6%) and 8 (1.5%) are rare. Because of this:
- **Accuracy alone can be misleading.** A model that always guesses 5 would already be right 28% of the time. We use this as a baseline.
- We **stratify** the split and the cross-validation folds, so the rare ratings appear in every set.
- We also report **macro F1**, which treats every rating as equally important (explained in Step 5).
````

**Markdown cell**
````markdown
#### 2.2. Smog Rating by Model Year
````

**Code cell**
```python
# Average smog rating for each model year
plt.figure(figsize=(9, 5))
sns.barplot(data=smog_df, x='Model year', y=target, color='seagreen', errorbar=None)
plt.title('Average Smog Rating by Model Year')
plt.ylabel('Mean smog rating')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()
```

**Markdown cell**
````markdown
**Observation:** 2017 has a much higher average (6.09) than 2018 (3.90). After 2018 the average rises slowly to 5.49 in 2024, then drops to about 4.9 in 2025 and 2026. A jump this sudden suggests the ratings may have been assigned differently starting in 2018, not that vehicles suddenly got dirtier. [TEAM INPUT NEEDED: check the NRCan dataset notes for a change in the smog rating method around 2018.] Either way, model year will matter for this model, and not in a straight line.
````

**Markdown cell**
````markdown
#### 2.3. Smog Rating by Fuel Type and Cylinders
````

**Code cell**
```python
# Average smog rating by fuel type (left) and by number of cylinders (right)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.barplot(data=smog_df, x='Fuel type', y=target, color='lightgreen', errorbar=None, ax=axes[0])
axes[0].set_title('Average Smog Rating by Fuel Type')
axes[0].set_ylabel('Mean smog rating')

sns.barplot(data=smog_df, x='Cylinders', y=target, color='skyblue', errorbar=None, ax=axes[1])
axes[1].set_title('Average Smog Rating by Cylinders')
axes[1].set_ylabel('Mean smog rating')

for ax in axes:
    ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

print(smog_df.groupby('Fuel type')[target].agg(['mean', 'count']).round(2))
print(smog_df.groupby('Cylinders')[target].agg(['mean', 'count']).round(2))
```

**Markdown cell**
````markdown
**Observation:**
- **Fuel type:** regular gasoline (X) has the best average rating (5.47). Premium gasoline (Z, 4.39) and E85 (E, 4.24) are lower, and diesel (D) is clearly the worst (2.77). This is the opposite of fuel consumption, where diesel was the most efficient: using less fuel does not mean less smog-forming pollution. Diesel and E85 only have about 100 rows each. There are no natural gas vehicles in 2017 to 2026.
- **Cylinders:** the rating generally gets worse as cylinders increase: 6.13 for 3 cylinders, 5.39 for 4, 4.73 for 6 and 3.55 for 8. Groups with very few rows (5, 10 and 16 cylinders, under 20 rows each) should be read with care.
````

**Markdown cell**
````markdown
#### 2.4. Engine Size by Smog Rating
````

**Code cell**
```python
# Box plot of engine size for each smog rating
plt.figure(figsize=(9, 5))
sns.boxplot(data=smog_df, x=target, y='Engine size (L)', color='skyblue')
plt.title('Engine Size by Smog Rating')
plt.xlabel('Smog rating (1 = worst, 10 = best)')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()
```

**Markdown cell**
````markdown
**Observation:** Vehicles with better smog ratings tend to have smaller engines. The median engine size is 3.8 L for rating 1 and 4.0 L for rating 2, compared with 2.0 L for ratings 7 and 8. The boxes overlap a lot, though, so engine size alone cannot separate the ratings.
````

---

## Step 3: Correlation and feature importance

**Markdown cell**
````markdown
### 3. Correlation and Feature Importance

#### 3.1. Pearson Correlation Heatmap

The Pearson correlation coefficient is explained in the main notebook (3.1). Here we use it on the 3 numeric predictors and the smog rating. The smog rating is an ordered score rather than a true measurement, so Pearson r gives a rough idea of the relationship, not an exact one.
````

**Code cell**
```python
# Pearson correlation between the numeric predictors and the smog rating
numeric_cols = ['Model year', 'Engine size (L)', 'Cylinders', target]
corr = smog_df[numeric_cols].corr(method='pearson')

plt.figure(figsize=(6, 5))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, square=True, linewidths=0.5)
plt.title('Pearson Correlation with Smog Rating')
plt.tight_layout()
plt.show()
```

**Markdown cell**
````markdown
**Observation:**

| Attribute | r with Smog rating | Meaning |
| :--- | :---: | :--- |
| Cylinders | -0.42 | Moderate: more cylinders, worse rating |
| Engine size (L) | -0.41 | Moderate: bigger engine, worse rating |
| Model year | +0.04 | No straight-line relationship |

These are much weaker than in the fuel consumption model (where engine size had r = +0.81), so smog rating is harder to predict from the specs. Model year shows almost no linear relationship, but 2.2 showed that it does matter: the pattern is a jump and then a slow rise, not a straight line, which Pearson cannot capture.
````

**Markdown cell**
````markdown
#### 3.2. Feature Importance Heatmap
````

**Code cell**
```python
# Feature importance with a Random Forest classifier, using the 7 predictors.
# This is for exploring the data only. The proper train/test split happens in Step 4.
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

fi_cat = ['Make', 'Vehicle class', 'Transmission', 'Fuel type']
fi_num = ['Model year', 'Engine size (L)', 'Cylinders']

# One-hot encode the text columns; numbers pass through unchanged (trees do not need scaling)
fi_pre = ColumnTransformer([
    ('num', 'passthrough', fi_num),
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), fi_cat)
])
fi_X_enc = fi_pre.fit_transform(smog_df[features])
fi_names = fi_pre.get_feature_names_out()

fi_rf = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=RANDOM_STATE, n_jobs=-1)
fi_rf.fit(fi_X_enc, smog_df[target])

# Add up the importance of all one-hot columns that belong to the same original feature
def parent_feature(name):
    if name.startswith('num__'):
        return name.replace('num__', '')
    for c in fi_cat:
        if name.startswith(f'cat__{c}_'):
            return c

importance = pd.Series(fi_rf.feature_importances_, index=fi_names)
importance = importance.groupby(parent_feature).sum().sort_values(ascending=False)

plt.figure(figsize=(6, 5))
sns.heatmap(importance.to_frame('Relative Importance'), annot=True, fmt='.3f', cmap='YlGnBu', linewidths=1.0)
plt.title('Feature Importance for Smog Rating')
plt.ylabel('Feature')
plt.tight_layout()
plt.show()
```

**Markdown cell**
````markdown
**Observation:**

| Feature | Importance |
| :--- | :---: |
| Model year | 0.307 |
| Make | 0.207 |
| Transmission | 0.133 |
| Engine size (L) | 0.116 |
| Vehicle class | 0.097 |
| Cylinders | 0.077 |
| Fuel type | 0.063 |

The ranking is very different from the fuel consumption model, where engine size dominated (0.590):
- **Model year is the most important feature** even though its Pearson r is only +0.04. This is a clear example of correlation vs importance: the tree can learn the 2017 jump and the later trend, which a straight line cannot.
- **Make is second.** Different manufacturers get quite different ratings for similar vehicles (for example, Bugatti averages 1.0 and Lamborghini 2.05, while MINI averages 6.2 and Volkswagen 6.02).
- Engine size and cylinders still help, but much less than for fuel consumption.
````

---

## Step 4: Train/test split

**Markdown cell**
````markdown
### 4. Train/Test Split

We use the same 80/20 split as the main notebook (the reasons are explained there in 5.4). The difference is **what we stratify on**. In the main notebook we cut the fuel consumption into 10 groups. Here the target already is a set of classes, so we stratify directly on the smog rating. This matters a lot: rating 8 only has 79 rows, so a random split could leave very few in the test set.
````

**Code cell**
```python
# Separate predictors and target, then split 80/20 keeping the same share of each rating
from sklearn.model_selection import train_test_split

X = smog_df[features]
y = smog_df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print(f'Training set: {len(X_train):,} rows | Test set: {len(X_test):,} rows')

# Compare the share of each rating in train and test
display(pd.DataFrame({
    'Train %': (y_train.value_counts(normalize=True).sort_index() * 100).round(1),
    'Test %' : (y_test.value_counts(normalize=True).sort_index() * 100).round(1),
    'Test rows': y_test.value_counts().sort_index()
}))

print('Categories in test but not in train:')
for col in ['Make', 'Vehicle class', 'Transmission', 'Fuel type']:
    unseen = set(X_test[col]) - set(X_train[col])
    print(f'  {col:15}: {sorted(unseen) if unseen else "none"}')
```

**Markdown cell**
````markdown
**Observation:** The split gives 4,099 training rows and 1,025 test rows. Each rating has almost exactly the same share in both sets (for example, rating 5 is 28.0% of training and 28.1% of test). The rare ratings are in the test set but in small numbers: 17 rows for rating 2 and 16 rows for rating 8, so test results for those two ratings will be less reliable. No category in the test set is missing from training.
````

---

## Step 5: Pipeline and stratified k-fold cross-validation

**Markdown cell**
````markdown
### 5. Pipeline and Stratified K-Fold Cross-Validation

#### 5.1. Preprocessing Pipeline

Same preprocessing as the main notebook: `MinMaxScaler` for the numeric columns and `OneHotEncoder(handle_unknown='ignore')` for the text columns, inside a `ColumnTransformer`. Later each model is put in a `Pipeline` with it, so the scaler and encoder only learn from training data (no data leakage).
````

**Code cell**
```python
# Preprocessing: scale numbers to 0-1, one-hot encode text. Fitted on TRAIN only.
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import Pipeline

num_features = ['Model year', 'Engine size (L)', 'Cylinders']
cat_features = ['Make', 'Vehicle class', 'Transmission', 'Fuel type']

preprocessor = ColumnTransformer(transformers=[
    ('num', MinMaxScaler(), num_features),
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features)
])

preprocessor.fit(X_train)   # demo fit on training data only
print('Train after preprocessing:', preprocessor.transform(X_train).shape)
print('Test after preprocessing :', preprocessor.transform(X_test).shape)
```
Expected: `(4099, 90)` and `(1025, 90)`.

**Markdown cell**
````markdown
#### 5.2. Stratified K-Fold and the Metrics

K-fold cross-validation works the same way as in the main notebook (5.6): the training set is split into 5 folds, and each fold is used once for validation. Here we use **`StratifiedKFold`**, which makes sure every fold has the same share of each rating. Without it, a fold could end up with almost no rating 2 or rating 8 vehicles.

Because this is classification, we use classification metrics:
- **Accuracy**: the share of vehicles given exactly the right rating.
- **Macro F1**: the F1 score (a balance of precision and recall) is calculated for each rating separately, then averaged, so every rating counts equally. A model that ignores the rare ratings gets a low macro F1, even if its accuracy looks fine.
- **Within ±1 accuracy**: the share of predictions that are the right rating or one step away. A rating is an ordered scale, so predicting 6 for a true 5 is a smaller mistake than predicting 1.

We compare 4 models:
- **Baseline**: always predicts the most common rating (5). Any useful model must beat this.
- **Logistic Regression**: simple linear classifier.
- **Decision Tree** and **Random Forest**: the classification versions of the trees used in the main notebook.
````

**Code cell**
```python
# Compare 4 models with stratified 5-fold cross-validation on the TRAINING set only
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

# Custom metric: prediction is correct or one rating away
def within_one(y_true, y_pred):
    return np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred)) <= 1)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

models = {
    'Baseline (most frequent)': DummyClassifier(strategy='most_frequent'),
    'Logistic Regression'     : LogisticRegression(max_iter=2000),
    'Decision Tree'           : DecisionTreeClassifier(random_state=RANDOM_STATE),
    'Random Forest'           : RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
}

scoring = {'accuracy': 'accuracy', 'f1_macro': 'f1_macro', 'within_one': make_scorer(within_one)}

results = []
for name, model in models.items():
    pipe = Pipeline(steps=[('preprocess', preprocessor), ('model', model)])   # re-fitted in every fold
    cv = cross_validate(pipe, X_train, y_train, cv=skf, scoring=scoring, return_train_score=True)
    results.append({
        'Model'             : name,
        'CV Accuracy (mean)': cv['test_accuracy'].mean(),
        'CV Accuracy (std)' : cv['test_accuracy'].std(),
        'CV Macro F1'       : cv['test_f1_macro'].mean(),
        'CV Within ±1'      : cv['test_within_one'].mean(),
        'Train Accuracy'    : cv['train_accuracy'].mean(),
    })

cv_results = pd.DataFrame(results).sort_values('CV Accuracy (mean)', ascending=False).round(3)
display(cv_results)
```

**Markdown cell**
````markdown
**Observation (stratified 5-fold cross-validation on the training set):**

| Model | CV Accuracy | CV Macro F1 | CV Within ±1 | Train Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| Random Forest | 0.748 (± 0.015) | 0.693 | 0.838 | 0.959 |
| Decision Tree | 0.693 (± 0.017) | 0.653 | 0.786 | 0.959 |
| Logistic Regression | 0.508 (± 0.024) | 0.423 | 0.714 | 0.547 |
| Baseline (most frequent) | 0.280 (± 0.001) | 0.055 | 0.520 | 0.280 |

- All three real models beat the baseline (28.0%), so the specs do carry useful information about smog rating.
- **Random Forest is the best**: it gives the exact rating for about 75% of vehicles, and is within one step for about 84%.
- **Logistic Regression** is weak (50.8%). Its train and validation accuracy are close, so it is not overfitting, it is just too simple for patterns like the 2017 jump in model year.
- **Both tree models overfit**: 95.9% training accuracy against 69.3% and 74.8% in validation. Part of the gap comes from the 323 groups of identical specs with different ratings, which no model can fully learn.
- Overall this model is clearly weaker than the fuel consumption model (R² 0.955), which matches what the EDA and correlations showed.
````

**Markdown cell**
````markdown
#### 5.3. Which Ratings Does the Random Forest Confuse?

A confusion matrix shows, for each true rating, which rating the model predicted. We build it from cross-validation predictions on the training set, so the test set is still not used.
````

**Code cell**
```python
# Confusion matrix from cross-validated predictions (training set only)
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

rf_pipe = Pipeline(steps=[('preprocess', preprocessor),
                          ('model', RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1))])
y_pred_cv = cross_val_predict(rf_pipe, X_train, y_train, cv=skf)

print(classification_report(y_train, y_pred_cv, digits=2))

fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay.from_predictions(y_train, y_pred_cv, cmap='Blues', ax=ax, colorbar=False)
ax.set_title('Random Forest: True vs Predicted Smog Rating (CV)')
plt.tight_layout()
plt.show()
```

**Markdown cell**
````markdown
**Observation:** Most mistakes are between neighbouring ratings (for example, 3 predicted as 5, or 5 predicted as 6), which is why the within ±1 accuracy (84%) is much higher than exact accuracy (75%). Rating 1 is predicted very well (recall 0.90), because those vehicles stand out (large engines, passenger vans, high-performance makes). The rare ratings are the weakest: rating 2 has a recall of 0.57 and rating 8 only 0.37. With so few examples, the model often moves them to a more common neighbouring rating.
````

---

## Step 6: Summary

**Markdown cell**
````markdown
### 6. Summary

| Item | Result |
| :--- | :--- |
| Rows used | 5,124 (model years 2017 to 2026, 4,004 duplicates removed) |
| Predictors (X) | Same 7 specs as the main model |
| Target (y) | `Smog rating` (classes 1 to 8) |
| Problem type | Classification |
| Split | 80/20, stratified on the rating, `random_state=42` |
| Training / test set | 4,099 / 1,025 rows |
| Preprocessing | `MinMaxScaler` + `OneHotEncoder` in a `Pipeline`, fitted on training data only |
| Validation | Stratified 5-fold cross-validation |
| Leading model | Random Forest (CV accuracy 0.748, macro F1 0.693, within ±1 0.838) |

**Limitations:**
- Only 10 model years of data, and the ratings appear to shift between 2017 and 2018.
- Ratings 2 and 8 have very few examples, so they are predicted poorly.
- Identical specs sometimes have different ratings, so the 7 specs cannot explain everything.

**Next phase:** tune the Random Forest with cross-validation (for example, limiting tree depth to reduce overfitting, or using `class_weight='balanced'` to help the rare ratings), then test it once on the held-out test set. In the web app, this rating would be shown next to the predicted fuel consumption and CO2.
````

---

## Rubric links

This mini notebook covers the same Phase 2 items as the main notebook, for the second output: EDA with explanations (2.1 to 2.4), the Pearson heatmap and how each attribute relates to the target (3.1, 3.2), the train/test split (Step 4) and k-fold cross-validation used to compare models (Step 5). The definitions of Pearson r, k-fold and the 80/20 reasoning live in the main notebook, and this notebook refers back to them instead of repeating them.
