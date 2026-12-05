# Notebook Guide: Align CarVet.ipynb with the Phase 4 Instructions

This guide finishes **Phase 4 (Model Evaluation and Hyperparameter Tuning)** in the main notebook, `CarVet.ipynb`. It builds on the commit `Phase 4: add MSLE, MedAE metrics and residual plot`, which added MSLE and MedAE to the metric tables and a residual plot in 8.2. This guide fills the gaps that are left, fixes the run environment and tidies the headings.

Each block is one notebook cell: **Markdown cell** blocks go in Markdown cells, **Code cell** blocks go in Code cells. A change names a cell by the text it starts with. "Replace the cell" means: select that cell, delete all of its text and paste the new block. "Insert before/after" means: add a new cell at that place.

Heading levels follow the main notebook: `###` main steps, `####` sub-sections, `#####` sub-sub-sections.

**Before you edit:** close `CarVet.ipynb` in every other Jupyter tab or window. If an open tab saves later, it writes its older copy over your changes.

## What Phase 4 asks for, and where the notebook stands

Our model is a **regression** model, so the regression list applies.

| Phase 4 requirement | Before this guide | After this guide |
| :--- | :--- | :--- |
| RMSE, MAE, MSLE and MedAE for all models | Done in 5.7 and 6.3 (all models), 7.4, 8.1 and 8.3 | MSLE shown with 4 decimals, so the models can be told apart (part 2) |
| Explain what each metric indicates | A short table in 5.7 | Full explanation in 5.7, and each Observation reads the metrics (parts 2 to 5) |
| Predicted vs actual plot | Only for the final XGBoost (8.2.1) | Also for every algorithm in the new 6.4 (part 3) |
| Residuals vs predicted plot | Only for the final XGBoost (8.2.2) | Also for every algorithm in the new 6.4 (part 3) |
| Tune the algorithm with the lowest MAE | Done (XGBoost), but the notebook never says it was chosen by MAE | 6.3 states the choice, 7.2 and 7.3 show the CV MAE (parts 3 and 4) |
| Every code cell has an explanation | The 2 plot cells in 8.2 have only a heading and a code comment | A Markdown cell before each of them (part 5) |

## Problem: the Phase 4 run was not done in the dev container

The saved outputs come from the **Anaconda `base` kernel on macOS** (scikit-learn 1.9.0, XGBoost 3.4.0, pandas 3.0.3), not from the locked environment (scikit-learn 1.9.1, XGBoost 3.4.1, pandas 3.1.1). This had 4 effects:

1. Many numbers changed slightly from 5.7 on (for example the Decision Tree CV RMSE is 0.798 instead of 0.805, and the test RMSE is 0.634 instead of 0.631).
2. **The 9.5 equivalence check printed `False`** and used the fallback, but the 9.5 Observation still says `True`.
3. The `DATA440_METRICS` reference numbers in the 9.5 code were changed to this run's numbers, so the metric check "passed" against itself. These numbers must stay the ones we submitted in DATA440.
4. `outputs/carvet_fuel_v1.json` now describes the macOS run (`allclose: false`, the wrong library versions and metrics), while the model file it points to is the DATA440 file.

**Fix:** follow this guide in the **dev container** (`README.md`, Option 3) and pick the project kernel (`.venv`, Python 3.14), not `base`. We ran the guide there: every existing number came back to the DATA440 values, 9.5 printed `True`, and the model file kept the DATA440 SHA-256. All numbers in this guide come from that run. If your 5.7 table does not show **0.805** for the Decision Tree, you are not in the dev container.

## Before you start: decisions this guide makes

| Decision | Choice | Why |
| :--- | :--- | :--- |
| Which models are "all three models" | The 3 models from 5.7 (Linear Regression, Decision Tree, Random Forest) plus XGBoost from 6.3 | Phase 3 compared 3 models. XGBoost is the final model, so it must be in every comparison |
| Plots for every model | Out-of-fold predictions on the training set (`cross_val_predict`, the same 5 folds as 5.7) | The test set is used only once (8.1). Out-of-fold predictions come from a model that did not see the vehicle, so the plots are honest without touching the test set |
| MSLE decimals | 4 decimals (all other metrics keep 3) | With 3 decimals every model shows 0.002 to 0.007 and the tuned models look tied |
| Metric used to choose the model | RMSE stays the main metric (`refit='RMSE'`). MAE is shown next to it and agrees | Phase 4 asks to tune the algorithm with the lowest MAE. XGBoost has both the lowest RMSE and the lowest MAE, so nothing changes |
| DATA440 reference numbers in 9.5 | Put back the submitted numbers | The check must compare against what we submitted, not against itself |

**Run time:** the new 6.4 cell trains 20 models (4 algorithms, 5 folds), about as long as 6.3. The whole notebook takes about 10 minutes in the dev container.

---

## Part 1: Top of the notebook

**1.** In the first cell (it starts with `> ## Vehicle Fuel Consumption Prediction Model`), add this block at the end, after `The 7 predictors from Phase 1 stay the same.`:

````markdown


**Phase 4 requirements and where they are answered:**

| Requirement | Answered in |
| :--- | :--- |
| RMSE, MAE, MSLE and MedAE for every model, and what each one indicates | 5.7 (what each metric means), 5.7 and 6.3 (all models), 7.4, 8.1 and 8.3 (tuned models) |
| Predicted vs actual plot | 6.4 (every model), 8.2.1 (final model, test set) |
| Residuals vs predicted plot | 6.4 (every model), 8.2.2 (final model, test set) |
| Hyperparameter tuning on the algorithm with the lowest MAE | 6.3 (choice), 7.2 to 7.4 (tuning) |
````

**2.** Replace the Table of Contents list (the cell after `### Table of Contents`, it starts with `---`) with:

**Markdown cell**
````markdown
---

1.   Initial Data Exploration
     1. Load dataset
     2. Dataset shape
     3. Data types
     4. Descriptive statistics
     5. Central tendency and skewness analysis
     6. Missing values
     7. Duplicate rows
     8. Unique values
     9. Observation
2.   Exploring Data (EDA)
     1. Univariate
         1. Count plots for categorical features
         2. Box plots for Combined (L/100 km), engine size and cylinders
         3. Histograms for Combined (L/100 km) and engine size
         4. Observation
     2. Bivariate
         1. Engine size vs Combined (L/100 km)
         2. Cylinders vs Combined (L/100 km)
         3. Fuel type vs Combined (L/100 km)
     3. Multivariate
         1. Combined fuel consumption vs CO2 by fuel type
         2. Fuel consumption by vehicle class and fuel type
         3. Fuel consumption by model year and engine size
3.   Correlation and Feature Importance
     1. What is the Pearson correlation coefficient? (Q6a)
     2. Pearson correlation heatmap
     3. How each numeric attribute relates to Combined (L/100 km)
     4. Feature importance heatmap (Q6b)
     5. How each attribute is important for predicting the target (Q6b)
4.   Data Wrangling and Feature Preprocessing
     1. Drop leakage, redundant and unusable columns
     2. Missing values, duplicates and inconsistent values
     3. Separate the target (y) from the predictors (X)
     4. One-hot encoding
     5. Scaling
     6. Before / after summary
5.   Train/Test Split and K-Fold Cross-Validation
     1. Separate the predictors (X) and the target (y)
     2. Split into training (80%) and test (20%) sets
     3. Check that the split is fair
     4. Why train on 70–80% and test on 20–30%? (Q6d)
     5. Preprocessing pipeline (fitted on training data only)
     6. What is k-fold cross-validation? (Q6c)
     7. Using cross-validation to compare models
     8. Step 5 summary
6.   The Algorithms and XGBoost
     1. How each algorithm works
     2. Default hyperparameters
     3. Add XGBoost to the comparison
     4. Predicted vs actual and residuals for every model
7.   Hyperparameter Tuning
     1. What is hyperparameter tuning?
     2. Tune the Random Forest (grid search)
     3. Tune XGBoost (random search)
     4. Compare the tuned models
8.   Final Test on the Test Set
     1. Test set scores
     2. Where the model makes mistakes
         1. Predicted vs Actual and error by fuel type
         2. Residuals vs Predicted
     3. Test on newer vehicles (time-based check)
9.   Save the Final Model
     1. Re-train on all the data
     2. Save the pipeline with joblib
     3. Load the file and test a prediction
     4. CO2 factors for the web app
     5. Check the re-run against DATA440
     6. Search dataset for the web app
     7. Golden test vehicles
     8. Model card
     9. File hashes (last export cell)
     10. Download the files
10.  Summary
````

---

## Part 2: Step 5, the metrics

**3.** Replace the Markdown cell under `#### 5.7. Using cross-validation to compare models` (it starts with `We put each model in the **same pipeline**`) with:

**Markdown cell**
````markdown
We put each model in the **same pipeline** and test it on the **same 5 folds**, so the comparison is fair.

Models:
- **Linear Regression**: simple baseline, assumes straight-line relationships.
- **Decision Tree**: can learn non-linear rules, but can overfit.
- **Random Forest**: many decision trees averaged together.

**Metrics.** We score every model with 5 regression metrics. For one vehicle, the **error** is the actual fuel consumption (y) minus the predicted one (ŷ). Each metric sums up the errors of all vehicles in a different way:

| Metric | How it is calculated | What it indicates | Unit | Better |
| :--- | :--- | :--- | :---: | :---: |
| **RMSE** (root mean squared error) | Square every error, take the mean, then the square root | The typical size of an error. Squaring makes large errors count much more, so RMSE goes up when a model sometimes misses badly | L/100 km | Lower |
| **MAE** (mean absolute error) | The mean of abs(y - ŷ) | The average size of an error. Every error counts in proportion to its size, so a few large misses affect MAE less than RMSE | L/100 km | Lower |
| **MSLE** (mean squared log error) | The mean of (log(1 + y) - log(1 + ŷ))² | The error **relative** to the size of the value: missing a 5 L/100 km car by 1 L/100 km counts more than missing a 20 L/100 km truck by 1. It punishes predicting too low slightly more than too high. Its square root is roughly the typical error in percent: √0.0025 = 0.05, about 5% | none (log scale) | Lower |
| **MedAE** (median absolute error) | The median of abs(y - ŷ) | The error of the **typical** vehicle: half of the vehicles have a smaller error. A few extreme vehicles do not change it | L/100 km | Lower |
| **R²** (coefficient of determination) | 1 - (sum of squared errors / sum of squared distances from the mean) | The share of the variation in fuel consumption the model explains. 1 is perfect, 0 is no better than predicting the average for every vehicle | none | Higher |

Reading the metrics together tells us more than each one alone:
- **RMSE much higher than MAE** means a few vehicles have large errors.
- **MAE much higher than MedAE** means most vehicles are predicted well and a minority pulls the average up.
- **MSLE** checks that the error is also small in percent, not only in L/100 km.

scikit-learn gives error scores as negative numbers (so that higher is always better), so we flip the sign. MSLE values are very small, so we show them with 4 decimals and all other metrics with 3. The test set is not used here.
````

**4.** In the 5.7 code cell (it starts with `# 5.7 Compare 3 models`), replace the last 2 lines:

```python
cv_results = pd.DataFrame(results).sort_values('CV RMSE (mean)').round(3)
display(cv_results)
```

with:

```python
def round_metrics(table):
    # 3 decimals for every column, but 4 for MSLE: its values are so small that 3 decimals hide the differences
    rounded = table.round(3)
    for col in table.columns:
        if 'MSLE' in col:
            rounded[col] = table[col].round(4)
    return rounded

cv_results = round_metrics(pd.DataFrame(results).sort_values('CV RMSE (mean)'))
display(cv_results)
```

`round_metrics` is used again in 6.3, 7.4, 8.1 and 8.3.

**5.** Replace the 5.7 Observation cell (it starts with `**Observation (5-fold cross-validation on the training set):**` and its table has 3 models) with:

**Markdown cell**
````markdown
**Observation (5-fold cross-validation on the training set):**

| Model | CV RMSE (L/100 km) | CV MAE (L/100 km) | CV MSLE | CV MedAE (L/100 km) | CV R² | Train R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest | 0.671 (± 0.010) | 0.459 | 0.0026 | 0.309 | 0.955 | 0.985 |
| Decision Tree | 0.805 (± 0.014) | 0.508 | 0.0037 | 0.300 | 0.935 | 0.988 |
| Linear Regression | 1.076 (± 0.013) | 0.806 | 0.0072 | 0.632 | 0.883 | 0.885 |

- **Random Forest** is the best on 4 of the 5 metrics: the lowest RMSE (0.671), MAE (0.459) and MSLE (0.0026), and the highest R² (0.955). It explains about 95.5% of the variation in fuel consumption, and its typical error is about 5% of the vehicle's consumption (√0.0026 ≈ 0.051).
- **Decision Tree** has the lowest MedAE (0.300), so its typical vehicle is predicted slightly better than with the Random Forest. But its RMSE (0.805) is much higher: a single tree gets most vehicles right and misses some badly. Its RMSE is 2.7 times its MedAE, against 2.2 for the Random Forest. It also overfits: training R² is 0.988 but validation R² is 0.935. The Random Forest has a smaller gap (0.985 vs 0.955), because it averages many trees.
- **Linear Regression** is the weakest on every metric. Even its typical error (MedAE 0.632) is about twice that of the tree models, and its relative error is about 8.5% (√0.0072). Its training and validation R² are almost the same, so it is not overfitting. It is just too simple for the patterns we saw in the EDA (for example, E85 vehicles using much more fuel for the same engine size).
- The standard deviations across folds are small (0.010 to 0.014 L/100 km), so the ranking is stable.

A single metric is not enough: MedAE alone would pick the Decision Tree, while RMSE, MAE, MSLE and R² all pick the Random Forest. Random Forest is the best of these 3 models. In Step 6 we explain how each algorithm works, list its default settings and add XGBoost to the comparison. Then in Step 7 we tune the algorithm with the lowest MAE. Because CO2 is fuel consumption times a fixed factor per fuel type, we can also calculate CO2 from the predicted fuel consumption (9.4).
````

---

## Part 3: Step 6, the choice of algorithm and plots for every model

**6.** In the 6.3 code cell (it starts with `# Add XGBoost to the comparison`), replace only this line, and keep the `display(cv_results_6)` line under it:

```python
cv_results_6 = pd.DataFrame(results_6).sort_values('CV RMSE (mean)').round(3)
```

with:

```python
cv_results_6 = round_metrics(pd.DataFrame(results_6).sort_values('CV RMSE (mean)'))
```

**7.** Replace the 6.3 Observation cell (it starts with `**Observation (5-fold cross-validation on the training set):**` and its table has 5 rows) with:

**Markdown cell**
````markdown
**Observation (5-fold cross-validation on the training set):**

| Model | CV RMSE (L/100 km) | CV MAE (L/100 km) | CV MSLE | CV MedAE (L/100 km) | CV R² | Train R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| XGBoost (500 trees, depth 8) | 0.629 (± 0.008) | 0.447 | 0.0023 | 0.326 | 0.960 | 0.978 |
| Random Forest | 0.671 (± 0.010) | 0.459 | 0.0026 | 0.309 | 0.955 | 0.985 |
| XGBoost (default) | 0.705 (± 0.010) | 0.524 | 0.0030 | 0.405 | 0.950 | 0.961 |
| Decision Tree | 0.805 (± 0.014) | 0.508 | 0.0037 | 0.300 | 0.935 | 0.988 |
| Linear Regression | 1.076 (± 0.013) | 0.806 | 0.0072 | 0.632 | 0.883 | 0.885 |

- **XGBoost with 500 trees is now the best model.** It has the lowest RMSE (0.629, about 6% lower than the Random Forest's 0.671), the lowest MAE (0.447), the lowest MSLE (0.0023) and the highest R² (0.960).
- **XGBoost with the default settings is worse than the Random Forest** (RMSE 0.705, MAE 0.524). With only 100 shallow trees (depth 6) and a high learning rate (0.3, see 6.2) it is too simple for this data. Its train R² (0.961) is close to its CV R² (0.950), which is a sign of underfitting, not overfitting. So the settings matter a lot, and we tune them in Step 7.
- XGBoost also overfits less than the Random Forest: its gap between train R² and CV R² is 0.018, against 0.030 for the Random Forest.
- The tree models with the lowest MedAE (Decision Tree 0.300, Random Forest 0.309) are not the ones with the lowest RMSE and MAE. They predict the typical vehicle very closely but miss more often on the unusual ones. XGBoost spreads its errors more evenly: a slightly higher MedAE (0.326), but fewer large misses.

**Which algorithm we tune:** Phase 4 asks to tune the algorithm with the highest accuracy or the lowest error. **XGBoost has the lowest MAE (0.447)**, and also the lowest RMSE and MSLE, so it is the algorithm we tune (7.3). We also tune the Random Forest, the second-best model (MAE 0.459), so we can check in 7.4 that XGBoost stays ahead after both are tuned.
````

**8.** Insert these 4 cells **after the 6.3 Observation** and **before `### 7. Hyperparameter Tuning`**:

**Markdown cell**
````markdown
#### 6.4. Predicted vs actual and residuals for every model
````

**Markdown cell**
````markdown
The metrics in 5.7 and 6.3 are averages. Plots show **where** each model makes its errors. We draw 2 plots for every model:
- **Predicted vs actual (Figure 6.1):** one point per vehicle. A perfect model puts every point on the red line, where predicted = actual.
- **Residuals vs predicted (Figure 6.2):** the **residual** is actual minus predicted. A good model has residuals scattered evenly around 0 (the red line), with no curve or funnel. A curve means the model misses a pattern, and a funnel means the errors grow for some vehicles.

The test set is used only once, in 8.1, so here we cannot predict the test vehicles. Instead, `cross_val_predict` uses the same 5 folds as 5.7: each training vehicle is predicted by the model trained on the **other 4 folds**, so by a model that has not seen it. These **out-of-fold** predictions are as honest as the cross-validation scores. We show the 3 models from 5.7 and the best XGBoost from 6.3. The same plots for the final tuned XGBoost on the test set are in 8.2.
````

**Code cell**
```python
# 6.4 Out-of-fold predictions: every training vehicle is predicted by a model trained on the other 4 folds
from sklearn.model_selection import cross_val_predict

plot_models = {**models, 'XGBoost (500 trees, depth 8)': xgb_models['XGBoost (500 trees, depth 8)']}
oof_preds = {}
for name, model in plot_models.items():
    pipe = Pipeline(steps=[('preprocess', preprocessor), ('model', model)])
    oof_preds[name] = cross_val_predict(pipe, X_train, y_train, cv=kfold)   # same 5 folds as 5.7

# Figure 6.1: predicted vs actual, one panel per model
lims = [y_train.min(), y_train.max()]
fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharex=True, sharey=True)
for ax, (name, pred) in zip(axes.flat, oof_preds.items()):
    ax.scatter(y_train, pred, alpha=0.2, s=8, edgecolor='none')
    ax.plot(lims, lims, color='red', linewidth=1.5, label='Perfect prediction')
    ax.set_title(name)
    ax.set_xlabel('Actual Combined (L/100 km)')
    ax.set_ylabel('Predicted Combined (L/100 km)')
    ax.grid(alpha=0.3)
axes[0, 0].legend()
fig.suptitle('Figure 6.1: Predicted vs Actual (out-of-fold, training set)', fontsize=14)
plt.tight_layout()
plt.show()

# Figure 6.2: residual (actual minus predicted) vs predicted, one panel per model
fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharex=True, sharey=True)
for ax, (name, pred) in zip(axes.flat, oof_preds.items()):
    ax.scatter(pred, y_train - pred, alpha=0.2, s=8, edgecolor='none')
    ax.axhline(0, color='red', linewidth=1.5)
    ax.set_title(name)
    ax.set_xlabel('Predicted Combined (L/100 km)')
    ax.set_ylabel('Residual (actual - predicted)')
    ax.grid(alpha=0.3)
fig.suptitle('Figure 6.2: Residuals vs Predicted (out-of-fold, training set)', fontsize=14)
plt.tight_layout()
plt.show()
```

**Markdown cell**
````markdown
**Observation:**

**Figure 6.1 (predicted vs actual):**
- **Linear Regression** gives a wide band that bends away from the red line at both ends. It predicts too high for the most efficient vehicles (below about 6 L/100 km) and too low for the thirstiest ones. A straight-line model cannot follow these non-linear patterns.
- **Decision Tree** follows the red line, but with more scattered points far from it. A single tree can only predict the values stored in its leaves, so a vehicle that lands in the wrong leaf gets a large error.
- **Random Forest** and **XGBoost** give the narrowest bands, and XGBoost is the tightest. The share of vehicles with an error above 2 L/100 km is 6.3% for Linear Regression, 3.0% for the Decision Tree, 1.7% for the Random Forest and 1.2% for XGBoost.
- Every model predicts the highest values (above 20 L/100 km) too low on average: by 1.69 L/100 km for Linear Regression, 0.49 for the Decision Tree and the Random Forest, and 0.39 for XGBoost. Only 349 of the 20,657 training vehicles are this high, so the models have little to learn from.

**Figure 6.2 (residuals vs predicted):**
- For every model the residuals are centred on 0 overall (mean within ±0.01 L/100 km), so no model predicts too high or too low for all vehicles.
- **Linear Regression** shows a pattern: its residuals are about -0.11 L/100 km on average for predictions of 12 to 16 L/100 km, but +0.76 above 20. This shape is the curve the straight line misses.
- The **tree models** show no such curve, but the spread of the residuals grows with the predicted value. For XGBoost the standard deviation of the residuals is 0.48 L/100 km for predictions below 8 L/100 km and 0.98 above 20. This is a mild **funnel shape**: thirsty vehicles have larger errors in L/100 km, but about the same error in percent. That is why we also report MSLE, which measures the relative error.

The plots agree with the tables in 5.7 and 6.3: XGBoost has the smallest and most even errors, so it is the right algorithm to tune.
````

---

## Part 4: Step 7, tuning

**9.** In the 7.1 Markdown cell (it starts with `A **hyperparameter** is a setting we choose **before** training`), replace the sentence:

``We pass the same 3 metrics as in 5.7 (`scoring`), so every combination gets an RMSE, MAE and R², and choose the best settings by RMSE (`refit='RMSE'`).``

with:

````markdown
We pass the same 5 metrics as in 5.7 (`scoring`), so every combination gets an RMSE, MAE, MSLE, MedAE and R², and choose the best settings by RMSE (`refit='RMSE'`). The tables also show the CV MAE, the metric Phase 4 uses to choose the algorithm to tune.
````

**10.** In the 7.2 code cell (it starts with `# Tune the Random Forest`), add a CV MAE column. Replace the line:

```python
    'CV RMSE (std)'   : rf_table['std_test_RMSE'],
```

with:

```python
    'CV RMSE (std)'   : rf_table['std_test_RMSE'],
    'CV MAE (mean)'   : -rf_table['mean_test_MAE'],
```

**11.** Replace the 7.2 Observation cell (it starts with `**Observation:** The best Random Forest uses`) with:

**Markdown cell**
````markdown
**Observation:** The best Random Forest uses `max_features=0.5` and `min_samples_leaf=2`, with a CV RMSE of 0.661 L/100 km (± 0.009) and a CV MAE of 0.464. The default settings used in 5.7 (`max_features=1.0`, `min_samples_leaf=1`, see 6.2) are last in this table, at 0.671. So tuning helps, but only a little (about 1.5%). The training RMSE goes up from 0.386 to 0.469, which means the tuned forest memorises the training data less, and that is why it does slightly better on the validation folds.

By MAE the order is a little different. The tuned forest has a slightly **higher** MAE than the default (0.464 against 0.459), and `max_features=0.5` with `min_samples_leaf=1` has the lowest MAE (0.457) but a higher RMSE (0.665). Leaves with at least 2 vehicles average out some noise: this lowers the large errors, which RMSE punishes most, but makes many small errors a little larger. The MAE differences are small (0.457 to 0.474), and the search keeps the setting with the lowest RMSE.
````

**12.** In the 7.3 code cell (it starts with `# Tune XGBoost`), replace the line:

```python
    'CV RMSE (std)' : xgb_table['std_test_RMSE'],
```

with:

```python
    'CV RMSE (std)' : xgb_table['std_test_RMSE'],
    'CV MAE (mean)' : -xgb_table['mean_test_MAE'],
```

**13.** In the 7.3 Observation cell (it starts with `**Observation:** The 5 best combinations (out of 20) are shown.`), keep the settings table and replace the paragraph under it (it starts with `It reaches a CV RMSE of`) with:

````markdown
It reaches a CV RMSE of 0.626 L/100 km (± 0.006) and a CV MAE of 0.449. The top 5 are all between 0.626 and 0.643, so many different settings work almost equally well, and the result does not depend on one lucky combination. The best settings combine many trees with a small learning rate, and use some randomness (80% of rows and 50% of columns per tree), which keeps overfitting under control.

One combination in the top 5 (800 trees, depth 10, learning rate 0.1, all rows) has a lower MAE (0.439), but a higher RMSE (0.639) and a much lower training RMSE (0.378 against 0.468). It fits the training data more closely and makes more large errors on the validation folds, so we keep the setting chosen by RMSE.
````

**14.** Replace the Markdown cell under `#### 7.4. Compare the tuned models` (it starts with `The searches already recorded all 3 metrics`) with:

**Markdown cell**
````markdown
The searches already recorded all 5 metrics for every combination, so we just take the best row of each search and put them side by side. No extra training is needed.
````

**15.** In the 7.4 code cell (it starts with `# Compare the best settings of both models`), replace the line:

```python
]).sort_values('CV RMSE (mean)').round(3)
```

with:

```python
]).sort_values('CV RMSE (mean)')
tuned_results = round_metrics(tuned_results)
```

**16.** Replace the 7.4 Observation cell (it starts with `**Observation:**` followed by the `| Model | CV RMSE (L/100 km) | CV MAE | CV MSLE |` table) with:

**Markdown cell**
````markdown
**Observation:**

| Model | CV RMSE (L/100 km) | CV MAE (L/100 km) | CV MSLE | CV MedAE (L/100 km) | CV R² | Train R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| XGBoost (tuned) | 0.626 (± 0.006) | 0.449 | 0.0023 | 0.328 | 0.960 | 0.978 |
| Random Forest (tuned) | 0.661 (± 0.009) | 0.464 | 0.0025 | 0.331 | 0.956 | 0.978 |

**We choose the tuned XGBoost as our final model**, because:
- It is better on **all 5 metrics**: lower RMSE (0.626), MAE (0.449), MSLE (0.0023) and MedAE (0.328), and higher R² (0.960).
- The difference in RMSE (0.035) is about 4 to 6 times larger than the standard deviation across folds (0.006 to 0.009), so it is a real difference and not luck.
- Both models have the same train R² (0.978), so XGBoost is not winning by overfitting more.
- Its saved file is also small (3.2 MB, see 9.2), which matters for the web app.

Compared with the hand-picked XGBoost in 6.3 (RMSE 0.629, MAE 0.447), tuning lowers the RMSE a little and leaves the MAE about the same. Most of the gain over the default XGBoost (RMSE 0.705, MAE 0.524) comes from using many more trees with a smaller learning rate.
````

---

## Part 5: Step 8, the final test

**17.** In the 8.1 code cell (it starts with `# Final test: the tuned XGBoost`), replace the `display(pd.DataFrame({ ... }).round(3))` block (4 lines, from `display(pd.DataFrame({` to `}, index=['RMSE (L/100 km)', ...]).round(3))`) with:

```python
test_table = pd.DataFrame({
    'RMSE (L/100 km)' : [cv_row['CV RMSE (mean)'], test_rmse],
    'MAE (L/100 km)'  : [cv_row['CV MAE (mean)'], test_mae],
    'MSLE'            : [cv_row['CV MSLE (mean)'], test_msle],
    'MedAE (L/100 km)': [cv_row['CV MedAE (mean)'], test_medae],
    'R²'              : [cv_row['CV R² (mean)'], test_r2],
}, index=['Cross-validation (train)', 'Test set'])
display(round_metrics(test_table))
```

The table now has one row per data set and one column per metric, like the other metric tables.

**18.** Replace the 8.1 Observation cell (it starts with `**Observation:**` followed by the `| Metric | Cross-validation (train) | Test set |` table) with:

**Markdown cell**
````markdown
**Observation:**

| Data | RMSE (L/100 km) | MAE (L/100 km) | MSLE | MedAE (L/100 km) | R² |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Cross-validation (train) | 0.626 | 0.449 | 0.0023 | 0.328 | 0.960 |
| Test set | 0.631 | 0.442 | 0.0023 | 0.319 | 0.960 |

The test scores are almost the same as the cross-validation scores, so the model works as well on new vehicles as we expected, and the tuning did not overfit the training set. On the test set:
- **MAE:** the average error is **0.44 L/100 km**.
- **MedAE:** half of the vehicles are predicted within **0.32 L/100 km**. MAE is higher than MedAE because a minority of vehicles have larger errors (see 8.2).
- **RMSE:** 0.631 L/100 km, about 1.4 times the MAE. The larger errors count more in RMSE, but the gap is moderate, so very large errors are rare.
- **MSLE:** 0.0023, so the typical error is about **5%** of the vehicle's fuel consumption (√0.0023 ≈ 0.048).
- **R²:** the model explains **96%** of the variation in fuel consumption.
- **68.4%** of vehicles are predicted within 0.5 L/100 km of the real value, and **90.7%** within 1.0 L/100 km.
````

**19.** Under `#### 8.2. Where the model makes mistakes`, insert this cell **between** `##### 8.2.1. Predicted vs Actual and error by fuel type` and the code cell that starts with `# Predicted vs actual (left) and error by fuel type (right)`:

**Markdown cell**
````markdown
We look at the errors of the 8.1 predictions on the test set. The left chart (Figure 8.1) draws each test vehicle at its actual (x) and predicted (y) fuel consumption, with a red line where they are equal. The right chart (Figure 8.2) shows a box plot of the error (predicted minus actual) for each fuel type, and the table under it gives the average error (MAE) and the number of test rows per fuel type.
````

**20.** **Delete** the stray heading cell `#### 8.3. Test on newer vehicles (time-based check)` that sits **between** the 8.2.1 Observation and `##### 8.2.2. Residuals vs Predicted`. There are 2 cells with this heading: delete the **first** one and keep the one directly before the cell that starts with `The split in 5.2 is **random**`.

**21.** Insert this cell **between** `##### 8.2.2. Residuals vs Predicted` and the code cell that starts with `# Residual = actual - predicted`:

**Markdown cell**
````markdown
The **residual** of a vehicle is its actual minus its predicted fuel consumption: positive means the model predicted too low, negative means too high. (Figure 8.2 uses the opposite sign, predicted minus actual.) Figure 8.3 draws each test vehicle's residual against its predicted value. A good model has residuals scattered evenly around the red zero line, with no curve (a missed pattern) and no funnel (errors that grow for some vehicles).
````

**22.** Replace the 8.2.2 code cell (it starts with `# Residual = actual - predicted`) with this tidied version (the same code without the stray spaces, and the y-axis label written like Figure 6.2):

**Code cell**
```python
# Residual = actual - predicted. For a good model they scatter randomly around 0.
residuals = y_test - y_pred

plt.figure(figsize=(8, 6))
plt.scatter(y_pred, residuals, alpha=0.3, s=10, edgecolor='none')
plt.axhline(0, color='red', linewidth=1.5)
plt.xlabel('Predicted Combined (L/100 km)')
plt.ylabel('Residual (actual - predicted)')
plt.title('Figure 8.3: Residuals vs Predicted (Test Set)')
plt.grid(alpha=0.3)
plt.show()
```

**23.** Replace the 8.2.2 Observation cell (it starts with `**Observation:**` and repeats the Figure 8.1 and 8.2 bullets) with:

**Markdown cell**
````markdown
**Observation (Figure 8.3):**
- The residuals are centred on 0 across the whole range (mean +0.01 L/100 km), and there is **no curve**: for predictions up to 20 L/100 km the average residual in each range stays within ±0.06 L/100 km. So the model has no systematic bias, unlike Linear Regression in Figure 6.2.
- The spread grows with the predicted value: the standard deviation of the residuals is 0.48 L/100 km below 8 L/100 km, 0.50 from 8 to 12, 0.70 from 12 to 16, 0.90 from 16 to 20 and 1.17 above 20. This is a mild **funnel shape**: thirsty vehicles have larger errors in L/100 km, but a similar error in percent, which MSLE (8.1) confirms.
- Above 20 L/100 km the average residual is +0.24, so the highest values are predicted slightly too low, as Figure 8.1 shows. Only 85 test vehicles are predicted this high.
- A few vehicles have large residuals (up to +7.4 and -6.4 L/100 km). These are the unusual vehicles from Figure 8.2, whose real consumption the 7 specs cannot explain.

The test set shows the same pattern as the out-of-fold residuals of XGBoost in Figure 6.2, so the model behaves on new vehicles as it did in cross-validation.
````

**24.** Replace the first 8.3 Observation cell (it starts with `**Observation:** The older vehicles give 23,955 training rows`) with:

**Markdown cell**
````markdown
**Observation:** The older vehicles give 23,955 training rows and the newer vehicles give 1,867 test rows.

| Model | RMSE (L/100 km) | MAE (L/100 km) | MSLE | MedAE (L/100 km) | R² | Mean error (L/100 km) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| XGBoost (tuned) | 0.888 | 0.617 | 0.0053 | 0.409 | 0.900 | -0.035 |
| Random Forest (tuned) | 0.932 | 0.635 | 0.0060 | 0.404 | 0.889 | -0.040 |

| Model year | XGBoost RMSE (L/100 km) |
| :---: | :---: |
| 2024 | 0.803 |
| 2025 | 0.916 |
| 2026 | 0.953 |

- **XGBoost still has the lowest error** on RMSE, MAE, MSLE and R², so the model choice from Step 7 holds on this harder test too. The Random Forest has a slightly lower MedAE (0.404 against 0.409), the same pattern as in 5.7: its typical vehicle is predicted about as well, but it makes more large errors.
- **The error is clearly higher than in 8.1** (RMSE 0.888 against 0.631, MAE 0.617 against 0.442, MSLE 0.0053 against 0.0023, so about 7% instead of 5%). About 0.89 L/100 km is the more honest estimate of how far off the model is for a **new** vehicle. The 8.1 score remains our official test score, because the test set was chosen before any decision was made.
- **The mean error is close to 0** (-0.035 L/100 km). The model predicts newer vehicles slightly too low on average, but the bias is small: most of the error comes from the spread, not from a constant offset.
- **The error grows for each year further from the training data**: 0.803 for 2024, 0.916 for 2025 and 0.953 for 2026. This is probably because newer vehicles use technology (for example hybrids or more efficient transmissions) that the 7 inputs cannot see. This is **model drift**: a model gets worse over time as new vehicles differ from the ones it learned from. As covered in ARTI409, a deployed model must be **monitored** and **re-trained** when new data arrives. For CarVet, that means re-training each time Natural Resources Canada publishes a new model year.
````

**25.** In the 8.3 code cell (it starts with `# 8.3 Time-based check`), replace the line:

```python
time_results = pd.DataFrame(time_rows).set_index('Model').round(3)
```

with:

```python
time_results = round_metrics(pd.DataFrame(time_rows).set_index('Model'))
```

The second 8.3 Observation (it starts with `**Observation:**` followed by the `| Test rows (8.1) |` table) already matches the dev container run. Leave it.

---

## Part 6: Step 9, put the DATA440 reference numbers back

**26.** In the 9.5 metrics code cell (it starts with `# 9.5 Compare this run's metric tables`), replace the `DATA440_METRICS` block:

```python
DATA440_METRICS = {
    'cv'              : {'rmse': 0.627, 'mae': 0.450, 'r2': 0.960},
    'test'            : {'rmse': 0.634, 'mae': 0.444, 'r2': 0.960, 'within_1_0': 0.906},
    'time_check'      : {'rmse': 0.901, 'mae': 0.623, 'r2': 0.896},
    'test_mae_by_fuel': {'D': 0.400, 'E': 0.580, 'N': 0.570, 'X': 0.430, 'Z': 0.460},
}   
```

with the numbers we submitted in DATA440:

```python
DATA440_METRICS = {
    'cv'              : {'rmse': 0.626, 'mae': 0.449, 'r2': 0.960},
    'test'            : {'rmse': 0.631, 'mae': 0.442, 'r2': 0.960, 'within_1_0': 0.907},
    'time_check'      : {'rmse': 0.888, 'mae': 0.617, 'r2': 0.900},
    'test_mae_by_fuel': {'D': 0.39, 'E': 0.57, 'N': 0.66, 'X': 0.43, 'Z': 0.45},
}
```

**Never change these numbers to match a run.** If a run does not match them, the run is in the wrong environment.

**27.** Replace the 9.5 metrics Observation cell (it starts with `**Observation:** All 15 numbers match the DATA440 tables`) with:

**Markdown cell**
````markdown
**Observation:** All 15 numbers match the DATA440 tables to the printed decimals, and the cell printed `All metrics match DATA440: True`:

| Table | Metric | DATA440 and this run |
| :--- | :--- | :---: |
| Cross-validation | RMSE / MAE / R² | 0.626 / 0.449 / 0.960 |
| Test set | RMSE / MAE / R² | 0.631 / 0.442 / 0.960 |
| Test set | Within 1.0 L/100 km | 0.907 |
| Time-based check | RMSE / MAE / R² | 0.888 / 0.617 / 0.900 |
| MAE by fuel type | D / E / N / X / Z | 0.39 / 0.57 / 0.66 / 0.43 / 0.45 |

So the whole run, not only the final model, is the same as DATA440. The model card in 9.8 stores these numbers. MSLE and MedAE are new in Phase 4 and were not part of DATA440, so they are not compared here.
````

**28.** In the 9.8 Observation cell (it starts with `**Observation:** The card has the 22 keys`), in the last paragraph, replace `` `trained_at` is `2026-11-28` (the date of our run)`` the date of **your** run. Copy it from the `trained_at` line in `outputs/carvet_fuel_v1.json` after the run; do not copy the example. For example, if the file says `"trained_at": "2026-12-05"`, write `` `trained_at` is `2026-12-05` (the date of our run)``.

The other Step 9 Observations already describe a dev container run (9.5 prints `True`, 5.83 L/100 km, the DATA440 SHA-256), so they need no change. The run also writes a corrected `outputs/carvet_fuel_v1.json` (`allclose: true`, scikit-learn 1.9.1, the DATA440 metrics). Commit it with the notebook.

---

## Part 7: Step 10 Summary

**29.** Replace the Summary table cell (the cell after `### 10. Summary`; the Step 5 summary has a table with the same header, leave it) with:

**Markdown cell**
````markdown
| Item | Result |
| :--- | :--- |
| Models compared | Linear Regression, Decision Tree, Random Forest, XGBoost (how each one works: 6.1) |
| Evaluation metrics | RMSE, MAE, MSLE, MedAE and R² for every model (5.7, 6.3), the tuned models (7.4), the test set (8.1) and the time-based check (8.3). What each one indicates: 5.7 |
| Evaluation plots | Predicted vs actual and residuals vs predicted for all 4 algorithms (6.4, out-of-fold on the training set) and for the final model on the test set (8.2) |
| Default hyperparameters | Printed from the libraries and explained in 6.2 (for example Random Forest 100 fully grown trees, XGBoost 100 trees of depth 6 with learning rate 0.3) |
| Algorithm tuned | XGBoost, the algorithm with the lowest CV MAE (0.447, 6.3). The Random Forest (second, MAE 0.459) is tuned too, for comparison |
| Tuning | `GridSearchCV` (Random Forest, 6 combinations) and `RandomizedSearchCV` (XGBoost, 20 combinations), 5-fold CV on the training set |
| Final model | XGBoost: 800 trees, learning rate 0.05, max depth 10, min child weight 5, subsample 0.8, colsample by tree 0.5 |
| Cross-validation (train) | RMSE 0.626, MAE 0.449 L/100 km, MSLE 0.0023, MedAE 0.328 L/100 km, R² 0.960 |
| Test set (used once) | RMSE 0.631, MAE 0.442 L/100 km, MSLE 0.0023, MedAE 0.319 L/100 km, R² 0.960 |
| Time-based check (train ≤2023, test 2024–2026) | RMSE 0.888, MAE 0.617 L/100 km, MSLE 0.0053, MedAE 0.409 L/100 km, R² 0.900 (Random Forest: RMSE 0.932). The more honest estimate for new vehicles |
| Within 1.0 L/100 km (test) | 90.7% of vehicles |
| Residuals (test) | Centred on 0 with no curve. The spread grows with fuel consumption (a mild funnel), and values above 20 L/100 km are predicted slightly too low |
| Saved model | `outputs/carvet_fuel_model.joblib` (3.2 MB): the full pipeline, re-trained on all 25,822 rows |
| CO2 | Predicted fuel consumption × factor per fuel type (`outputs/carvet_co2_factors.json`) |
| Equivalence check (9.5) | The re-trained model matches the DATA440 model on all 25,822 rows (`allclose` true), all 15 metrics match, and the saved file has the DATA440 SHA-256 (`f18867f9...9d65`). Reference vehicle: 5.83 L/100 km, 134 g/km |
| Backend files (9.6 to 9.9) | In `outputs/`: `carvet_fuel_v1.json` (model card with metrics, CO2 factors, category counts and file hashes), `carvet_vehicles_v1.csv` (29,181 vehicles), `golden_v1.csv` (200 test vehicles with predictions) |
| Library versions | Python 3.14, scikit-learn 1.9.1, XGBoost 3.4.1, pandas 3.1.1, NumPy 2.5.5, SciPy 1.18.1, joblib 1.6.0 (locked in `uv.lock`, recorded in the model card) |

**Limitations:**
- The 7 specs cannot tell apart vehicles with the same specs but different technology (for example, a hybrid and a non-hybrid with the same engine), so some vehicles have large errors.
- Vehicles with very high fuel consumption, E85 and natural gas have fewer rows, so their predictions are less accurate. The residual plots (6.4, 8.2.2) show that the error grows with fuel consumption.
- The model cannot extrapolate to model years after 2026.
- On newer vehicles (time-based check in 8.3) the error is higher than on the random test set (RMSE 0.888 against 0.631), and it grows for each year after the training data (0.803 for 2024, 0.953 for 2026). The model should be checked and re-trained when new model years are released.
````

---

## Part 8: README

**30.** In `README.md`, add this line to the list of guides, after the 007 line:

````markdown
- [008](docs/008-phase-4-evaluation-guide.md): align `CarVet.ipynb` with the Phase 4 instructions (metric explanations, plots for every model, the tuning choice) and re-run it in the dev container.
````

---

## Run and check

1. In the dev container, choose the `.venv` kernel, then **Restart Kernel & Run All**.
2. Check these outputs against this guide:

| Cell | Expected output |
| :--- | :--- |
| 5.7 | Decision Tree CV RMSE **0.805**, MSLE shown with 4 decimals (0.0026, 0.0037, 0.0072) |
| 6.3 | XGBoost (500 trees, depth 8): RMSE 0.629, MAE 0.447, MSLE 0.0023 |
| 6.4 | Figures 6.1 and 6.2, 4 panels each |
| 7.2 / 7.3 | A `CV MAE (mean)` column. Best RF 0.661 / 0.464, best XGBoost 0.626 / 0.449 |
| 7.4 | XGBoost (tuned) 0.626 / 0.449 / 0.0023 / 0.328 / 0.960 |
| 8.1 | 2 rows (cross-validation, test). Test 0.631 / 0.442 / 0.0023 / 0.319 / 0.960, 68.4% and 90.7% |
| 8.3 | XGBoost 0.888 / 0.617 / 0.0053 / 0.409 / 0.900, by year 0.803 / 0.916 / 0.953 |
| 9.3 | `Predicted Combined: 5.83 L/100 km` |
| 9.5 | `Re-run model matches the DATA440 model on all 25,822 rows: True` and `All metrics match DATA440: True` |
| 9.9 | `Model is the DATA440 file: True` |

3. Save the notebook and commit it together with `outputs/carvet_fuel_v1.json`.

## Done when

- Every row in the [What Phase 4 asks for](#what-phase-4-asks-for-and-where-the-notebook-stands) table is covered, and the header cell lists where each requirement is answered.
- The Phase 4 code cells (5.7, 6.4, 7.2 to 7.4, 8.1, 8.2 and 8.3) have a Markdown explanation and an Observation.
- The headings run in order with no duplicates: 6.1 to 6.4, 8.1, 8.2 (8.2.1, 8.2.2), 8.3, and the Table of Contents lists the same headings.
- The kernel shown at the top right is the project `.venv`, not `base`, and the 9.5 code holds the DATA440 numbers (0.626, 0.631, 0.888).
- Every number in the changed Observation cells and the Summary matches the printed output.
- No metric table uses `R2` instead of `R²`, an indented table, or a sentence split across lines.
- No em dashes in any new text.
