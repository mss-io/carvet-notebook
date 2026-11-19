# Notebook Guide: More Models, Tuning and Saving the Smog Rating Model

This guide adds **Steps 6 to 9** to the smog notebook, `CarVet_smog.ipynb`, built with [001-smog-rating-mini-notebook-guide.md](001-smog-rating-mini-notebook-guide.md). The new cells go **between 5.3 (the confusion matrix) and the Summary**. The Summary becomes Step 10 and is replaced at the end of this guide. Each block is one notebook cell, in order: **Markdown cell** blocks go in Markdown cells, **Code cell** blocks go in Code cells.

The new cells use variables created in Steps 1 to 5 (`X`, `y`, `X_train`, `X_test`, `y_train`, `y_test`, `preprocessor`, `skf`, `scoring`, `results`, `within_one`, `RANDOM_STATE`, and the imports from 5.3), so run the whole notebook from the top first.

All numbers come from running this code on our dataset (scikit-learn 1.9.1, XGBoost 3.4.1). Your Colab output may differ slightly for the tree models (different library versions). If a number differs, update the markdown to match **your** output.

Heading levels follow the notebook: `###` main steps, `####` sub-sections.

## Before you start: decisions this guide makes

| Decision | Choice | Why |
|---|---|---|
| New model | **XGBoost** (`XGBClassifier`) | Same reason as in the fuel notebook: gradient boosting often beats Random Forest on this kind of data |
| Second idea | Predict the rating with **regression**, then round it | The rating is an ordered scale, so we check whether treating it as a number helps |
| XGBoost labels | Train on `rating - 1` | XGBoost only accepts classes numbered 0, 1, 2, ... All our metrics give the same result when every label moves down by 1 |
| Models tuned | Random Forest and XGBoost | The two best classifiers in the comparison |
| Tuning method | `GridSearchCV` for Random Forest (12 combinations), `RandomizedSearchCV` for XGBoost (15 of 216 combinations) | Same approach as the fuel notebook |
| Tuning metric | Accuracy, on the same stratified 5 folds as 5.2. Macro F1 and within ±1 are also recorded | The web app shows one exact rating, so getting it exactly right matters most |
| Test set | Used **once**, in Step 8, on the chosen model only | Any decision made after looking at the test set would make its score less honest |
| Saved model | The whole `Pipeline`, re-trained on all 5,124 rows, saved with `joblib` | The web app can send the 7 raw specs and get a rating, with no extra steps |

**Run time:** the XGBoost search in 7.3 is the slow part (a little over 1 minute on our 24-core machine). It will take several times longer on free Colab (2 CPUs). If it is too slow, lower `n_iter` in 7.3 from 15 to 8.

---

## Update existing cells first

**1. Content cell** (near the top). Replace the last line `6.   Summary` with:
````markdown
6.   More Models
     1. Add XGBoost to the Comparison
     2. Predict the Rating as a Number
7.   Hyperparameter Tuning
     1. What Is Hyperparameter Tuning?
     2. Tune the Random Forest (Grid Search)
     3. Tune XGBoost (Random Search)
     4. Compare the Tuned Models
8.   Final Test on the Test Set
     1. Test Set Scores
     2. Test Set Confusion Matrix
9.   Save the Final Model
     1. Re-train on All the Data
     2. Save the Pipeline with joblib
     3. Load the File and Test a Prediction
     4. Download the File
10.  Summary
````

**2. Summary cell** (the last cell, `### 6. Summary`). Replace it with the Step 10 cell at the end of this guide. Insert all the new cells below **before** it.

---

## Step 6: More models

**Markdown cell**
````markdown
### 6. More Models

#### 6.1. Add XGBoost to the Comparison

In 5.2 the Random Forest was the best model. Here we try **XGBoost** (eXtreme Gradient Boosting), the classification version of the model we added to the fuel consumption notebook. Random Forest **averages** many independent trees, while gradient boosting grows trees **one after another**, each one fixing the errors the earlier trees still make.

We test XGBoost with its default settings (100 trees, depth 6) and with more trees (500 trees, depth 6). Everything else is the same as in 5.2: the same pipeline, the same stratified folds and the same 3 metrics.

XGBoost needs the classes to be numbered from 0, so we give it `rating - 1` (rating 1 becomes class 0, rating 8 becomes class 7). This does not change the scores: a prediction is still right, wrong, or one step away in exactly the same cases.
````

**Code cell**
```python
# Add XGBoost to the comparison: same pipeline, same stratified folds, same 3 metrics as 5.2
from xgboost import XGBClassifier

xgb_models = {
    'XGBoost (default)'          : XGBClassifier(random_state=RANDOM_STATE, n_jobs=-1),
    'XGBoost (500 trees, depth 6)': XGBClassifier(n_estimators=500, learning_rate=0.1, max_depth=6,
                                                  random_state=RANDOM_STATE, n_jobs=-1),
}

# XGBoost needs classes numbered from 0, so we give it rating - 1 (rating 1 becomes class 0).
# Accuracy, macro F1 and within ±1 do not change when every label moves down by 1.
y_train_xgb = y_train - 1

results_6 = list(results)   # copy the 4 results from 5.2, so re-running this cell does not add rows twice
for name, model in xgb_models.items():
    pipe = Pipeline(steps=[('preprocess', preprocessor), ('model', model)])
    cv = cross_validate(pipe, X_train, y_train_xgb, cv=skf, scoring=scoring, return_train_score=True)
    results_6.append({
        'Model'             : name,
        'CV Accuracy (mean)': cv['test_accuracy'].mean(),
        'CV Accuracy (std)' : cv['test_accuracy'].std(),
        'CV Macro F1'       : cv['test_f1_macro'].mean(),
        'CV Within ±1'      : cv['test_within_one'].mean(),
        'Train Accuracy'    : cv['train_accuracy'].mean(),
    })

cv_results_6 = pd.DataFrame(results_6).sort_values('CV Accuracy (mean)', ascending=False).round(3)
display(cv_results_6)
```

**Markdown cell**
````markdown
**Observation (stratified 5-fold cross-validation on the training set):**

| Model | CV Accuracy | CV Macro F1 | CV Within ±1 | Train Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| XGBoost (500 trees, depth 6) | 0.757 (± 0.014) | 0.711 | 0.840 | 0.937 |
| XGBoost (default) | 0.749 (± 0.009) | 0.709 | 0.834 | 0.916 |
| Random Forest | 0.748 (± 0.015) | 0.693 | 0.838 | 0.959 |
| Decision Tree | 0.693 (± 0.017) | 0.653 | 0.786 | 0.959 |
| Logistic Regression | 0.508 (± 0.024) | 0.423 | 0.714 | 0.547 |
| Baseline (most frequent) | 0.280 (± 0.001) | 0.055 | 0.520 | 0.280 |

- **Both XGBoost versions are slightly better than the Random Forest**, especially on macro F1 (0.711 against 0.693), so XGBoost handles the rare ratings a little better.
- The differences in accuracy are small (0.757 against 0.748), less than one standard deviation across folds (± 0.014). So for now, XGBoost and Random Forest are about equally good.
- XGBoost overfits less: 93.7% training accuracy against 95.9% for the Random Forest.
````

**Markdown cell**
````markdown
#### 6.2. Predict the Rating as a Number

The smog rating is an **ordered scale**: 6 is closer to 5 than to 1. A classifier does not know this. It treats ratings 1 to 8 as 8 separate labels. Another option is to use a **regression** model to predict a number (for example 4.62), then **round** it to the nearest whole rating (5) and keep it between 1 and 8.

We test this with a Random Forest regressor and an XGBoost regressor, using `cross_val_predict` on the same stratified folds, then compute the same 3 metrics on the rounded predictions.
````

**Code cell**
```python
# Treat the rating as a number: predict it with regression, then round to the nearest rating (1 to 8)
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBRegressor

regressors = {
    'Random Forest regressor (rounded)': RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
    'XGBoost regressor (rounded)'      : XGBRegressor(n_estimators=500, learning_rate=0.1, max_depth=6,
                                                      random_state=RANDOM_STATE, n_jobs=-1),
}

reg_results = []
for name, model in regressors.items():
    pipe = Pipeline(steps=[('preprocess', preprocessor), ('model', model)])
    raw_pred = cross_val_predict(pipe, X_train, y_train, cv=skf)          # e.g. 4.62
    rating_pred = np.clip(np.rint(raw_pred), 1, 8).astype(int)           # -> 5
    reg_results.append({
        'Model'       : name,
        'CV Accuracy' : accuracy_score(y_train, rating_pred),
        'CV Macro F1' : f1_score(y_train, rating_pred, average='macro'),
        'CV Within ±1': within_one(y_train, rating_pred),
    })

display(pd.DataFrame(reg_results).round(3))
```

**Markdown cell**
````markdown
**Observation:**

| Model | CV Accuracy | CV Macro F1 | CV Within ±1 |
| :--- | :---: | :---: | :---: |
| Random Forest regressor (rounded) | 0.595 | 0.534 | 0.883 |
| XGBoost regressor (rounded) | 0.606 | 0.561 | 0.917 |

Treating the rating as a number gives a clear trade-off:
- **Within ±1 is much better**: 91.7% for XGBoost, against 84.0% for the best classifier. The regression model is almost never far off.
- **Exact accuracy is much worse**: 60.6% against 75.7%. Regression pulls predictions towards the middle of the scale. When it is unsure between 3 and 5, it predicts 4, which is a rating few vehicles have.

The web app shows **one exact rating**, so exact accuracy matters more than being close. We keep the **classifiers** and do not continue with the regression approach. It would be a good choice if the app showed a range instead (for example "rating 5 to 6").
````

---

## Step 7: Hyperparameter tuning

**Markdown cell**
````markdown
### 7. Hyperparameter Tuning

#### 7.1. What Is Hyperparameter Tuning?

The idea is explained in the main notebook (7.1). In short, a **hyperparameter** is a setting chosen before training (like the number of trees), and **tuning** means trying different settings and keeping the ones with the best cross-validation score. `GridSearchCV` tries every combination in a list. `RandomizedSearchCV` tries a fixed number of random combinations.

Both use the stratified folds (`skf`) from 5.2 and the **training set only**. We pass all 3 metrics in `scoring` and choose the best settings by accuracy (`refit='accuracy'`). After the search, the best settings are re-trained on the whole training set and stored in `best_estimator_`.
````

**Markdown cell**
````markdown
#### 7.2. Tune the Random Forest (Grid Search)

We try 3 settings:
- **`max_features`** and **`min_samples_leaf`**: the same 2 settings as in the fuel notebook, which control how much each tree can memorise the training data.
- **`class_weight`**: with `'balanced'`, mistakes on rare ratings (2 and 8) count more during training. In 5.3 we saw that the rare ratings are the hardest to predict, so this might help.

That is 3 × 2 × 2 = 12 combinations, each tested on 5 folds (60 fits).
````

**Code cell**
```python
# Tune the Random Forest: try every combination in a small grid (GridSearchCV)
import time
from sklearn.model_selection import GridSearchCV

rf_tune_pipe = Pipeline(steps=[('preprocess', preprocessor),
                               ('model', RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1))])

rf_grid = {
    'model__max_features'    : ['sqrt', 0.3, 0.5],   # share of columns each split may look at
    'model__min_samples_leaf': [1, 2],               # smallest group of vehicles a leaf may hold
    'model__class_weight'    : [None, 'balanced'],   # 'balanced' gives rare ratings more weight
}

start = time.time()
rf_search = GridSearchCV(rf_tune_pipe, rf_grid, cv=skf, scoring=scoring, refit='accuracy',
                         return_train_score=True)
rf_search.fit(X_train, y_train)   # training set only
print(f'Done in {time.time() - start:.0f} s')

rf_table = pd.DataFrame(rf_search.cv_results_)
rf_table = pd.DataFrame({
    'max_features'      : rf_table['param_model__max_features'],
    'min_samples_leaf'  : rf_table['param_model__min_samples_leaf'],
    'class_weight'      : rf_table['param_model__class_weight'].fillna('None'),
    'CV Accuracy (mean)': rf_table['mean_test_accuracy'],
    'CV Accuracy (std)' : rf_table['std_test_accuracy'],
    'CV Macro F1'       : rf_table['mean_test_f1_macro'],
    'CV Within ±1'      : rf_table['mean_test_within_one'],
    'Train Accuracy'    : rf_table['mean_train_accuracy'],
}).sort_values('CV Accuracy (mean)', ascending=False).round(3)
display(rf_table)
print('Best Random Forest settings:', rf_search.best_params_)
```

**Markdown cell**
````markdown
**Observation:** The best Random Forest uses `max_features=0.3`, `min_samples_leaf=1` and no class weights. Its CV accuracy is 0.762 (± 0.010) and its macro F1 is 0.720, both better than the default Random Forest from 5.2 (0.748 and 0.693, the `sqrt` / `1` / `None` row here).
- **`min_samples_leaf=2` is always worse** than 1. Here the trees need to make very specific rules, because small differences in specs (for example the make) can change the rating.
- **`class_weight='balanced'` does not help.** It lowers accuracy in every case. With `max_features=0.3` it reaches the same macro F1 (0.720) but with lower accuracy (0.746). Giving the rare ratings more weight makes the model predict them more often, which also makes it wrong more often on the common ratings.
````

**Markdown cell**
````markdown
#### 7.3. Tune XGBoost (Random Search)

The XGBoost options (explained in 7.3 of the main notebook) give 3 × 2 × 3 × 2 × 2 × 3 = 216 combinations. We try **15 random combinations** (75 fits). For XGBoost, `n_estimators` is the number of trees **per rating**, so 8 ratings × 600 trees = 4,800 trees. That is why we use smaller values than in the fuel notebook.

As in 6.1, XGBoost is trained on `rating - 1`.
````

**Code cell**
```python
# Tune XGBoost: try 15 random combinations from a bigger set of options (RandomizedSearchCV)
from sklearn.model_selection import RandomizedSearchCV

xgb_pipe = Pipeline(steps=[('preprocess', preprocessor),
                           ('model', XGBClassifier(random_state=RANDOM_STATE, n_jobs=-1))])

xgb_options = {
    'model__n_estimators'    : [200, 400, 600],     # number of trees (per rating)
    'model__learning_rate'   : [0.05, 0.1],         # how much each new tree corrects the previous ones
    'model__max_depth'       : [4, 6, 8],           # how deep each tree may grow
    'model__min_child_weight': [1, 3],              # larger = each leaf needs more vehicles
    'model__subsample'       : [0.8, 1.0],          # share of rows each tree sees
    'model__colsample_bytree': [0.5, 0.7, 1.0],     # share of columns each tree sees
}

start = time.time()
xgb_search = RandomizedSearchCV(xgb_pipe, xgb_options, n_iter=15, cv=skf, scoring=scoring,
                                refit='accuracy', random_state=RANDOM_STATE, return_train_score=True)
xgb_search.fit(X_train, y_train_xgb)   # training set only, ratings shifted to start at 0
print(f'Done in {time.time() - start:.0f} s')

xgb_table = pd.DataFrame(xgb_search.cv_results_)
xgb_table = pd.DataFrame({
    'Settings'          : xgb_table['params'].apply(lambda p: {k.replace('model__', ''): v for k, v in p.items()}),
    'CV Accuracy (mean)': xgb_table['mean_test_accuracy'],
    'CV Accuracy (std)' : xgb_table['std_test_accuracy'],
    'CV Macro F1'       : xgb_table['mean_test_f1_macro'],
    'CV Within ±1'      : xgb_table['mean_test_within_one'],
    'Train Accuracy'    : xgb_table['mean_train_accuracy'],
}).sort_values('CV Accuracy (mean)', ascending=False).round(3)
with pd.option_context('display.max_colwidth', None):   # show the full settings, only for this table
    display(xgb_table.head(5))
print('Best XGBoost settings:', xgb_search.best_params_)
```

**Markdown cell**
````markdown
**Observation:** The 5 best combinations (out of 15) are shown. The best one is:

| Setting | Value |
| :--- | :---: |
| `n_estimators` | 200 |
| `learning_rate` | 0.1 |
| `max_depth` | 8 |
| `min_child_weight` | 1 |
| `subsample` | 1.0 |
| `colsample_bytree` | 1.0 |

It reaches a CV accuracy of 0.755 (± 0.011) and a macro F1 of 0.712. This is **no better** than the 500-tree XGBoost we tried in 6.1 (0.757). The top 5 are between 0.739 and 0.755, so XGBoost gives about the same result with many different settings. All 5 best combinations use `min_child_weight=1`, which agrees with the Random Forest result: small, specific leaves work best for this data.
````

**Markdown cell**
````markdown
#### 7.4. Compare the Tuned Models

We put the best row of each search side by side. We also add the 500-tree XGBoost from 6.1, because its settings were not among the 15 combinations the random search tried, and it scored slightly better.
````

**Code cell**
```python
# Compare the best settings of both models side by side (numbers from the searches above, no extra training)
def best_row(search, name):
    r, i = search.cv_results_, search.best_index_
    return {
        'Model'             : name,
        'CV Accuracy (mean)': r['mean_test_accuracy'][i],
        'CV Accuracy (std)' : r['std_test_accuracy'][i],
        'CV Macro F1'       : r['mean_test_f1_macro'][i],
        'CV Within ±1'      : r['mean_test_within_one'][i],
        'Train Accuracy'    : r['mean_train_accuracy'][i],
    }

# Also include the 500-tree XGBoost from 6.1, in case it beats the random search
xgb_6 = cv_results_6.set_index('Model').loc['XGBoost (500 trees, depth 6)'].to_dict()

tuned_results = pd.DataFrame([
    best_row(rf_search,  'Random Forest (tuned)'),
    best_row(xgb_search, 'XGBoost (tuned)'),
    {'Model': 'XGBoost (500 trees, depth 6, from 6.1)', **xgb_6},
]).sort_values('CV Accuracy (mean)', ascending=False).round(3)
display(tuned_results)
```

**Markdown cell**
````markdown
**Observation:**

| Model | CV Accuracy | CV Macro F1 | CV Within ±1 | Train Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| Random Forest (tuned) | 0.762 (± 0.010) | 0.720 | 0.839 | 0.959 |
| XGBoost (500 trees, depth 6, from 6.1) | 0.757 (± 0.014) | 0.711 | 0.840 | 0.937 |
| XGBoost (tuned) | 0.755 (± 0.011) | 0.712 | 0.840 | 0.927 |

The models are very close: the best XGBoost (0.757) is 0.005 below the tuned Random Forest, less than one standard deviation across folds. **We choose the tuned Random Forest as our final model**, because:
- It has the best accuracy and macro F1 of all the models we tried. Within ±1 is practically the same (0.839 against 0.840).
- It predicts the real ratings 1 to 8 directly. With XGBoost, the web app would have to remember to add 1 to every prediction, which is an easy bug to make.
- It only needs scikit-learn, so the web app has one library less to install and match.

Note that this is a **different choice from the fuel consumption model**, where XGBoost was clearly better. Here the evidence for XGBoost is not strong enough to make up for the extra complexity.
````

---

## Step 8: Final test on the test set

**Markdown cell**
````markdown
### 8. Final Test on the Test Set

#### 8.1. Test Set Scores

The model is chosen, so we now use the test set for the first and only time. The 1,025 test vehicles were split off in Step 4 and have not been used for any decision so far.
````

**Code cell**
```python
# Final test: the tuned Random Forest (already re-trained on the whole training set by the search)
# predicts the 1,025 test vehicles it has never seen. This is the only time we use the test set.
best_model = rf_search.best_estimator_
y_pred = best_model.predict(X_test)

cv_row = tuned_results.set_index('Model').loc['Random Forest (tuned)']
display(pd.DataFrame({
    'Cross-validation (train)': [cv_row['CV Accuracy (mean)'], cv_row['CV Macro F1'], cv_row['CV Within ±1']],
    'Test set'                : [accuracy_score(y_test, y_pred), f1_score(y_test, y_pred, average='macro'),
                                 within_one(y_test, y_pred)],
}, index=['Accuracy', 'Macro F1', 'Within ±1']).round(3))

print(classification_report(y_test, y_pred, digits=2))
```

**Markdown cell**
````markdown
**Observation:**

| Metric | Cross-validation (train) | Test set |
| :--- | :---: | :---: |
| Accuracy | 0.762 | 0.767 |
| Macro F1 | 0.720 | 0.743 |
| Within ±1 | 0.839 | 0.839 |

The test scores are as good as the cross-validation scores, so our cross-validation estimate was honest and the tuning did not overfit. The model gives the **exact** rating for **76.7%** of new vehicles, and is at most one step away for **83.9%**. That is far above the 28% of the baseline.

Per rating (test set):
- **Rating 1** is the easiest (precision and recall 0.89).
- **Ratings 3 to 7** all have an F1 between 0.72 and 0.80.
- **Rating 8** has high precision (0.89) but low recall (0.50): when the model predicts 8 it is almost always right, but it only finds half of the rating 8 vehicles.
- **Rating 2** is the weakest (F1 0.63).

Ratings 2 and 8 only have 17 and 16 test rows, so these numbers can change a lot with a few vehicles. The higher macro F1 on the test set (0.743 against 0.720) is mostly caused by this.
````

**Markdown cell**
````markdown
#### 8.2. Test Set Confusion Matrix
````

**Code cell**
```python
# Confusion matrix on the test set
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap='Greens', ax=ax, colorbar=False)
ax.set_title('Tuned Random Forest: True vs Predicted Smog Rating (Test Set)')
plt.tight_layout()
plt.show()
```

**Markdown cell**
````markdown
**Observation:** Most vehicles are on the diagonal (correct). Most of the mistakes are between ratings 3, 5, 6 and 7, the 4 most common ratings:
- 32 vehicles rated 3 are predicted as 5, and 23 rated 5 are predicted as 3.
- **19 vehicles rated 3 are predicted as 7, and 19 rated 7 are predicted as 3.** These mistakes are 4 steps apart, so they are not just "almost right". They all come from model years 2018 to 2024, the years in which both ratings are common. Vehicles with very similar specs can get a 3 or a 7, probably because of something that is not in our 7 specs (for example the emission standard the vehicle was certified to).
- Rating 2 vehicles are often predicted as 4 (6 of 17), and rating 8 vehicles as 6 or 7 (7 of 16). With so few examples, the model moves them to a more common neighbouring rating, as we saw in 5.3.
````

---

## Step 9: Save the final model

**Markdown cell**
````markdown
### 9. Save the Final Model

#### 9.1. Re-train on All the Data

As in the main notebook, we re-train the **same pipeline with the same settings** on **all 5,124 rows** (training + test), so the delivered model learns from every rated vehicle. `clone` makes a fresh, untrained copy of the pipeline.
````

**Code cell**
```python
# Re-train the chosen model on ALL 5,124 rows (train + test), with the settings picked in Step 7
from sklearn.base import clone

final_model = clone(best_model)   # same pipeline and settings, not trained yet
final_model.fit(X, y)
print('Final model trained on', len(X), 'rows')
print('Ratings it can predict:', final_model.classes_)
```

**Markdown cell**
````markdown
#### 9.2. Save the Pipeline with joblib

We save the **whole pipeline** (scaler, one-hot encoder and Random Forest) to one file with `joblib`, and print the library versions. The web app must load it with the **same versions** of scikit-learn and pandas.
````

**Code cell**
```python
# Save the whole pipeline (preprocessing + model) to one file
import joblib, os, sklearn

model_file = 'carvet_smog_model.joblib'
joblib.dump(final_model, model_file, compress=3)

print(f'Saved {model_file} ({os.path.getsize(model_file) / 1e6:.1f} MB)')
print('Versions used (install the same ones in the web app):')
print('  scikit-learn', sklearn.__version__)
print('  pandas      ', pd.__version__)
```

**Markdown cell**
````markdown
**Observation:** The file `carvet_smog_model.joblib` is 4.8 MB, made with scikit-learn 1.9.1 and pandas 3.1.1. It does not need XGBoost.
````

**Markdown cell**
````markdown
#### 9.3. Load the File and Test a Prediction

We load the file back and predict the rating of the same vehicle as in the main notebook (9.3). `predict_proba` shows how sure the model is about each rating.
````

**Code cell**
```python
# Check the file: load it back and predict for a vehicle typed in like the web app would send it
loaded_model = joblib.load(model_file)

new_vehicle = pd.DataFrame([{
    'Model year'     : 2026,
    'Make'           : 'Toyota',
    'Vehicle class'  : 'Sport utility vehicle: Small',
    'Engine size (L)': 2.5,
    'Cylinders'      : 4,
    'Transmission'   : 'AV',
    'Fuel type'      : 'X',
}])

print('Predicted smog rating:', loaded_model.predict(new_vehicle)[0])
probs = pd.Series(loaded_model.predict_proba(new_vehicle)[0], index=loaded_model.classes_)
print('Probability of each rating:')
print(probs.round(2).to_string())

# The loaded model must give exactly the same predictions as the one in memory
same = (loaded_model.predict(X_test) == final_model.predict(X_test)).all()
print('Loaded model matches the trained model:', same)
```

**Markdown cell**
````markdown
**Observation:** The model predicts a smog rating of **6** for a 2026 Toyota small SUV with a 2.5 L 4-cylinder engine, AV transmission and regular gasoline, with a probability of 0.90. The 2026 Toyota RAV4 AWD versions with these specs are all rated 6, so the prediction is correct. The loaded model gives exactly the same predictions as the model in memory, so the file works.

The probabilities could be useful in the web app, for example to show "rating 6 (90% sure)". The same notes as in the main notebook apply: category values must match the dataset exactly, and model years after 2026 are predicted like 2026.
````

**Markdown cell**
````markdown
#### 9.4. Download the File

In Colab, files are deleted when the session ends, so we download the model. This cell does nothing outside Colab.
````

**Code cell**
```python
# Download the file to your computer (only works in Google Colab)
try:
    from google.colab import files
    files.download(model_file)
except ImportError:
    print('Not running in Colab: the file is saved next to this notebook.')
```

---

## Step 10: Summary

Replace the old `### 6. Summary` cell with this one.

**Markdown cell**
````markdown
### 10. Summary

| Item | Result |
| :--- | :--- |
| Rows used | 5,124 (model years 2017 to 2026, 4,004 duplicates removed) |
| Predictors (X) | Same 7 specs as the main model |
| Target (y) | `Smog rating` (classes 1 to 8) |
| Problem type | Classification (rounded regression was tested in 6.2 and not chosen) |
| Split | 80/20, stratified on the rating, `random_state=42` |
| Training / test set | 4,099 / 1,025 rows |
| Preprocessing | `MinMaxScaler` + `OneHotEncoder` in a `Pipeline`, fitted on training data only |
| Models compared | Baseline, Logistic Regression, Decision Tree, Random Forest, XGBoost |
| Tuning | `GridSearchCV` (Random Forest, 12 combinations) and `RandomizedSearchCV` (XGBoost, 15 combinations), stratified 5-fold CV |
| Final model | Random Forest: 100 trees, `max_features=0.3`, `min_samples_leaf=1`, no class weights |
| Cross-validation (train) | Accuracy 0.762, macro F1 0.720, within ±1 0.839 |
| Test set (used once) | Accuracy 0.767, macro F1 0.743, within ±1 0.839 |
| Saved model | `carvet_smog_model.joblib` (4.8 MB): the full pipeline, re-trained on all 5,124 rows |
| Library versions | scikit-learn 1.9.1, pandas 3.1.1 |

**Limitations:**
- Only 10 model years of data, and the ratings appear to shift between 2017 and 2018.
- Some vehicles with similar specs are rated 3 and others 7, which causes mistakes that are 4 rating steps apart.
- Ratings 2 and 8 have very few examples, so they are predicted less reliably.
- Identical specs sometimes have different ratings (323 groups), so the 7 specs cannot explain everything.
- The model cannot extrapolate to model years after 2026.

**In the web app,** this rating is shown next to the predicted fuel consumption and CO2 from the main model.
````

---

## Rubric links

These steps continue the smog notebook in the same way as the main notebook: one more model and a different way to frame the problem (Step 6), tuning with stratified cross-validation (Step 7), one final evaluation on the held-out test set (Step 8) and a saved model for the web app (Step 9). The explanations of tuning and the XGBoost settings live in the main notebook, and this notebook refers back to them instead of repeating them.
