# Notebook Guide: More Models, Tuning and Saving the Fuel Consumption Model

This guide adds **Steps 6 to 10** to the main notebook, `CarVet.ipynb`. They go **after 5.8 (Step 5 summary)**, at the end of the notebook. Each block is one notebook cell, in order: **Markdown cell** blocks go in Markdown cells, **Code cell** blocks go in Code cells.

The new cells use variables created in Steps 4 and 5 (`df`, `X`, `y`, `X_train`, `X_test`, `y_train`, `y_test`, `preprocessor`, `kfold`, `scoring`, `results`, `RANDOM_STATE`), so run the whole notebook from the top first.

All numbers come from running this code on our dataset (scikit-learn 1.9.1, XGBoost 3.4.1). Your Colab output may differ slightly for the tree models (different library versions). If a number differs, update the markdown to match **your** output.

Heading levels follow the main notebook: `###` main steps, `####` sub-sections.

## Before you start: decisions this guide makes

| Decision | Choice | Why |
|---|---|---|
| Algorithms explained | All 4 used in the notebook: Linear Regression, Decision Tree, Random Forest, XGBoost (6.1) | The assignment asks us to explain how each algorithm works. 5.7 only gives one line per model |
| Default hyperparameters | Printed from the installed libraries, then explained in a table (6.2) | Printing them proves the values match our library versions. XGBoost hides its defaults (`None`), so we read them back from a trained model |
| New model | **XGBoost** (`XGBRegressor`) | Gradient boosting often beats Random Forest on data like ours (a few numbers plus one-hot categories). It is already in `pyproject.toml` and in Colab |
| Models tuned | Random Forest and XGBoost | The two best models in the comparison. Tuning only one would not be a fair comparison |
| Tuning method | `GridSearchCV` for Random Forest (6 combinations), `RandomizedSearchCV` for XGBoost (20 of 432 combinations) | Shows both methods. The XGBoost options are too many to try them all |
| Tuning metric | RMSE, on the same 5 folds as 5.7 | Same metric we used to rank the models in 5.7 |
| Test set | Used **once**, in Step 8, on the chosen model only | Any decision made after looking at the test set would make its score less honest |
| Saved model | The whole `Pipeline` (preprocessing + model), re-trained on all 25,822 rows, saved with `joblib` | The web app can send the 7 raw specs and get a prediction, with no separate encoding step |
| CO2 | Not a model. A fixed factor per fuel type, saved to a small JSON file | As explained in the intro, CO2 is fuel consumption times a near-constant factor |

**Run time:** the two tuning cells (7.2 and 7.3) are the slow part. On our 24-core machine they took about 30 seconds and 1 minute. Free Colab has only 2 CPUs, so expect them to take several times longer there. If it is too slow, lower `n_iter` in 7.3 from 20 to 10.

---

## Update existing cells first

**1. Table of Contents cell** (near the top). Add these lines at the end:
````markdown
6.   The Algorithms and XGBoost
     1. How each algorithm works
     2. Default hyperparameters
     3. Add XGBoost to the comparison
7.   Hyperparameter Tuning
     1. What is hyperparameter tuning?
     2. Tune the Random Forest (grid search)
     3. Tune XGBoost (random search)
     4. Compare the tuned models
8.   Final Test on the Test Set
     1. Test set scores
     2. Where the model makes mistakes
9.   Save the Final Model
     1. Re-train on all the data
     2. Save the pipeline with joblib
     3. Load the file and test a prediction
     4. CO2 factors for the web app
     5. Download the files
10.  Summary
````

**2. 5.7 Observation cell.** The last paragraph says Random Forest is our leading model. Replace that paragraph with:
````markdown
Random Forest is the best of these three models. In Step 6 we explain how each algorithm works, list its default settings and add XGBoost to the comparison. Then in Step 7 we tune the two best models before choosing the final one. Because CO2 is fuel consumption times a fixed factor per fuel type, we can also calculate CO2 from the predicted fuel consumption (9.4).
````

**3. 5.8 Step 5 summary cell.** Change the last row to:
````markdown
| Leading model (Step 5) | Random Forest (CV RMSE 0.671 L/100 km, CV R² 0.955). Steps 6 and 7 replace it with a tuned XGBoost. |
````

**4. CO2 factors in the intro and 2.3.1.** These cells quote the **mean** CO2 factor per fuel type (for example 23.1 for regular gasoline). In 9.4 we save the **median**, which the web app uses. Use the same numbers everywhere, so a reader does not see two sets of factors.

In the **intro cell**, replace `about 23.1 g/km per L/100 km for regular gasoline and 26.9 for diesel` with:
````markdown
about 23.0 g/km per L/100 km for regular gasoline and 27.0 for diesel
````

In the **2.3.1 Observation cell**, replace `(about 23.1 for regular gasoline, 23.2 for premium, 26.9 for diesel, 16.1 for E85 and 18.8 for natural gas)` with:
````markdown
(about 23.0 for regular gasoline, 23.0 for premium, 27.0 for diesel, 16.0 for E85 and 18.9 for natural gas, see 9.4)
````

**5. Code cells with no explanation.** The assignment says every code cell must be explained. These 9 cells in Steps 1 and 4 only have a `#` comment. Add a **Markdown cell directly above** each one. The cells are named by their first line, since cell numbers are not shown in Colab.

Above `# List of all columns` (in 1.3, after `df.info()`):
````markdown
`df.columns` lists the names of all 15 columns. We use these exact names (with units, like `Engine size (L)`) everywhere in the notebook, so it helps to see them once.
````

Above `# Numerical and Categorical features`:
````markdown
We split the columns into two groups by data type. **Numerical** columns hold numbers and can be scaled. **Categorical** columns hold text (like `Make` or `Fuel type`) and must be turned into numbers before a model can use them (one-hot encoding in 4.4). We get 10 numerical and 5 categorical columns.
````

Above `# Discrete features`:
````markdown
Some numerical columns only take a few whole-number values. We call a numerical column **discrete** if it has fewer than 25 different values. This finds 3: `Cylinders`, `CO2 rating` and `Smog rating`. Discrete columns are better shown with count plots or box plots per value than with histograms.
````

Above `# Continuous features`:
````markdown
The other 7 numerical columns are **continuous**: they can take many values (for example `Engine size (L)` or `Combined (L/100 km)`). We show these with histograms and box plots in Step 2.
````

Above `# Descriptive statistics for categorical features` (in 1.4):
````markdown
`describe()` above only covers numbers. For the 5 text columns, `describe(exclude='number')` shows how many different values each one has (`unique`), the most common value (`top`) and how often it appears (`freq`). For example, `Model` has 4,504 different values, which is why we cannot use it as a predictor (4.1).
````

Above `# List unique values for features with less than 100 unique values` (in 1.8):
````markdown
The table above hides the values of columns with more than 10 of them. Here we print the actual values for every column with 10 to 99 different values, so we can check them by eye for typos, odd spellings or impossible values before we clean the data.
````

Above `df_m1.head()   # look at the raw data before cleaning` (in Step 4):
````markdown
We look at the first 5 rows of the working copy before changing anything, so we can compare them with the result after 4.1.
````

Above `# Remove exact duplicates created by dropping 'Model' and the other columns` (in 4.2):
````markdown
`drop_duplicates()` keeps the first copy of each repeated row and removes the others. `reset_index(drop=True)` renumbers the rows from 0 again. This removes 3,393 rows, leaving 25,822.
````

Above `# Inconsistency checks` (in 4.2):
````markdown
Finally we check for two kinds of bad values that `isnull()` cannot find:
- **Text:** extra spaces at the start or end of a category (for example `'Ford '` and `'Ford'`) would be counted as two different makes.
- **Numbers:** engine size, cylinders and fuel consumption can never be 0 or negative, so the smallest value of each column should be above 0.
````

---

## Step 6: The algorithms and XGBoost

**Markdown cell**
````markdown
### 6. The Algorithms and XGBoost

#### 6.1. How each algorithm works

The notebook uses 4 algorithms: the 3 from 5.7 and **XGBoost**, which we add in 6.3. All 4 learn from the same training data: the 7 specs (X) and the combined fuel consumption (y). They are all **regression** algorithms, because they predict a number (L/100 km). They differ in **how** they turn the specs into a prediction.
````

**Markdown cell**
````markdown
##### 6.1.1. Linear Regression

**How it predicts:** it multiplies each feature by a weight and adds them up:

`prediction = b0 + w1 × feature1 + w2 × feature2 + ...`

`b0` is the **intercept** (the starting value), and each `w` is a **weight** (coefficient). After preprocessing, every one-hot column gets its own weight. For example, `Fuel type_E` gets a weight that adds a fixed amount of fuel use for every E85 vehicle.

**How it learns:** it picks the weights that make the **sum of squared errors** (actual minus predicted, squared, added up over all training vehicles) as small as possible. This is called **ordinary least squares**. Our one-hot columns are mostly zeros, so the pipeline stores the data as a **sparse matrix** (only the non-zero values are kept). For sparse data scikit-learn finds these weights with an iterative solver, which improves them step by step until they stop changing (`tol` in 6.2). There is still no randomness: training twice gives exactly the same model.

**Strengths and weaknesses:** it is fast and easy to explain, since each weight tells us how much the prediction changes. But it can only add up **straight-line** effects. It cannot learn on its own that a bigger engine adds more fuel use for E85 than for diesel, or that fuel use flattens out above a certain engine size. This is why it was the weakest model in 5.7 (CV R² 0.883), with a train R² almost the same, which means it is too simple (underfitting), not overfitting.
````

**Markdown cell**
````markdown
##### 6.1.2. Decision Tree

**How it predicts:** it asks a series of yes/no questions about the vehicle, for example "Is `Engine size (L)` ≤ 3.0?", then "Is `Fuel type` E?". Each answer leads down a branch, until the vehicle reaches a **leaf**. The prediction is the **average fuel consumption of the training vehicles in that leaf**.

**How it learns:** it starts with all training vehicles in one group. It tries **every feature and every possible threshold**, and picks the split that reduces the squared error the most (the two new groups are as similar as possible inside). Then it repeats the same search inside each new group, again and again. With the default settings it only stops when a group cannot be split any more, for example when it holds a single vehicle or all its vehicles have the same fuel consumption.

**Strengths and weaknesses:** it learns non-straight patterns and combinations of features (for example, large engine **and** E85) without being told. But a tree that grows until every leaf is pure ends up **memorising** the training data, including its noise. In 5.7 this showed as a train R² of 0.988 against a CV R² of 0.935: a clear sign of **overfitting**. A small change in the data can also give a quite different tree.
````

**Markdown cell**
````markdown
##### 6.1.3. Random Forest

**How it predicts:** it builds **100 decision trees** and predicts the **average** of their 100 predictions.

**How it learns:** if all 100 trees were trained on the same data, they would all be the same tree. So each tree gets a **bootstrap sample**: a random sample of the training rows, of the same size as the training set, drawn **with replacement**. Some vehicles appear 2 or 3 times in a sample and about a third are left out, so every tree sees slightly different data and makes different mistakes. When we average the trees, many of these mistakes cancel out. This method is called **bagging** (bootstrap aggregating).

Many textbooks also say that each split only looks at a random subset of the columns. In scikit-learn's `RandomForestRegressor` the default is `max_features=1.0`, which means every split looks at **all** columns. So with the default settings, the trees differ only because of their bootstrap samples. In 7.2 we try smaller values (0.5 and 0.3), which adds the column randomness too.

**Strengths and weaknesses:** averaging makes it much less likely to overfit than one tree: in 5.7 its gap between train and CV R² was 0.030, against 0.053 for the single Decision Tree. It is also more accurate. But it is slower, its file is bigger, and it is hard to explain one prediction, because it comes from 100 trees. Like every tree model, it cannot predict outside the range it has seen (for example a model year after 2026).
````

**Markdown cell**
````markdown
##### 6.1.4. XGBoost (gradient boosting)

**How it predicts:** it starts from one value close to the average fuel consumption, then **adds** the output of each tree, scaled down by the **learning rate**:

`prediction = start value + learning_rate × (tree 1 + tree 2 + ... + tree 100)`

**How it learns:** the trees are built **one after another**, and each one learns from the mistakes of the trees before it:
1. Start with the same prediction for every vehicle (close to the average).
2. Calculate each vehicle's **error** (actual minus current prediction). These errors are also called **residuals**.
3. Train a small tree to predict these errors, not the fuel consumption itself.
4. Add this tree's predictions, multiplied by the learning rate (0.3 by default), to the current predictions. Every vehicle's error gets a little smaller.
5. Repeat steps 2 to 4 for the next tree, until there are 100 trees.

The name **gradient** boosting comes from step 2: for squared error, the residual is the direction (the negative gradient) in which the prediction must move to reduce the error. XGBoost ("eXtreme Gradient Boosting") is a fast version of this idea with a few extras: it **penalises large leaf values** (regularisation) so no single tree can change the predictions too much, and it groups each feature into 256 bins so it can find splits quickly.

**How it differs from Random Forest:**

| | Random Forest | XGBoost |
| :--- | :--- | :--- |
| Trees are built | Independently (can be built at the same time) | One after another, each fixing the previous errors |
| Each tree | Deep (no depth limit), predicts the fuel consumption | Shallow (depth 6), predicts the remaining error |
| Final prediction | Average of the trees | Start value + sum of the trees × learning rate |
| Main thing it fixes | Overfitting of a single tree (variance) | Errors that are still left after the previous trees (bias) |

**Strengths and weaknesses:** it is often the most accurate algorithm on tables of data like ours. But it has more settings that interact with each other (number of trees, learning rate, depth). Too many trees or a high learning rate can overfit, and a small learning rate needs more trees. So it usually needs tuning (Step 7).
````

**Markdown cell**
````markdown
#### 6.2. Default hyperparameters

A **hyperparameter** is a setting we choose before training, like the number of trees (explained more in 7.1). If we do not set it, the library uses its **default value**. In 5.7 we only changed `random_state` (so the results are the same every run) and `n_jobs` (to use all CPU cores), which do not change how good the model is. So the models in 5.7 used the default settings.

We print the defaults from the installed libraries instead of copying them from a website, because defaults can change between versions. scikit-learn models show them with `get_params()`. XGBoost is different: `get_params()` shows `None` for most settings, which means "use the built-in default". To see the real values, we train one default XGBoost model and read its settings back.
````

**Code cell**
```python
# Default hyperparameters of the 4 algorithms, read from the installed libraries
import json
from xgboost import XGBRegressor

sklearn_defaults = {
    'Linear Regression': LinearRegression(),
    'Decision Tree'    : DecisionTreeRegressor(),
    'Random Forest'    : RandomForestRegressor(),
}
for name, model in sklearn_defaults.items():
    print(f'{name}:')
    for param, value in model.get_params().items():
        print(f'    {param:24} = {value}')
    print()

# XGBoost shows None for most settings in get_params(). None means "use the built-in default",
# so we train a default model once and read the real values back from it.
xgb_default = Pipeline(steps=[('preprocess', preprocessor), ('model', XGBRegressor())])
xgb_default.fit(X_train, y_train)
booster = xgb_default.named_steps['model'].get_booster()
config  = json.loads(booster.save_config())['learner']

# Where the tree settings sit in this config changed between XGBoost versions,
# so we search for the part that holds 'max_depth' instead of using a fixed path.
def find_tree_params(part):
    if isinstance(part, dict):
        if 'max_depth' in part and 'learning_rate' in part:
            return part
        part = list(part.values())
    if isinstance(part, list):
        for item in part:
            found = find_tree_params(item)
            if found:
                return found
    return None

tree_params = find_tree_params(config['gradient_booster'])

print('XGBoost:')
print(f'    {"objective":24} = {config["objective"]["name"]}')
print(f'    {"n_estimators":24} = {booster.num_boosted_rounds()}')
for param in ['learning_rate', 'max_depth', 'min_child_weight', 'subsample',
              'colsample_bytree', 'gamma', 'reg_lambda', 'reg_alpha', 'max_bin']:
    value = tree_params.get(param)
    print(f'    {param:24} = {float(value):g}' if value is not None
          else f'    {param:24} = (not listed in this XGBoost version)')
```
Expected (scikit-learn 1.9.1, XGBoost 3.4.1): Linear Regression `fit_intercept = True`, Decision Tree `max_depth = None` and `min_samples_leaf = 1`, Random Forest `n_estimators = 100` and `max_features = 1.0`, XGBoost `n_estimators = 100`, `learning_rate = 0.3` and `max_depth = 6`.

**Markdown cell**
````markdown
**Observation:** The most important defaults, and what each one means:

**Linear Regression**

| Hyperparameter | Default | What it does |
| :--- | :---: | :--- |
| `fit_intercept` | `True` | Learns the starting value `b0`. With `False` the line would be forced through 0, which makes no sense for fuel use |
| `positive` | `False` | Weights can be negative. With `True` every feature could only increase the prediction |
| `copy_X` | `True` | Works on a copy of the data, so our `X_train` is not changed |
| `tol` | `1e-06` | How precise the weights must be: the solver stops when they change by less than this. It is only used for sparse data, which is our case: after one-hot encoding, the pipeline output is a sparse matrix with 111 columns, mostly zeros |
| `n_jobs` | `None` | Uses 1 CPU core |

Linear Regression has almost nothing to tune. The only way to make it better is to give it better features.

**Decision Tree**

| Hyperparameter | Default | What it does |
| :--- | :---: | :--- |
| `criterion` | `'squared_error'` | How a split is scored: the drop in squared error. This matches our RMSE metric |
| `splitter` | `'best'` | Tries every threshold and keeps the best one. `'random'` would pick random thresholds |
| `max_depth` | `None` | No limit on how many questions deep the tree can grow |
| `min_samples_split` | `2` | Any group with at least 2 vehicles may be split again |
| `min_samples_leaf` | `1` | A leaf may hold a single vehicle, so the tree can make a rule for one vehicle |
| `max_features` | `None` | Every split looks at all columns |
| `max_leaf_nodes` | `None` | No limit on the number of leaves |
| `min_impurity_decrease` | `0.0` | Any split that reduces the error at all is allowed, however small |
| `ccp_alpha` | `0.0` | No pruning (removing weak branches after the tree is grown) |
| `random_state` | `None` | When two splits are equally good, the choice changes every run. We set 42 |

Together, `max_depth=None`, `min_samples_leaf=1` and `ccp_alpha=0.0` mean the tree **grows until it has memorised the training data**. This explains the overfitting we saw in 5.7.

**Random Forest**

It has all the Decision Tree settings above with the same defaults (so each tree also grows fully), plus:

| Hyperparameter | Default | What it does |
| :--- | :---: | :--- |
| `n_estimators` | `100` | Number of trees. More trees give a more stable average, but take longer |
| `bootstrap` | `True` | Each tree is trained on a bootstrap sample (random rows, with replacement) |
| `max_samples` | `None` | Each bootstrap sample has as many rows as the training set |
| `max_features` | `1.0` | Each split looks at 100% of the columns (note: the Decision Tree writes this as `None`) |
| `oob_score` | `False` | Does not score each tree on the rows it left out. We use cross-validation instead |
| `n_jobs` | `None` | Uses 1 CPU core. In 5.7 we set `-1` to use all cores, which is faster but gives the same model |
| `warm_start` | `False` | Every `fit()` builds a new forest from scratch |

**XGBoost**

| Hyperparameter | Default | What it does |
| :--- | :---: | :--- |
| `objective` | `'reg:squarederror'` | The error each new tree tries to reduce: squared error, like the other models |
| `n_estimators` | `100` | Number of trees built one after another |
| `learning_rate` | `0.3` | How much of each tree's correction is added (30%). Smaller values learn more slowly and carefully, but need more trees |
| `max_depth` | `6` | Each tree can ask at most 6 questions, so the trees stay small |
| `min_child_weight` | `1` | The smallest amount of data a leaf must hold. For squared error this is simply the number of vehicles, so 1 allows a leaf for a single vehicle (like `min_samples_leaf=1` above) |
| `subsample` | `1` | Each tree uses 100% of the training rows (no row randomness) |
| `colsample_bytree` | `1` | Each tree uses 100% of the columns (no column randomness) |
| `gamma` | `0` | The smallest error drop needed to make a split. 0 means any improvement is enough |
| `reg_lambda` | `1` | L2 penalty that shrinks the leaf values, so no single tree changes the predictions too much |
| `reg_alpha` | `0` | L1 penalty on the leaf values. Not used by default |
| `max_bin` | `256` | Each numeric feature is grouped into at most 256 bins to find splits faster |

The defaults pull in opposite directions for the two forest-like models:
- **Decision Tree and Random Forest** have **no limits** on how far each tree grows, so they tend to **overfit**.
- **XGBoost** has **limits**: only 100 small trees (depth 6), with a fairly high learning rate (0.3). We will see in 6.3 that this is too simple for our data.

This is why tuning (Step 7) changes `max_features` and `min_samples_leaf` for the Random Forest, and the number of trees, learning rate and depth for XGBoost.
````

**Markdown cell**
````markdown
#### 6.3. Add XGBoost to the comparison

In 5.7 the Random Forest was the best model. Here we add **XGBoost**, explained in 6.1.4.

We test XGBoost twice: with its default settings (100 trees, depth 6, learning rate 0.3, see 6.2), and with more and deeper trees (500 trees, depth 8, learning rate 0.1). Everything else stays the same as in 5.7: the same pipeline, the same 5 folds and the same metrics, so the comparison is fair.
````

**Code cell**
```python
# Add XGBoost to the comparison: same pipeline, same 5 folds, same metrics as 5.7
from xgboost import XGBRegressor

xgb_models = {
    'XGBoost (default)'          : XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1),
    'XGBoost (500 trees, depth 8)': XGBRegressor(n_estimators=500, learning_rate=0.1, max_depth=8,
                                                 random_state=RANDOM_STATE, n_jobs=-1),
}

results_6 = list(results)   # copy the 3 results from 5.7, so re-running this cell does not add rows twice
for name, model in xgb_models.items():
    pipe = Pipeline(steps=[('preprocess', preprocessor), ('model', model)])
    cv = cross_validate(pipe, X_train, y_train, cv=kfold, scoring=scoring, return_train_score=True)
    results_6.append({
        'Model'          : name,
        'CV RMSE (mean)' : -cv['test_RMSE'].mean(),
        'CV RMSE (std)'  : cv['test_RMSE'].std(),
        'CV MAE (mean)'  : -cv['test_MAE'].mean(),
        'CV R² (mean)'   : cv['test_R2'].mean(),
        'Train R² (mean)': cv['train_R2'].mean(),
    })

cv_results_6 = pd.DataFrame(results_6).sort_values('CV RMSE (mean)').round(3)
display(cv_results_6)
```

**Markdown cell**
````markdown
**Observation (5-fold cross-validation on the training set):**

| Model | CV RMSE (L/100 km) | CV MAE (L/100 km) | CV R² | Train R² |
| :--- | :---: | :---: | :---: | :---: |
| XGBoost (500 trees, depth 8) | 0.629 (± 0.008) | 0.447 | 0.960 | 0.978 |
| Random Forest | 0.671 (± 0.010) | 0.459 | 0.955 | 0.985 |
| XGBoost (default) | 0.705 (± 0.010) | 0.524 | 0.950 | 0.961 |
| Decision Tree | 0.805 (± 0.014) | 0.508 | 0.935 | 0.988 |
| Linear Regression | 1.076 (± 0.013) | 0.806 | 0.883 | 0.885 |

- **XGBoost with 500 trees is now the best model.** Its RMSE (0.629) is about 6% lower than the Random Forest's (0.671).
- **XGBoost with the default settings is worse than the Random Forest** (0.705). With only 100 shallow trees (depth 6) and a high learning rate (0.3, see 6.2) it is too simple for this data. Its train R² (0.961) is close to its CV R² (0.950), which is a sign of underfitting, not overfitting. So the settings matter a lot, and we tune them in Step 7.
- XGBoost also overfits less than the Random Forest: its gap between train R² and CV R² is 0.018, against 0.030 for the Random Forest.

The two best models are XGBoost and Random Forest, so we tune both of them.
````

---

## Step 7: Hyperparameter tuning

**Markdown cell**
````markdown
### 7. Hyperparameter Tuning

#### 7.1. What is hyperparameter tuning?

A **hyperparameter** is a setting we choose **before** training, for example the number of trees or how deep each tree may grow. The model does not learn it from the data. In 6.2 we listed the default values; here we look for better ones. **Tuning** means trying different settings and keeping the ones that give the best cross-validation score.

We use two scikit-learn tools:
- **`GridSearchCV`** tries **every combination** in a list. Good when there are only a few combinations.
- **`RandomizedSearchCV`** tries a **fixed number of random combinations**. Good when there are too many combinations to try them all.

Both run 5-fold cross-validation (the same `kfold` as in 5.7) for every combination, on the **training set only**. The test set is still not used. We pass the same 3 metrics as in 5.7 (`scoring`), so every combination gets an RMSE, MAE and R², and choose the best settings by RMSE (`refit='RMSE'`). After the search, the best settings are re-trained on the whole training set automatically, and that model is stored in `best_estimator_`.

In a pipeline, the setting names start with the step name, so `model__max_depth` means "`max_depth` of the `model` step".
````

**Markdown cell**
````markdown
#### 7.2. Tune the Random Forest (grid search)

We try 2 settings that control how much the trees can memorise the training data:
- **`max_features`**: the share of columns each split may look at. Lower values make the trees more different from each other.
- **`min_samples_leaf`**: the smallest number of vehicles allowed in a leaf. Higher values stop the tree from making rules for single vehicles.

That is 3 × 2 = 6 combinations, each tested on 5 folds (30 fits).
````

**Code cell**
```python
# Tune the Random Forest: try every combination in a small grid (GridSearchCV)
import time
from sklearn.model_selection import GridSearchCV

rf_pipe = Pipeline(steps=[('preprocess', preprocessor),
                          ('model', RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1))])

rf_grid = {
    'model__max_features'    : [1.0, 0.5, 0.3],   # share of columns each split may look at
    'model__min_samples_leaf': [1, 2],            # smallest group of vehicles a leaf may hold
}

start = time.time()
rf_search = GridSearchCV(rf_pipe, rf_grid, cv=kfold, scoring=scoring, refit='RMSE',
                         return_train_score=True)
rf_search.fit(X_train, y_train)   # training set only
print(f'Done in {time.time() - start:.0f} s')

rf_table = pd.DataFrame(rf_search.cv_results_)
rf_table = pd.DataFrame({
    'max_features'    : rf_table['param_model__max_features'],
    'min_samples_leaf': rf_table['param_model__min_samples_leaf'],
    'CV RMSE (mean)'  : -rf_table['mean_test_RMSE'],
    'CV RMSE (std)'   : rf_table['std_test_RMSE'],
    'Train RMSE'      : -rf_table['mean_train_RMSE'],
}).sort_values('CV RMSE (mean)').round(3)
display(rf_table)
print('Best Random Forest settings:', rf_search.best_params_)
```

**Markdown cell**
````markdown
**Observation:** The best Random Forest uses `max_features=0.5` and `min_samples_leaf=2`, with a CV RMSE of 0.661 L/100 km (± 0.009). The default settings used in 5.7 (`max_features=1.0`, `min_samples_leaf=1`, see 6.2) are last in this table, at 0.671. So tuning helps, but only a little (about 1.5%). The training RMSE goes up from 0.386 to 0.469, which means the tuned forest memorises the training data less, and that is why it does slightly better on the validation folds.
````

**Markdown cell**
````markdown
#### 7.3. Tune XGBoost (random search)

XGBoost has more settings that matter. The options below give 3 × 2 × 4 × 3 × 2 × 3 = 432 combinations, which would be 2,160 fits with 5 folds. Instead, `RandomizedSearchCV` tries **20 random combinations** (100 fits). `random_state` makes it pick the same 20 every time.

- **`n_estimators`**: number of trees.
- **`learning_rate`**: how much each new tree is allowed to correct. Smaller values need more trees but are often more accurate.
- **`max_depth`**: how deep each tree may grow.
- **`min_child_weight`**: higher values mean each leaf needs more vehicles, like `min_samples_leaf` in the Random Forest.
- **`subsample`** and **`colsample_bytree`**: the share of rows and columns each tree sees. Using less than 100% adds randomness, which helps against overfitting.
````

**Code cell**
```python
# Tune XGBoost: try 20 random combinations from a bigger set of options (RandomizedSearchCV)
from sklearn.model_selection import RandomizedSearchCV

xgb_pipe = Pipeline(steps=[('preprocess', preprocessor),
                           ('model', XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1))])

xgb_options = {
    'model__n_estimators'    : [300, 500, 800],     # number of trees
    'model__learning_rate'   : [0.05, 0.1],         # how much each new tree corrects the previous ones
    'model__max_depth'       : [4, 6, 8, 10],       # how deep each tree may grow
    'model__min_child_weight': [1, 3, 5],           # larger = each leaf needs more vehicles
    'model__subsample'       : [0.8, 1.0],          # share of rows each tree sees
    'model__colsample_bytree': [0.5, 0.7, 1.0],     # share of columns each tree sees
}

start = time.time()
xgb_search = RandomizedSearchCV(xgb_pipe, xgb_options, n_iter=20, cv=kfold,
                                scoring=scoring, refit='RMSE',
                                random_state=RANDOM_STATE, return_train_score=True)
xgb_search.fit(X_train, y_train)   # training set only
print(f'Done in {time.time() - start:.0f} s')

xgb_table = pd.DataFrame(xgb_search.cv_results_)
xgb_table = pd.DataFrame({
    'Settings'      : xgb_table['params'].apply(lambda p: {k.replace('model__', ''): v for k, v in p.items()}),
    'CV RMSE (mean)': -xgb_table['mean_test_RMSE'],
    'CV RMSE (std)' : xgb_table['std_test_RMSE'],
    'Train RMSE'    : -xgb_table['mean_train_RMSE'],
}).sort_values('CV RMSE (mean)').round(3)
with pd.option_context('display.max_colwidth', None):   # show the full settings, only for this table
    display(xgb_table.head(5))
print('Best XGBoost settings:', xgb_search.best_params_)
```

**Markdown cell**
````markdown
**Observation:** The 5 best combinations (out of 20) are shown. The best one is:

| Setting | Value |
| :--- | :---: |
| `n_estimators` | 800 |
| `learning_rate` | 0.05 |
| `max_depth` | 10 |
| `min_child_weight` | 5 |
| `subsample` | 0.8 |
| `colsample_bytree` | 0.5 |

It reaches a CV RMSE of 0.626 L/100 km (± 0.006). The top 5 are all between 0.626 and 0.643, so many different settings work almost equally well, and the result does not depend on one lucky combination. The best settings combine many trees with a small learning rate, and use some randomness (80% of rows and 50% of columns per tree), which keeps overfitting under control.
````

**Markdown cell**
````markdown
#### 7.4. Compare the tuned models

The searches already recorded all 3 metrics for every combination, so we just take the best row of each search and put them side by side. No extra training is needed.
````

**Code cell**
```python
# Compare the best settings of both models side by side (numbers from the searches above, no extra training)
def best_row(search, name):
    r, i = search.cv_results_, search.best_index_
    return {
        'Model'          : name,
        'CV RMSE (mean)' : -r['mean_test_RMSE'][i],
        'CV RMSE (std)'  : r['std_test_RMSE'][i],
        'CV MAE (mean)'  : -r['mean_test_MAE'][i],
        'CV R² (mean)'   : r['mean_test_R2'][i],
        'Train R² (mean)': r['mean_train_R2'][i],
    }

tuned_results = pd.DataFrame([
    best_row(rf_search,  'Random Forest (tuned)'),
    best_row(xgb_search, 'XGBoost (tuned)'),
]).sort_values('CV RMSE (mean)').round(3)
display(tuned_results)
```

**Markdown cell**
````markdown
**Observation:**

| Model | CV RMSE (L/100 km) | CV MAE (L/100 km) | CV R² | Train R² |
| :--- | :---: | :---: | :---: | :---: |
| XGBoost (tuned) | 0.626 (± 0.006) | 0.449 | 0.960 | 0.978 |
| Random Forest (tuned) | 0.661 (± 0.009) | 0.464 | 0.956 | 0.978 |

**We choose the tuned XGBoost as our final model**, because:
- It has the lowest error on all 3 metrics.
- The difference in RMSE (0.035) is about 4 to 6 times larger than the standard deviation across folds (0.006 to 0.009), so it is a real difference and not luck.
- Both models have the same train R² (0.978), so XGBoost is not winning by overfitting more.
- Its saved file is also small (3.2 MB, see 9.2), which matters for the web app.
````

---

## Step 8: Final test on the test set

**Markdown cell**
````markdown
### 8. Final Test on the Test Set

#### 8.1. Test set scores

Now that the model is chosen, we use the test set for the first and only time. The test vehicles were split off in 5.2 and have not been used for any decision so far. If the test score is close to the cross-validation score, our cross-validation gave an honest estimate.
````

**Code cell**
```python
# Final test: the tuned XGBoost (already re-trained on the whole training set by the search)
# predicts the 5,165 test vehicles it has never seen. This is the only time we use the test set.
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

best_model = xgb_search.best_estimator_
y_pred = best_model.predict(X_test)

test_rmse = root_mean_squared_error(y_test, y_pred)
test_mae  = mean_absolute_error(y_test, y_pred)
test_r2   = r2_score(y_test, y_pred)
cv_row    = tuned_results.set_index('Model').loc['XGBoost (tuned)']

display(pd.DataFrame({
    'Cross-validation (train)': [cv_row['CV RMSE (mean)'], cv_row['CV MAE (mean)'], cv_row['CV R² (mean)']],
    'Test set'                : [test_rmse, test_mae, test_r2],
}, index=['RMSE (L/100 km)', 'MAE (L/100 km)', 'R²']).round(3))

# Share of test vehicles predicted within 0.5 and 1.0 L/100 km
errors = (y_test - y_pred).abs()
print(f'Within 0.5 L/100 km: {(errors <= 0.5).mean():.1%}')
print(f'Within 1.0 L/100 km: {(errors <= 1.0).mean():.1%}')
```

**Markdown cell**
````markdown
**Observation:**

| Metric | Cross-validation (train) | Test set |
| :--- | :---: | :---: |
| RMSE (L/100 km) | 0.626 | 0.631 |
| MAE (L/100 km) | 0.449 | 0.442 |
| R² | 0.960 | 0.960 |

The test scores are almost the same as the cross-validation scores, so the model works as well on new vehicles as we expected, and the tuning did not overfit the training set. On the test set:
- The average error is **0.44 L/100 km**.
- **68.4%** of vehicles are predicted within 0.5 L/100 km of the real value, and **90.7%** within 1.0 L/100 km.
- The model explains **96%** of the variation in fuel consumption.
````

**Markdown cell**
````markdown
#### 8.2. Where the model makes mistakes
````

**Code cell**
```python
# Predicted vs actual (left) and error by fuel type (right)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].scatter(y_test, y_pred, alpha=0.3, s=10, edgecolor='none')
lims = [y_test.min(), y_test.max()]
axes[0].plot(lims, lims, color='red', linewidth=1.5, label='Perfect prediction')
axes[0].set_xlabel('Actual Combined (L/100 km)')
axes[0].set_ylabel('Predicted Combined (L/100 km)')
axes[0].set_title('Figure 8.1: Predicted vs Actual (Test Set)')
axes[0].legend()
axes[0].grid(alpha=0.3)

test_errors = pd.DataFrame({'Fuel type': X_test['Fuel type'], 'Error': y_pred - y_test})
sns.boxplot(data=test_errors, x='Fuel type', y='Error', color='lightgreen', ax=axes[1])
axes[1].axhline(0, color='red', linewidth=1)
axes[1].set_ylabel('Predicted minus actual (L/100 km)')
axes[1].set_title('Figure 8.2: Prediction Error by Fuel Type (Test Set)')
axes[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.show()

print(test_errors.assign(AbsError=test_errors['Error'].abs())
      .groupby('Fuel type')['AbsError'].agg(['mean', 'count']).round(2)
      .rename(columns={'mean': 'MAE (L/100 km)', 'count': 'Test rows'}))
```

**Markdown cell**
````markdown
**Observation:**
- **Figure 8.1:** most points are close to the red line. The spread gets wider for vehicles that use a lot of fuel (above about 20 L/100 km), and the very highest values tend to be predicted too low. There are few vehicles like this in the data, so the model has less to learn from.
- **Figure 8.2:** for every fuel type the errors are centred close to 0, so the model does not over- or under-predict one fuel type overall. A few vehicles have large errors (up to about 6 to 7 L/100 km). These are vehicles whose real consumption is unusual for their specs, which the 7 specs cannot explain.
- **Average error by fuel type:** diesel (D) 0.39, regular gasoline (X) 0.43, premium gasoline (Z) 0.45, E85 (E) 0.57 and natural gas (N) 0.66 L/100 km. E85 is harder to predict and has fewer rows (192 in the test set). Natural gas has only 5 test rows, so its number is not reliable.
````

---

## Step 9: Save the final model

**Markdown cell**
````markdown
### 9. Save the Final Model

#### 9.1. Re-train on all the data

The test set has done its job: it told us how good the model is. For the model we deliver, we re-train the **same pipeline with the same settings** on **all 25,822 rows** (training + test), so it learns from every vehicle we have. We do not change any setting at this point.

`clone` makes a fresh, untrained copy of the pipeline with the same settings.
````

**Code cell**
```python
# Re-train the chosen model on ALL 25,822 rows (train + test), with the settings picked in Step 7
from sklearn.base import clone

final_model = clone(best_model)   # same pipeline and settings, not trained yet
final_model.fit(X, y)
print('Final model trained on', len(X), 'rows')
```
Expected: `Final model trained on 25822 rows`

**Markdown cell**
````markdown
**Observation:** The final model is trained on all 25,822 vehicles: 20,657 from the training set and the 5,165 test vehicles. It uses exactly the settings chosen in Step 7, so the test scores in Step 8 remain our honest estimate of how well it works on new vehicles. We cannot score it on the test set again, because it has now seen those vehicles.
````

**Markdown cell**
````markdown
#### 9.2. Save the pipeline with joblib

`joblib` saves a Python object to a file, so it can be loaded later without training again. We save the **whole pipeline**, so the file contains both the preprocessing (scaler and one-hot encoder) and the XGBoost model. The web app only needs to send the 7 raw specs.

`compress=3` makes the file smaller. We also print the library versions: a joblib file should be loaded with the **same versions** of scikit-learn and XGBoost, otherwise it may fail to load or give different results.
````

**Code cell**
```python
# Save the whole pipeline (preprocessing + model) to one file
import joblib, os, sklearn, xgboost

model_file = 'carvet_fuel_model.joblib'
joblib.dump(final_model, model_file, compress=3)

print(f'Saved {model_file} ({os.path.getsize(model_file) / 1e6:.1f} MB)')
print('Versions used (install the same ones in the web app):')
print('  scikit-learn', sklearn.__version__)
print('  xgboost     ', xgboost.__version__)
print('  pandas      ', pd.__version__)
```

**Markdown cell**
````markdown
**Observation:** The file `carvet_fuel_model.joblib` is 3.2 MB. It was made with scikit-learn 1.9.1, XGBoost 3.4.1 and pandas 3.1.1. The web app must install these same versions.
````

**Markdown cell**
````markdown
#### 9.3. Load the file and test a prediction

To check the file, we load it back and predict the fuel consumption of one vehicle, entered the same way the web app would send it: a table with the 7 spec columns, with the same names and the same kind of values as in the dataset.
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

print(f'Predicted Combined: {loaded_model.predict(new_vehicle)[0]:.2f} L/100 km')

# The loaded model must give exactly the same predictions as the one in memory
same = np.allclose(loaded_model.predict(X_test), final_model.predict(X_test))
print('Loaded model matches the trained model:', same)
```

**Markdown cell**
````markdown
**Observation:** The loaded model predicts **5.83 L/100 km** for a 2026 Toyota small SUV with a 2.5 L 4-cylinder engine, continuously variable transmission (AV) and regular gasoline. The 2026 Toyota RAV4 AWD versions with these specs are rated between 5.5 and 6.2 L/100 km, so the prediction is reasonable. The loaded model gives exactly the same predictions as the model in memory, so the file works.

Notes for the web app:
- Column names and category values must match the dataset exactly (for example `'Sport utility vehicle: Small'`, not `'SUV: Small'`). An unknown category does not cause an error (`handle_unknown='ignore'`), but the prediction will be less accurate.
- The model was trained on model years 1995 to 2026. Tree models cannot extrapolate, so a 2027 vehicle will be predicted like a 2026 one.
````

**Markdown cell**
````markdown
#### 9.4. CO2 factors for the web app

We promised CO2 as a second output in Phase 1. We do not need a model for it: in 2.3.1 we saw that CO2 divided by fuel consumption is almost constant for each fuel type. Here we calculate that factor from the dataset and save it to a small JSON file, so the web app can calculate **CO2 = predicted fuel consumption × factor**.
````

**Code cell**
```python
# CO2 per litre for each fuel type, so the web app can turn predicted fuel use into CO2
co2_factors = (df['CO2 emissions (g/km)'] / df['Combined (L/100 km)']).groupby(df['Fuel type'])
co2_table = co2_factors.agg(['median', 'std', 'count']).round(2)
co2_table.columns = ['g/km per L/100 km (median)', 'Std', 'Rows']
display(co2_table)

import json
with open('carvet_co2_factors.json', 'w') as f:
    json.dump(co2_table['g/km per L/100 km (median)'].to_dict(), f, indent=2)

# Example: CO2 for the vehicle in 9.3, using the factor for ITS fuel type
fuel_pred = loaded_model.predict(new_vehicle)[0]
fuel_type = new_vehicle['Fuel type'].iloc[0]
factor = co2_table.loc[fuel_type, 'g/km per L/100 km (median)']
print(f'{fuel_pred:.2f} L/100 km x {factor} (fuel type {fuel_type}) = {fuel_pred * factor:.0f} g/km CO2')
```

**Markdown cell**
````markdown
**Observation:**

| Fuel type | CO2 factor (g/km per L/100 km) | Std | Rows |
| :--- | :---: | :---: | :---: |
| D (diesel) | 26.95 | 0.23 | 524 |
| E (E85) | 16.01 | 0.31 | 1,104 |
| N (natural gas) | 18.89 | 0.34 | 39 |
| X (regular gasoline) | 23.02 | 0.22 | 15,785 |
| Z (premium gasoline) | 23.03 | 0.24 | 11,763 |

The standard deviations are tiny (0.22 to 0.34), which confirms that CO2 is fuel consumption times a fixed factor. The code looks up the factor for the vehicle's own fuel type. For the example vehicle (regular gasoline, X): 5.83 L/100 km × 23.02 = **134 g/km of CO2**. A diesel vehicle would use 26.95 instead. The factors are saved in `carvet_co2_factors.json`.

We use the **median** rather than the mean because a few vehicles have an unusually high ratio, which pulls the mean up slightly (for example 23.14 instead of 23.02 for regular gasoline). The median is not affected by these few vehicles. The intro and 2.3.1 quote the same medians, rounded to one decimal.
````

**Markdown cell**
````markdown
#### 9.5. Download the files

In Colab, files are deleted when the session ends, so we download them. This cell does nothing outside Colab.
````

**Code cell**
```python
# Download both files to your computer (only works in Google Colab)
try:
    from google.colab import files
    files.download(model_file)
    files.download('carvet_co2_factors.json')
except ImportError:
    print('Not running in Colab: the files are saved next to this notebook.')
```

**Markdown cell**
````markdown
**Observation:** In Colab the browser downloads 2 files: `carvet_fuel_model.joblib` (the pipeline) and `carvet_co2_factors.json` (the CO2 factors). These are the only 2 files the web app needs, together with the library versions printed in 9.2. Outside Colab the `ImportError` is caught and the cell only prints a message, so the notebook still runs from top to bottom without an error.
````

---

## Step 10: Summary

**Markdown cell**
````markdown
### 10. Summary

| Item | Result |
| :--- | :--- |
| Models compared | Linear Regression, Decision Tree, Random Forest, XGBoost (how each one works: 6.1) |
| Default hyperparameters | Printed from the libraries and explained in 6.2 (for example Random Forest 100 fully grown trees, XGBoost 100 trees of depth 6 with learning rate 0.3) |
| Tuning | `GridSearchCV` (Random Forest, 6 combinations) and `RandomizedSearchCV` (XGBoost, 20 combinations), 5-fold CV on the training set |
| Final model | XGBoost: 800 trees, learning rate 0.05, max depth 10, min child weight 5, subsample 0.8, colsample by tree 0.5 |
| Cross-validation (train) | RMSE 0.626, MAE 0.449 L/100 km, R² 0.960 |
| Test set (used once) | RMSE 0.631, MAE 0.442 L/100 km, R² 0.960 |
| Within 1.0 L/100 km (test) | 90.7% of vehicles |
| Saved model | `carvet_fuel_model.joblib` (3.2 MB): the full pipeline, re-trained on all 25,822 rows |
| CO2 | Predicted fuel consumption × factor per fuel type (`carvet_co2_factors.json`) |
| Library versions | scikit-learn 1.9.1, XGBoost 3.4.1, pandas 3.1.1 |

**Limitations:**
- The 7 specs cannot tell apart vehicles with the same specs but different technology (for example, a hybrid and a non-hybrid with the same engine), so some vehicles have large errors.
- Vehicles with very high fuel consumption, E85 and natural gas have fewer rows, so their predictions are less accurate.
- The model cannot extrapolate to model years after 2026.
````

---

## Rubric links

How this guide covers the model development assignment:

| Criterion | Marks | Where |
| :--- | :---: | :--- |
| 3 machine learning models with 3 different algorithms | /20 | 4 algorithms: Linear Regression, Decision Tree and Random Forest (5.7), XGBoost (6.3) |
| All code cells explained | /5 | Every code cell in Steps 6 to 9 has a markdown cell before it that explains what it does and why, and a markdown cell after it that explains the output. Item 5 in "Update existing cells first" adds the missing explanations in Steps 1 and 4 |
| Working of each algorithm explained | /10 | 6.1.1 to 6.1.4: how each algorithm predicts, how it learns, its strengths and weaknesses, and a Random Forest vs XGBoost table |
| Default hyperparameters with detailed explanation | /5 | 6.2: printed from the installed libraries, with a table per algorithm explaining each default and how it links to the 5.7 and 6.3 results |

These steps also go beyond the Phase 2 items covered in Steps 1 to 5: they compare one more model (6.3), tune the two best models with cross-validation (Step 7), evaluate the final model once on the held-out test set (Step 8) and save it for the web app (Step 9). The test set is used only once, after all decisions are made, which is the reason given in 5.4 for keeping it aside.
