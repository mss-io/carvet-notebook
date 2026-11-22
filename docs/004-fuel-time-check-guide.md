# Notebook Guide: Time-Based Check on Newer Vehicles

This guide adds a time-based check (**8.3**) to the main notebook, `CarVet.ipynb`. It builds on [002-fuel-models-tuning-joblib-guide.md](002-fuel-models-tuning-joblib-guide.md), so the notebook must already have Steps 6 to 10. Each block is one notebook cell, in order: **Markdown cell** blocks go in Markdown cells, **Code cell** blocks go in Code cells.

The new cells use variables created earlier (`df_m1`, `X`, `X_train`, `X_test`, `y_train`, `y_test`, `rf_search`, `best_model`, `y_pred`, and the metric functions imported in 8.1), so run the whole notebook from the top first.

**About the numbers:** All numbers come from running this code on our dataset in the notebook (scikit-learn 1.9.1, XGBoost 3.4.1), where 8.1 gives a test RMSE of 0.631. XGBoost results can vary slightly between machines, so if you run it somewhere else (for example Colab), your numbers may differ a little. After **Restart Kernel & Run All**, update every number in the new Observation cells to match **your** output. The cells to check are listed at the end of this guide.

Heading levels follow the main notebook: `###` main steps, `####` sub-sections.

## Before you start: decisions this guide makes

| Decision | Choice | Why |
|---|---|---|
| Time-based check | Train on model years up to 2023, test on 2024 to 2026 | CarVet's real job is predicting newer vehicles, so we test the model the way it will be used |
| Models in the time check | Tuned XGBoost and tuned Random Forest, same settings as Step 7 | Checks whether the model choice from Step 7 still holds on a harder test |
| 5.2 test set | Not used again for any decision. 8.3 only re-uses the 8.1 predictions to group the errors | The 8.1 score stays our one official test score |
| Model | Not changed | 8.3 is a check only. The delivered model is still the tuned XGBoost from Step 7, saved in Step 9 |

**Run time:** 8.3 trains 2 models (the tuned XGBoost and the tuned Random Forest) once each, which takes much less time than the tuning cells in Step 7.

---

## Update existing cells first

**1. Table of Contents cell** (near the top). Under `8.   Final Test on the Test Set`, add a third line:
````markdown
     3. Test on newer vehicles (time-based check)
````

**2. Section 10 Summary cell.** Make 2 changes:

Add this row directly after the `Test set (used once)` row:
````markdown
| Time-based check (train ≤2023, test 2024–2026) | RMSE 0.888, MAE 0.617 L/100 km, R² 0.900 (Random Forest: RMSE 0.932). The more honest estimate for new vehicles |
````

Add this line at the end of **Limitations**:
````markdown
- On newer vehicles (time-based check in 8.3) the error is higher than on the random test set (RMSE 0.888 against 0.631), and it grows for each year after the training data (0.803 for 2024, 0.953 for 2026). The model should be checked and re-trained when new model years are released.
````

**3. README.** In `README.md`, add this line to the list of guides under "The `docs/` folder holds ...":
````markdown
- [004](docs/004-fuel-time-check-guide.md): a time-based check of the final model on newer vehicles (train on model years up to 2023, test on 2024 to 2026).
````

---

## Time-based check (8.3)

These cells go **after the 8.2 Observation cell** and **before `### 9. Save the Final Model`**. They do not change the model.

**Markdown cell**
````markdown
#### 8.3. Test on newer vehicles (time-based check)

The split in 5.2 is **random**: vehicles from every model year are mixed into both sets. Many vehicles are near copies of each other (the same specs, but a different model year or trim), so the test set holds vehicles that are very similar to ones the model trained on. This can make the score look better than real use.

CarVet's real job is different: a user enters a **new** vehicle, usually from a model year the model has not seen. So here we also test the model the way it will be used:
- **Train** on vehicles from model years **1995 to 2023**.
- **Test** on vehicles from model years **2024 to 2026**.

We use the same pipelines and settings as the tuned XGBoost and the tuned Random Forest from Step 7, so we can see whether the model choice still holds.

This is a **separate check**. It does not replace the 8.1 score, and it does not use the 5.2 test set again. It only shows how well the model works on vehicles from newer years.
````

**Code cell**
```python
# 8.3 Time-based check: train on older vehicles (model year 2023 or earlier), test on newer ones (2024 to 2026)
# Uses the clean data df_m1 from Step 4. The 5.2 test set is not used here.
from sklearn.base import clone

target   = 'Combined (L/100 km)'
time_old = df_m1[df_m1['Model year'] <= 2023]
time_new = df_m1[df_m1['Model year'] >= 2024]
X_old, y_old = time_old.drop(columns=[target]), time_old[target]
X_new, y_new = time_new.drop(columns=[target]), time_new[target]
print(f'Older vehicles (train, 1995 to 2023): {len(X_old):,} rows')
print(f'Newer vehicles (test, 2024 to 2026) : {len(X_new):,} rows')

# Same pipelines and settings as the tuned models from Step 7, but trained only on the older rows
time_models = {
    'XGBoost (tuned)'      : clone(best_model),
    'Random Forest (tuned)': clone(rf_search.best_estimator_),
}
time_rows, time_preds = [], {}
for name, model in time_models.items():
    model.fit(X_old, y_old)
    pred = model.predict(X_new)
    time_preds[name] = pred
    time_rows.append({
        'Model'                : name,
        'RMSE (L/100 km)'      : root_mean_squared_error(y_new, pred),
        'MAE (L/100 km)'       : mean_absolute_error(y_new, pred),
        'R²'                   : r2_score(y_new, pred),
        'Mean error (L/100 km)': (pred - y_new).mean(),   # predicted minus actual: above 0 = predicts too high
    })
time_results = pd.DataFrame(time_rows).set_index('Model').round(3)
display(time_results)

# RMSE of the XGBoost model for each newer model year
xgb_time_err = pd.DataFrame({'Model year': X_new['Model year'],
                             'Squared error': (time_preds['XGBoost (tuned)'] - y_new) ** 2})
print('XGBoost RMSE by model year:')
print((xgb_time_err.groupby('Model year')['Squared error'].mean() ** 0.5).round(3))
```
Expected: `23,955` older rows and `1,867` newer rows. XGBoost RMSE about 0.89, Random Forest about 0.93.

**Markdown cell**
````markdown
**Observation:** The older vehicles give 23,955 training rows and the newer vehicles give 1,867 test rows.

| Model | RMSE (L/100 km) | MAE (L/100 km) | R² | Mean error (L/100 km) |
| :--- | :---: | :---: | :---: | :---: |
| XGBoost (tuned) | 0.888 | 0.617 | 0.900 | -0.035 |
| Random Forest (tuned) | 0.932 | 0.635 | 0.889 | -0.040 |

| Model year | XGBoost RMSE (L/100 km) |
| :---: | :---: |
| 2024 | 0.803 |
| 2025 | 0.916 |
| 2026 | 0.953 |

- **XGBoost still has the lowest error**, so the model choice from Step 7 holds on this harder test too.
- **The error is clearly higher than in 8.1** (RMSE 0.888 against 0.631, MAE 0.617 against 0.442). About 0.89 L/100 km is the more honest estimate of how far off the model is for a **new** vehicle. The 8.1 score remains our official test score, because the test set was chosen before any decision was made.
- **The mean error is close to 0** (-0.035 L/100 km). The model predicts newer vehicles slightly too low on average, but the bias is small: most of the error comes from the spread, not from a constant offset.
- **The error grows for each year further from the training data**: 0.803 for 2024, 0.916 for 2025 and 0.953 for 2026. This is probably because newer vehicles use technology (for example hybrids or more efficient transmissions) that the 7 inputs cannot see. This is **model drift**: a model gets worse over time as new vehicles differ from the ones it learned from. As covered in ARTI409, a deployed model must be **monitored** and **re-trained** when new data arrives. For CarVet, that means re-training each time Natural Resources Canada publishes a new model year.
````

**Markdown cell**
````markdown
Why does the random split look so much better? One idea is that the model simply remembers vehicles whose exact specs it saw in training. To test this, we split the 8.1 test vehicles into two groups:
- **Specs also in training:** the exact same 7 specs appear in at least one training row.
- **New spec combination:** no training row has these 7 specs.

This only re-uses the predictions from 8.1. No new model is trained and no decision is changed.
````

**Code cell**
```python
# Random split from 5.2: compare test vehicles whose exact 7 specs also appear in training with new spec combinations
# Uses the 8.1 predictions (y_pred). No new model is trained and no decision is changed.
spec_cols = X.columns.tolist()   # the 7 specs

def spec_key(frame):
    # Join the 7 specs into one text key, so identical vehicles get the same key
    return frame[spec_cols].astype(str).agg(' | '.join, axis=1)

seen_specs = spec_key(X_test).isin(set(spec_key(X_train))).to_numpy()

for label, mask in [('Specs also in training', seen_specs), ('New spec combination', ~seen_specs)]:
    rmse = root_mean_squared_error(y_test[mask], y_pred[mask])
    mae  = mean_absolute_error(y_test[mask], y_pred[mask])
    print(f'{label:23}: {mask.sum():5,} rows ({mask.mean():.1%}) | RMSE {rmse:.3f} | MAE {mae:.3f} L/100 km')

# How many training spec combinations appear with more than one fuel consumption value?
train_df = X_train.assign(**{target: y_train})
conflict_groups = (train_df.groupby(spec_cols)[target].nunique() > 1).sum()
print(f'\nSpec combinations in training with more than one fuel consumption value: {conflict_groups:,}')
```
Expected: about 45% of test rows have specs also in training, with a **higher** RMSE (about 0.75) than the new spec combinations (about 0.51).

**Markdown cell**
````markdown
**Observation:**

| Test rows (8.1) | Rows | RMSE (L/100 km) | MAE (L/100 km) |
| :--- | :---: | :---: | :---: |
| Specs also in training | 2,335 (45.2%) | 0.754 | 0.553 |
| New spec combination | 2,830 (54.8%) | 0.507 | 0.351 |

The result is the **opposite** of "the model remembers vehicles it has seen". Test vehicles whose exact specs are in training have a **higher** error (0.754) than vehicles with a new spec combination (0.507).

The reason is that 3,961 spec combinations in the training set appear with **more than one** fuel consumption value. These are vehicles with identical specs but different results, for example different trims, a hybrid and a non-hybrid version, or 2WD and AWD versions of the same model. The 7 inputs cannot tell them apart, so the best the model can do is predict their average. Much of the remaining error comes from these vehicles, and no amount of tuning can fix it, because the information is not in the inputs.

So the random split looks better mainly because its test vehicles come from the **same years** as the training vehicles, not because of exact copies. Separating these vehicles would need more inputs than the 7 specs, such as drivetrain or hybrid status, which this dataset does not record reliably.
````

---

## Done when

- **Restart Kernel & Run All** runs from top to bottom without errors.
- Every number in the new and changed Observation cells matches the printed output. The cells to check after your run are:
  - **8.3 (first Observation):** row counts, both model rows and the RMSE by model year.
  - **8.3 (second Observation):** seen-spec and new-spec rows, RMSE and MAE, and the 3,961 conflicting groups.
  - **Section 10:** the time-based row and the Limitations line.
- The Section 10 summary includes the time-based check numbers.
- No em dashes in any new text.
