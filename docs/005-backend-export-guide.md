# Notebook Guide: Export the Files for the CarVet Backend

This guide adds the **backend export** to the main notebook, `CarVet.ipynb`. It builds on [002-fuel-models-tuning-joblib-guide.md](002-fuel-models-tuning-joblib-guide.md) and [004-fuel-time-check-guide.md](004-fuel-time-check-guide.md), so the notebook must already have Steps 6 to 10 and the time-based check in 8.3. The new cells go in **Step 9**: one cell group **after the 9.1 Observation** (before 9.2 saves the model), and new sub-sections **after the 9.4 Observation**, at the end of Step 9. Each block is one notebook cell, in order: **Markdown cell** blocks go in Markdown cells, **Code cell** blocks go in Code cells.

The CarVet backend (a FastAPI web service) loads 4 files made by this notebook:

| File | What it holds |
| :--- | :--- |
| `carvet_fuel_model.joblib` | The fuel consumption pipeline from 9.2 (the backend renames it to `carvet_fuel_v1.joblib`) |
| `carvet_fuel_v1.json` | The **model card**: file hashes, library versions, metrics, CO2 factors, category counts and a reference prediction |
| `carvet_vehicles_v1.csv` | The **search dataset**: every vehicle in the dataset, with its official fuel consumption and CO2 |
| `golden_v1.csv` | 200 test vehicles with the model's prediction, so the backend can check it loads the same model |

The new cells use variables created earlier (`df`, `X`, `X_test`, `errors`, `test_rmse`, `test_mae`, `test_r2`, `tuned_results`, `time_results`, `test_errors`, `final_model`, `model_file`, `new_vehicle`, `co2_table`, `RANDOM_STATE`, and the `joblib`, `json`, `os`, `sklearn` and `xgboost` imports from Step 9), so run the whole notebook from the top first.

**About the numbers:** All numbers come from actually running this code on our dataset, with the notebook's locked environment (`uv sync`: Python 3.14, scikit-learn 1.9.1, XGBoost 3.4.1, pandas 3.1.1, NumPy 2.5.5, SciPy 1.18.1, joblib 1.6.0). For this guide the export **must** be run in the dev container (Linux, with the locked versions), **not in Colab** and not directly on macOS. The equivalence check in 9.5 compares the re-trained model with the DATA440 model file, and the model card records the library versions, so both only work with the exact locked versions. Colab has different versions.

We first ran the guide directly on macOS (Apple Silicon, 8 cores) with these exact versions, and **the equivalence check failed**: from 5.7 on, our numbers differ slightly from the DATA440 outputs, so 9.5 used the fallback and exported the DATA440 model file. The Observation cells below describe that run. The exact versions are not enough: on macOS, `uv` installs the macOS builds of the libraries, and these can give slightly different results from the Linux builds. Our team's run in the **dev container** (Linux, see `README.md`) on the same Mac reproduced DATA440 exactly: the check printed `True` and the re-trained model file had the same SHA-256 as the DATA440 file. So run the export **in the dev container**. Check this first: if your 5.7 table does not show 0.805 for the Decision Tree, you are not reproducing the DATA440 run, and 9.5 will use the fallback.

After **Restart Kernel & Run All**, update every number in the new Observation cells to match **your** output. **Your run is the one that produces the backend files**, so the Observation cells must describe your files, not ours. The cells to check are listed at the end of this guide.

Heading levels follow the main notebook: `###` main steps, `####` sub-sections.

## Before you start: decisions this guide makes

| Decision | Choice | Why |
|---|---|---|
| Re-run or export only | **Re-run the whole notebook** from the top, then export | Every backend file then comes from one run, with the same `df`, `X`, `X_test` and `final_model` in memory |
| Where to run | In the **dev container** (Linux, Python 3.14 and the locked versions in `uv.lock`), **not in Colab** and not directly on macOS | The equivalence check and the library versions in the model card depend on the exact versions, and the macOS builds of the libraries give slightly different results from the Linux builds |
| Keep the DATA440 model | A new cell before 9.2 copies `carvet_fuel_model.joblib` to `carvet_fuel_model.DATA440.joblib` and checks its SHA-256 | 9.2 overwrites the model file. The copy lets 9.5 prove that the re-run made the same model. The copy is not committed (it is in `.gitignore`) |
| Equivalence check | `np.allclose(old.predict(X), final_model.predict(X))` on all 25,822 rows, plus the reference vehicle from 9.3 (5.83 L/100 km, 134 g/km) | Re-training can give a file with a different hash. Equal predictions prove it is the same model |
| If the check fails | Restore the DATA440 file as `carvet_fuel_model.joblib` and export from it. The card then uses the DATA440 metrics and records `allclose: false` | The backend must serve the model we reported in DATA440, never an unchecked one |
| Metrics | Compared with the numbers submitted in DATA440 (CV, test, time-based check, MAE by fuel type). They must match to the printed decimals | Proves the whole run, not only the final model, is the same as DATA440 |
| Search dataset | All 29,215 rows of `df` (with `Model`), one row per unique set of 8 specs (the 7 inputs plus `Model`) | The web app searches real vehicles by name. `Model` was dropped for training (4.1), but users search by it |
| Duplicate specs | Stable sort (`kind="mergesort"`) on model year, make, model, then the other 5 specs. Keep the **first** row, so ties keep the order of the source files. `vehicle_id` = row number from 1 after the sort | Gives the same IDs every time the same data is exported |
| Golden sample | `X_test.sample(n=200, random_state=RANDOM_STATE)` with the unrounded prediction | Test vehicles the backend can predict again to prove it loaded the same model. A fixed seed gives the same 200 rows every run |
| Model card | One JSON file with versions, metrics, CO2 factors, category counts, notes and the reference prediction | The backend reads everything it needs about the model from one reviewed file |
| Category counts | Counted on `X` (the 25,822 training rows) | The backend warns when a user picks a value the model saw fewer than 50 times |
| Hashes last | The SHA-256 of the model, vehicles and golden files is computed in the **last** export cell, after every file is written | A hash computed before a file is written again would be wrong |

**Run time:** the new cells take a few seconds. The whole notebook (Restart Kernel & Run All) took about 2.5 minutes on our 8-core laptop, mostly the tuning cells in Step 7 (about 1 minute each).

**Run it in the dev container:** open the repo in the dev container (see `README.md`), which runs `uv sync` and starts JupyterLab, then open `CarVet.ipynb`. The container shares the repo folder, including `.venv`, with your computer. Do not run `uv` in this folder from macOS: it replaces the Linux packages in `.venv` with macOS ones, and the notebook then fails at its first import with `Importing the numpy C-extensions failed`. If that happens, run `rm -rf .venv && uv sync --locked` in the container terminal and restart JupyterLab.

**Before the run:** `carvet_fuel_model.joblib` in the repo must still be the DATA440 file. If a run already overwrote it, restore it first:
```bash
git checkout -- carvet_fuel_model.joblib
```

---

## Update existing cells first

**1. Table of Contents cell** (near the top). Replace the lines under `9.   Save the Final Model` (from `1. Re-train on all the data` to `5. Download the files`) with:
````markdown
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
````

**2. New cell group before the 9.2 save cell.** Add the 3 cells in [Keep the DATA440 model file](#keep-the-data440-model-file-before-92) after the **9.1 Observation cell** (it starts with `**Observation:** The final model is trained on all 25,822 vehicles`) and before the `#### 9.2. Save the pipeline with joblib` cell. They copy the DATA440 model file before the save cell (`# Save the whole pipeline (preprocessing + model) to one file`) overwrites it.

**3. 9.5 Download.** Delete the 3 cells of the old 9.5: the `#### 9.5. Download the files` Markdown cell, the `# Download both files to your computer (only works in Google Colab)` Code cell and its Observation cell. They come back as **9.10** at the end of Step 9, in [Download the files](#download-the-files-910), and now download every backend file.

**4. Step 10 Summary cell.** Make 2 changes:

Add these rows directly after the `CO2` row:
````markdown
| Equivalence check (9.5) | On our run the re-trained model did **not** match the DATA440 model (`allclose` false), so the DATA440 file (SHA-256 `f18867f9...9d65`) was restored and exported. Reference vehicle: 5.83 L/100 km, 134 g/km |
| Backend files (9.6 to 9.9) | `carvet_fuel_v1.json` (model card with metrics, CO2 factors, category counts and file hashes), `carvet_vehicles_v1.csv` (29,181 vehicles), `golden_v1.csv` (200 test vehicles with predictions) |
````

Replace the `Library versions` row with:
````markdown
| Library versions | Python 3.14, scikit-learn 1.9.1, XGBoost 3.4.1, pandas 3.1.1, NumPy 2.5.5, SciPy 1.18.1, joblib 1.6.0 (locked in `uv.lock`, recorded in the model card) |
````

**5. README.** In `README.md`, add this line to the list of guides under "The `docs/` folder holds ...":
````markdown
- [005](docs/005-backend-export-guide.md): export the model card, search dataset and golden file for the CarVet backend, and check the re-run against the DATA440 model.
````

---

## Keep the DATA440 model file (before 9.2)

These cells go **after the 9.1 Observation cell** and **before `#### 9.2. Save the pipeline with joblib`**.

**Markdown cell**
````markdown
**Before saving: keep the DATA440 model file.** The model file we reported in DATA440 is `carvet_fuel_model.joblib`, with SHA-256 `f18867f934473c3e598a9054683072e82acd0aa99c425de389bef4e99b059d65`. A **SHA-256 hash** is a 64-character fingerprint of a file: if one byte changes, the hash changes.

9.2 overwrites this file with the model we just trained. Training again may give a file with a different hash, even when the model is the same. So before 9.2 runs, we copy the DATA440 file to `carvet_fuel_model.DATA440.joblib` and check the copy's hash. In 9.5 we load the copy and prove that the new model gives the same predictions.

The cell only copies the file if the copy does not exist yet, so running the notebook again does not overwrite the copy with a newer model.
````

**Code cell**
```python
# Keep the DATA440 model file: copy it before 9.2 overwrites carvet_fuel_model.joblib, and check its hash
import hashlib, os, shutil

DATA440_SHA256 = 'f18867f934473c3e598a9054683072e82acd0aa99c425de389bef4e99b059d65'
data440_file   = 'carvet_fuel_model.DATA440.joblib'

def sha256_of(path):
    # SHA-256 of a file, read in 1 MB blocks
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

if not os.path.exists(data440_file):
    assert sha256_of('carvet_fuel_model.joblib') == DATA440_SHA256, \
        'carvet_fuel_model.joblib is not the DATA440 file. Restore it with: git checkout -- carvet_fuel_model.joblib'
    shutil.copyfile('carvet_fuel_model.joblib', data440_file)
    print(f'Copied carvet_fuel_model.joblib to {data440_file}')
else:
    print(f'{data440_file} already exists, not copied again')

assert sha256_of(data440_file) == DATA440_SHA256, f'{data440_file} does not have the DATA440 hash'
print(f'{data440_file} SHA-256: {sha256_of(data440_file)} (matches DATA440)')
```

**Markdown cell**
````markdown
**Observation:** The cell copied `carvet_fuel_model.joblib` to `carvet_fuel_model.DATA440.joblib`, and the copy's SHA-256 is `f18867f934473c3e598a9054683072e82acd0aa99c425de389bef4e99b059d65`, the DATA440 hash. So the DATA440 model is kept safe before 9.2 overwrites `carvet_fuel_model.joblib`. When the notebook runs again, the cell prints that the copy already exists and only checks its hash.
````

---

## New Step 9 sub-sections (9.5 to 9.10)

These cells go **after the 9.4 Observation cell** (the CO2 factor table) and **before `### 10. Summary`**, in place of the old 9.5.

**Markdown cell**
````markdown
#### 9.5. Check the re-run against DATA440

We re-ran the whole notebook, so 9.1 trained the model again and 9.2 saved a new file. Before we export anything for the backend, we must prove that this is the **same model** we reported in DATA440. Comparing file hashes is not enough: the same model can be saved as a file with different bytes. So we compare **predictions**:
- Load the DATA440 copy from before 9.2, after checking that it still has the DATA440 hash.
- Predict all 25,822 rows of `X` with the DATA440 model and with `final_model`. `np.allclose` checks that every pair of predictions is equal (up to tiny rounding differences).
- Predict the reference vehicle from 9.3 again. It must still give 5.83 L/100 km and 134 g/km of CO2.

If the check **passes**, we export from `final_model` and keep the new file. If it **fails** (the re-run trained a different model), the cell restores the DATA440 file as `carvet_fuel_model.joblib` and every export uses the **DATA440 model** instead.
````

**Code cell**
```python
# 9.5 Equivalence check: does the re-trained model give the same predictions as the DATA440 model file?
assert sha256_of(data440_file) == DATA440_SHA256, f'{data440_file} does not have the DATA440 hash'
data440_model = joblib.load(data440_file)

same_model = bool(np.allclose(data440_model.predict(X), final_model.predict(X)))
print(f'Re-run model matches the DATA440 model on all {len(X):,} rows: {same_model}')

if same_model:
    export_model = final_model                    # same model: export from the re-run and keep its new file
else:
    shutil.copyfile(data440_file, model_file)     # fallback: put the DATA440 file back and export from it
    export_model = data440_model
    print(f'FALLBACK: {model_file} restored from {data440_file}. All exports use the DATA440 model.')

# The reference vehicle from 9.3 must still give 5.83 L/100 km and 134 g/km
ref_fuel   = float(export_model.predict(new_vehicle)[0])
ref_factor = co2_table.loc[new_vehicle['Fuel type'].iloc[0], 'g/km per L/100 km (median)']
ref_co2    = round(ref_fuel * ref_factor)
print(f'Reference vehicle: {ref_fuel:.2f} L/100 km, {ref_co2} g/km CO2')
assert f'{ref_fuel:.2f}' == '5.83' and ref_co2 == 134, 'The reference vehicle no longer gives 5.83 / 134'
```

**Markdown cell**
````markdown
**Observation:** In our run the check printed **`False`**: the re-trained model does **not** give the same predictions as the DATA440 model. So the fallback ran: `carvet_fuel_model.joblib` was restored from the DATA440 copy, and every export below uses the DATA440 model. With the DATA440 model, the reference vehicle still gives **5.83 L/100 km** and **134 g/km**, as reported in DATA440. (Our re-trained model predicted 5.82 in 9.3.)

The difference is not in the model settings: the tuned settings in 7.3 are the same. It starts much earlier: even the Decision Tree in 5.7, which has no randomness left once `random_state` is fixed, gives a CV RMSE of 0.798 in our run against 0.805 in DATA440. Our run was directly on macOS. Tree models can choose a different split when two splits are almost equally good, and the tiny rounding differences between the macOS and Linux builds of the libraries decide which one wins. So a re-run only reproduces the DATA440 model in the same environment as the DATA440 run: the dev container.

If your run prints `True`, replace this Observation with: the re-run model gives the same predictions as the DATA440 model on all 25,822 rows, the reference vehicle gives 5.83 L/100 km and 134 g/km, and the exports use the re-run model and its new file.
````

**Markdown cell**
````markdown
Besides the predictions, the run should also give the **same metric tables** as the ones we submitted in DATA440. We collect this run's numbers for the tuned XGBoost (cross-validation from 7.4, test set from 8.1, time-based check from 8.3, MAE by fuel type from 8.2), round them the way they were printed, and compare them with the DATA440 numbers. The model card in 9.8 stores these metrics.

If 9.5 used the fallback, the card uses the DATA440 numbers instead, because the exported model is the DATA440 one.
````

**Code cell**
```python
# 9.5 Compare this run's metric tables with the numbers submitted in DATA440 (same printed decimals)
DATA440_METRICS = {
    'cv'              : {'rmse': 0.626, 'mae': 0.449, 'r2': 0.960},
    'test'            : {'rmse': 0.631, 'mae': 0.442, 'r2': 0.960, 'within_1_0': 0.907},
    'time_check'      : {'rmse': 0.888, 'mae': 0.617, 'r2': 0.900},
    'test_mae_by_fuel': {'D': 0.39, 'E': 0.57, 'N': 0.66, 'X': 0.43, 'Z': 0.45},
}

xgb_cv   = tuned_results.set_index('Model').loc['XGBoost (tuned)']        # 7.4
xgb_time = time_results.loc['XGBoost (tuned)']                            # 8.3
fuel_mae = test_errors['Error'].abs().groupby(test_errors['Fuel type']).mean().round(2)   # 8.2

run_metrics = {
    'cv'        : {'rmse': float(xgb_cv['CV RMSE (mean)']), 'mae': float(xgb_cv['CV MAE (mean)']),
                   'r2'  : float(xgb_cv['CV R² (mean)'])},
    'test'      : {'rmse': round(float(test_rmse), 3), 'mae': round(float(test_mae), 3),
                   'r2'  : round(float(test_r2), 3), 'within_1_0': round(float((errors <= 1.0).mean()), 3)},
    'time_check': {'rmse': float(xgb_time['RMSE (L/100 km)']), 'mae': float(xgb_time['MAE (L/100 km)']),
                   'r2'  : float(xgb_time['R²'])},
    'test_mae_by_fuel': {fuel: float(mae) for fuel, mae in fuel_mae.items()},
}

compare = pd.DataFrame([
    {'Table': table, 'Metric': name, 'DATA440': old, 'This run': run_metrics[table][name]}
    for table, values in DATA440_METRICS.items() for name, old in values.items()
])
compare['Match'] = compare['DATA440'] == compare['This run']
display(compare)

metrics_match = bool(compare['Match'].all())
print('All metrics match DATA440:', metrics_match)
if same_model:
    assert metrics_match, 'Same model but different metrics: check the run before exporting'
card_metrics = run_metrics if same_model else DATA440_METRICS
```

**Markdown cell**
````markdown
**Observation:** Because our model did not match, our metric tables do not match DATA440 either:

| Table | Metric | DATA440 | Our run |
| :--- | :--- | :---: | :---: |
| Cross-validation | RMSE / MAE / R² | 0.626 / 0.449 / 0.960 | 0.627 / 0.450 / 0.960 |
| Test set | RMSE / MAE / R² | 0.631 / 0.442 / 0.960 | 0.634 / 0.444 / 0.960 |
| Test set | Within 1.0 L/100 km | 0.907 | 0.906 |
| Time-based check | RMSE / MAE / R² | 0.888 / 0.617 / 0.900 | 0.901 / 0.623 / 0.896 |
| MAE by fuel type | D / E / N / X / Z | 0.39 / 0.57 / 0.66 / 0.43 / 0.45 | 0.40 / 0.58 / 0.57 / 0.43 / 0.46 |

The differences are small (at most 0.013 RMSE, apart from natural gas, which has only 5 test rows), but they are real. Since the fallback exports the DATA440 model, the card uses the **DATA440** numbers, which describe that model.

If 9.5 printed `True` in your run, every row should match and `All metrics match DATA440` prints `True`. The cell stops with an error if the model matches but a metric does not.
````

**Markdown cell**
````markdown
#### 9.6. Search dataset for the web app

The web app lets a user **search** for a real vehicle (for example "2026 Toyota RAV4") instead of typing the 7 specs, and then shows the official fuel consumption next to the prediction. For this we export a vehicle list from `df`, the full dataset loaded in 1.1 (29,215 rows). We use `df` and not `df_m1`, because `df` still has the `Model` column, which 4.1 dropped for training.

Many rows are repeated: the same vehicle can appear more than once with the same specs (for example two trims). We keep **one row per unique set of 8 specs**: the 7 inputs plus `Model`. When repeated rows have different official values, we keep the **first** one:
1. Sort with a **stable sort** (`kind='mergesort'`) on model year, make, model, then the other 5 specs. A stable sort keeps rows with equal specs in the order they had in the source files.
2. `drop_duplicates(keep='first')` keeps the first of these rows.
3. `vehicle_id` is the row number after the sort, starting at 1. The same data always gives the same IDs.
````

**Code cell**
```python
# 9.6 Search dataset: one row per unique vehicle (7 inputs + Model), with the official Combined and CO2
vehicle_key_cols = ['Model year', 'Make', 'Model', 'Vehicle class', 'Engine size (L)',
                    'Cylinders', 'Transmission', 'Fuel type']
official_cols    = ['Combined (L/100 km)', 'CO2 emissions (g/km)']

vehicles = (df[vehicle_key_cols + official_cols]
            .sort_values(vehicle_key_cols, kind='mergesort')            # stable: ties keep the source order
            .drop_duplicates(subset=vehicle_key_cols, keep='first')
            .reset_index(drop=True))
vehicles.insert(0, 'vehicle_id', range(1, len(vehicles) + 1))

vehicles_file = 'carvet_vehicles_v1.csv'
vehicles.to_csv(vehicles_file, index=False)

# Repeated vehicles whose rows have different official values (the first row was kept)
official_per_vehicle = df.groupby(vehicle_key_cols)[official_cols].nunique()
conflicts = (official_per_vehicle > 1).any(axis=1).sum()

print(f'Rows in df: {len(df):,} | vehicles saved: {len(vehicles):,} | repeated rows removed: {len(df) - len(vehicles):,}')
print(f'Repeated vehicles with different official values (first row kept): {conflicts:,}')
print(f'Saved {vehicles_file} ({os.path.getsize(vehicles_file) / 1e6:.1f} MB)')
print('Columns:', list(vehicles.columns))
display(vehicles.head(3))
```

**Markdown cell**
````markdown
**Observation:** `df` has 29,215 rows. After removing repeated vehicles, **29,181 vehicles** are saved, so only 34 rows were repeats of the same 8 specs. In 28 of these repeated vehicles the rows have different official values (for example two trims with the same specs but different fuel consumption), and the first row in the source order was kept. The file `carvet_vehicles_v1.csv` is 2.0 MB and has the 11 columns the backend expects: `vehicle_id`, the 8 specs and the official `Combined (L/100 km)` and `CO2 emissions (g/km)`. The first rows are the 1995 Acura Integra (A4 and M5) and the Integra GS-R, with `vehicle_id` 1 to 3.

There are many more vehicles here than training rows (29,181 against 25,822), because training removed the rows that became duplicates once `Model` was dropped (4.2). For search we keep them, because they are different vehicles to the user.
````

**Markdown cell**
````markdown
#### 9.7. Golden test vehicles

The backend runs in a different environment from this notebook. To prove it loaded **exactly the same model**, it predicts a fixed set of vehicles and compares the results with the predictions made here. These vehicles are the **golden** set.

We take 200 vehicles from the test set with `sample(n=200, random_state=RANDOM_STATE)`, so the same 200 rows are chosen every run. The file holds the 7 input columns and the model's prediction, **not rounded**, so the backend can compare them closely.
````

**Code cell**
```python
# 9.7 Golden file: 200 test vehicles with the exported model's unrounded prediction
golden = X_test.sample(n=200, random_state=RANDOM_STATE).copy()
golden['prediction'] = export_model.predict(golden).astype(float)   # full precision, not rounded

golden_file = 'golden_v1.csv'
golden.to_csv(golden_file, index=False)

print(f'Saved {golden_file}: {len(golden)} rows')
print('Columns:', list(golden.columns))
print('Fuel types:', golden['Fuel type'].value_counts().to_dict())
print(f"Prediction range: {golden['prediction'].min():.2f} to {golden['prediction'].max():.2f} L/100 km")
```

**Markdown cell**
````markdown
**Observation:** `golden_v1.csv` has 200 rows and 8 columns: the 7 inputs and `prediction`. The sample has 120 regular gasoline (X), 70 premium gasoline (Z), 8 E85 (E), 1 diesel (D) and 1 natural gas (N) vehicles, close to the mix of the whole dataset. The predictions range from 5.19 to 25.11 L/100 km and are stored with full precision (for example `12.557165145874023`), so the backend can check its predictions closely. In our run these are the predictions of the DATA440 model (fallback in 9.5).
````

**Markdown cell**
````markdown
#### 9.8. Model card

A **model card** describes a model in one file: what it predicts, which inputs it needs, how it was trained, how good it is and where it is weak. The backend reads it at start-up and shows parts of it to users. Ours holds:
- the file names, the equivalence check result and the training date,
- the Python and library versions (from the running environment),
- the target, the 7 features, the number of training rows and the algorithm with its settings,
- the metrics from 9.5,
- the CO2 factors from 9.4 (they are part of the output, so they are versioned with the model) and a label for each fuel type,
- `category_counts`: how many of the 25,822 training rows have each value of the 4 categorical features. The backend warns when a user picks a value seen fewer than `low_data_threshold` (50) times,
- notes shown to users (for example that E85 predictions are less accurate) and the reference vehicle from 9.3.

The 3 hashes are left empty (`null`) here. 9.9 fills them in, after every file is written.
````

**Code cell**
```python
# 9.8 Model card: everything the backend needs to know about the model, in one JSON file
import sys, scipy
from datetime import date

DATA440_TRAINED_AT = '2026-11-21'   # date the DATA440 model file was committed, only used by the fallback
card_file = 'carvet_fuel_v1.json'
xgb_params = export_model.named_steps['model'].get_params()
by_fuel = card_metrics['test_mae_by_fuel']

equivalence_check = {'reference_sha256': DATA440_SHA256, 'rows': len(X), 'allclose': same_model}
if not same_model:
    equivalence_check['note'] = 'The re-run model did not match, so the DATA440 model file was restored and used for every export.'

card = {
    'version'          : 'v1',
    'model_file'       : 'carvet_fuel_v1.joblib',      # carvet_fuel_model.joblib, renamed in the backend
    'sha256'           : None,                         # filled in by 9.9
    'equivalence_check': equivalence_check,
    'vehicles_file'    : vehicles_file,
    'vehicles_sha256'  : None,
    'golden_file'      : golden_file,
    'golden_sha256'    : None,
    'trained_at'       : date.today().isoformat() if same_model else DATA440_TRAINED_AT,
    'python'           : f'{sys.version_info.major}.{sys.version_info.minor}',
    'libraries'        : {'scikit-learn': sklearn.__version__, 'xgboost': xgboost.__version__,
                          'pandas': pd.__version__, 'numpy': np.__version__,
                          'scipy': scipy.__version__, 'joblib': joblib.__version__},
    'target'           : 'Combined (L/100 km)',
    'features'         : X.columns.tolist(),
    'training_rows'    : len(X),
    'algorithm'        : (f"XGBRegressor ({xgb_params['n_estimators']} trees, lr {xgb_params['learning_rate']}, "
                          f"depth {xgb_params['max_depth']}, min_child_weight {xgb_params['min_child_weight']}, "
                          f"subsample {xgb_params['subsample']}, colsample_bytree {xgb_params['colsample_bytree']})"),
    'metrics'          : {'note': 'cv and test are from the tuned model trained on the 80% split, before the final '
                                  'refit on all 25,822 rows. time_check trains on years <=2023 and tests on 2024-2026.',
                          **card_metrics},
    'co2_factors'      : {fuel: float(f) for fuel, f in co2_table['g/km per L/100 km (median)'].items()},
    'fuel_labels'      : {'D': 'Diesel', 'E': 'E85', 'N': 'Natural gas', 'X': 'Regular gasoline', 'Z': 'Premium gasoline'},
    'category_counts'  : {col: {value: int(n) for value, n in X[col].value_counts().sort_index().items()}
                          for col in ['Make', 'Vehicle class', 'Transmission', 'Fuel type']},
    'low_data_threshold': 50,
    'notes'            : [{'field': 'fuel_type', 'value': 'E',
                           'msg': f"E85 predictions are less accurate (average error {by_fuel['E']:.2f} vs "
                                  f"{by_fuel['X']:.2f} L/100 km for regular gasoline)."}],
    'reference'        : {'input': {'model_year': 2026, 'make': 'Toyota', 'vehicle_class': 'Sport utility vehicle: Small',
                                    'engine_size_l': 2.5, 'cylinders': 4, 'transmission': 'AV', 'fuel_type': 'X'},
                          'fuel_l_100km': round(ref_fuel, 2), 'co2_g_km': ref_co2},
}

with open(card_file, 'w', encoding='utf-8') as f:
    json.dump(card, f, indent=2, ensure_ascii=False)

print(f'Saved {card_file} (hashes added in 9.9)')
print('Keys:', list(card))
print('Algorithm:', card['algorithm'])
print('Libraries:', card['libraries'])
print('Category counts:', {col: len(counts) for col, counts in card['category_counts'].items()}, 'values')
low = {col: sum(n < card['low_data_threshold'] for n in counts.values()) for col, counts in card['category_counts'].items()}
print('Values seen fewer than 50 times:', low)
```

**Markdown cell**
````markdown
**Observation:** The card has the 22 keys the backend expects, from `version` to `reference`. The algorithm is `XGBRegressor (800 trees, lr 0.05, depth 10, min_child_weight 5, subsample 0.8, colsample_bytree 0.5)`, read from the exported model, and the libraries are scikit-learn 1.9.1, XGBoost 3.4.1, pandas 3.1.1, NumPy 2.5.5, SciPy 1.18.1 and joblib 1.6.0.

`category_counts` lists 56 makes, 17 vehicle classes, 30 transmissions and 5 fuel types. Some values have fewer than 50 training rows, so the backend will warn that a prediction for them is less reliable:
- **Make (10):** SRT (2), INEOS (6), smart (12), Geo (14), Bugatti (15), Hummer (21), Daewoo (41), Eagle (41), Scion (44), Isuzu (45).
- **Transmission (5):** AM5 (3), M4 (3), AM9 (6), AV1 (35), AV10 (42).
- **Fuel type (1):** natural gas, N (34).
- **Vehicle class:** none.

In our run 9.5 used the fallback, so `equivalence_check` has `"allclose": false` with a note, `trained_at` is `2026-11-21` (the DATA440 model) and `metrics` holds the DATA440 numbers. The E85 note says 0.57 against 0.43 L/100 km for regular gasoline. If 9.5 printed `True` in your run, `allclose` is `true`, there is no note and `trained_at` is the date of your run.
````

**Markdown cell**
````markdown
#### 9.9. File hashes (last export cell)

The backend checks the SHA-256 of each file it loads against the hash in the model card, and refuses to start if one is different. So the hashes must describe the **final** files. This is the **last** cell that writes anything: it runs after the model (9.2, or the fallback in 9.5), the search dataset (9.6), the golden file (9.7) and the card (9.8) are written. It computes the 3 hashes and saves them into the card.

If you change any earlier export cell, run the notebook again from the top, so this cell runs last again.
````

**Code cell**
```python
# 9.9 Hash last: SHA-256 of the model, vehicles and golden files, written into the model card
card['sha256']          = sha256_of(model_file)
card['vehicles_sha256'] = sha256_of(vehicles_file)
card['golden_sha256']   = sha256_of(golden_file)

with open(card_file, 'w', encoding='utf-8') as f:
    json.dump(card, f, indent=2, ensure_ascii=False)

for name, key in [(model_file, 'sha256'), (vehicles_file, 'vehicles_sha256'), (golden_file, 'golden_sha256')]:
    print(f'{name:26} {card[key]}')
print(f'Model is the DATA440 file: {card["sha256"] == DATA440_SHA256}')
print(f'Saved {card_file}')
```

**Markdown cell**
````markdown
**Observation:**

| File | SHA-256 |
| :--- | :--- |
| `carvet_fuel_model.joblib` | `f18867f934473c3e598a9054683072e82acd0aa99c425de389bef4e99b059d65` |
| `carvet_vehicles_v1.csv` | `e581eeaf5b0f42c2e4a489e34b23ed43d39b12c0919275d4ce5f402c9432851e` |
| `golden_v1.csv` | `207ecc0ab2427926cb11df261130ebfc01d62864ce566e695b6da8d09a81cca5` |

The model hash is the DATA440 hash, because in our run the fallback restored the DATA440 file. If 9.5 printed `True` in your run, the model hash is the hash of your new file, and `Model is the DATA440 file` prints `False`; that is expected. The card now has all 3 hashes, and the backend refuses to start if a file it loads has a different hash.
````

**Markdown cell**
````markdown
#### 9.10. Download the files

In Colab, files are deleted when the session ends, so we download them. This cell does nothing outside Colab. The backend export must be run locally (see 9.5), so for the backend files this cell is only a fallback.
````

**Code cell**
```python
# Download every file Step 9 wrote (only works in Google Colab)
step9_files = [model_file, 'carvet_co2_factors.json', card_file, vehicles_file, golden_file]
try:
    from google.colab import files
    for name in step9_files:
        files.download(name)
except ImportError:
    print('Not running in Colab: the files are saved next to this notebook:')
    for name in step9_files:
        print(f'  {name} ({os.path.getsize(name) / 1e6:.2f} MB)')
```

**Markdown cell**
````markdown
**Observation:** Outside Colab the cell lists the 5 files Step 9 wrote, next to the notebook: `carvet_fuel_model.joblib` (3.15 MB), `carvet_co2_factors.json`, `carvet_fuel_v1.json` (0.01 MB), `carvet_vehicles_v1.csv` (1.95 MB) and `golden_v1.csv` (0.01 MB). All of them except the CO2 JSON are backend files. The backend does not need the CO2 JSON, because the CO2 factors are now in the model card. In Colab the browser downloads the same 5 files.
````

---

## Copy the files to the backend

Only **your** run produces the backend files. After **Restart Kernel & Run All** passes:

1. Commit `CarVet.ipynb` with its outputs and the 4 export files (`carvet_fuel_model.joblib`, `carvet_fuel_v1.json`, `carvet_vehicles_v1.csv`, `golden_v1.csv`) to this repo. Do not commit `carvet_fuel_model.DATA440.joblib` (`.gitignore` already skips it).
2. Copy the 4 files into the backend repo as `models/v1/`, renaming the model to `carvet_fuel_v1.joblib`. Renaming does not change the hash, so the card's `sha256` still matches. From this repo, with `BACKEND` set to the backend repo folder:
   ```bash
   mkdir -p "$BACKEND/models/v1"
   cp carvet_fuel_model.joblib "$BACKEND/models/v1/carvet_fuel_v1.joblib"
   cp carvet_fuel_v1.json carvet_vehicles_v1.csv golden_v1.csv "$BACKEND/models/v1/"
   shasum -a 256 "$BACKEND/models/v1/carvet_fuel_v1.joblib"   # must equal "sha256" in the card
   ```
3. Open the backend PR that adds `models/v1/`, and name in it the commit SHA of this repo that the files came from.

---

## Done when

- **Restart Kernel & Run All** runs from top to bottom without errors, in the dev container (not Colab, not directly on macOS).
- The equivalence check in 9.5 prints `True` and the reference vehicle gives 5.83 L/100 km and 134 g/km. If it printed `False`, the fallback ran: `carvet_fuel_model.joblib` is the DATA440 file again (9.9 prints `Model is the DATA440 file: True`) and the card has `"allclose": false`.
- Every number in the new and changed Observation cells matches the printed output. The cells to check after your run are:
  - **DATA440 copy (before 9.2):** the copy message and the hash.
  - **9.5 (first Observation):** the equivalence result and the reference prediction.
  - **9.5 (second Observation):** the metric comparison.
  - **9.6:** rows saved, rows removed, the number of repeated vehicles with different official values, the file size and the first rows.
  - **9.7:** the fuel type counts and the prediction range.
  - **9.8:** the number of values per category and the values seen fewer than 50 times.
  - **9.9:** the 3 hashes.
  - **9.10:** the file sizes.
  - **Section 10:** the equivalence check and backend files rows.
- The 4 files are committed to this repo and copied to the backend's `models/v1/` (model renamed to `carvet_fuel_v1.joblib`).
- No em dashes in any new text.

---

## Backend links

Which backend requirement each new cell covers. Section numbers refer to the backend design doc, `docs/superpowers/specs/2026-11-28-backend-design.md` in the backend repo.

| Cell | Backend requirement | Design doc section |
| :--- | :--- | :--- |
| DATA440 copy (before 9.2) | Keep the DATA440 model, hash-checked, before it is overwritten | 15 (Notebook, step 1) |
| 9.5 equivalence check | Prove the re-run made the same model as DATA440 (constraint 4), with the documented fallback | 15 (Notebook, step 3), 6.2 `equivalence_check` |
| 9.5 metric comparison | Metric tables match the DATA440 outputs; the card's `metrics` | 15 (Notebook, step 4), 6.2 `metrics` |
| 9.6 search dataset | `carvet_vehicles_v1.csv`: columns, dedup key, stable `vehicle_id` | 6.3 |
| 9.7 golden file | `golden_v1.csv`: 200 test rows with the unrounded prediction, used by the backend's model check | 15 (Notebook, step 6) |
| 9.8 model card | `carvet_fuel_v1.json`: every key of the card, category counts from the 25,822 training rows | 6.2, 15 (Notebook, step 7) |
| 9.9 file hashes | Hashes computed last and written into the card | 6.2 `sha256`, `vehicles_sha256`, `golden_sha256`; 15 (Notebook, step 8) |
| Copy the files to the backend | `models/v1/` with the model renamed to `carvet_fuel_v1.joblib`; the PR names the notebook commit | 15 (Notebook, step 9, "Source of truth") |
