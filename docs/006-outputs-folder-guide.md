# Notebook Guide: Save the Notebook's Files in `outputs/`

This guide moves every file that `CarVet.ipynb` writes into one folder, `outputs/`, instead of the repo's top folder. It builds on [005-backend-export-guide.md](005-backend-export-guide.md), so the notebook must already have the 005 cells (the DATA440 copy before 9.2 and sections 9.5 to 9.10). Apply this guide **after 005 and before the export run**, so the export run writes its files straight into `outputs/`.

Only Step 9 writes files, and `CarVet_smog.ipynb` writes none, so only Step 9 cells change. Each block is one notebook cell: **Markdown cell** blocks go in Markdown cells, **Code cell** blocks go in Code cells. "Replace the cell that starts with ..." means: select that cell, delete all of its text and paste the new block.

After this guide the repo looks like this:

```text
CarVet.ipynb
CarVet_smog.ipynb
outputs/
  carvet_fuel_model.joblib            # the model (DATA440 file, or the re-run's file if 9.5 passes)
  carvet_co2_factors.json             # CO2 factors (DATA440 web app file)
  carvet_fuel_v1.json                 # model card (backend)
  carvet_vehicles_v1.csv              # search dataset (backend)
  golden_v1.csv                       # golden test vehicles (backend)
  carvet_fuel_model.DATA440.joblib    # backup made by the cell before 9.2, not committed
```

**About the numbers:** this guide changes only **where** files are saved, not what is in them. The model, the hashes, the row counts and every metric stay the same, because a file's SHA-256 depends only on its content, not on its folder. We checked this by applying the guide to a copy of the notebook and running it from the top: every number printed in Step 9 was the same as before, only the paths changed.

Heading levels follow the main notebook: `###` main steps, `####` sub-sections.

## Before you start: decisions this guide makes

| Decision | Choice | Why |
|---|---|---|
| Folder name | **`outputs/`** | Says exactly what is inside: everything the notebook writes. It is a common name in notebook projects, and it is not tied to one user of the files (the CO2 JSON is for the DATA440 web app, the other files are for the backend) |
| Names we did not pick | `models/` (most files are not models), `artifacts/` (less clear to new readers), `export/v1/` (looks like the backend's `models/v1/`, so readers may think the files are already renamed for the backend) | |
| Layout | **Flat**, no `v1/` subfolder | The file names already carry the version (`_v1`). The backend's `models/v1/` folder is the backend's own layout, made by the copy step |
| One setting | `OUTPUT_DIR = 'outputs'`, set in the **first** cell that touches a file (the DATA440 copy before 9.2) | One place to change the folder. Every later cell builds its path with `os.path.join(OUTPUT_DIR, ...)` |
| Names inside the model card | Stay **plain file names** (`carvet_vehicles_v1.csv`, not `outputs/carvet_vehicles_v1.csv`) | The backend finds the files next to the card and refuses to start if a name in the card has a folder in it. So 9.6 and 9.7 keep the name (`vehicles_file`, `golden_file`) and add a separate path (`vehicles_path`, `golden_path`). 9.8 checks this with an `assert` |
| Files already in git | Move them with **`git mv`** | Git keeps their history, and the DATA440 model keeps its hash (`f18867f9...9d65`), so the check before 9.2 still passes |
| Guides 002 to 005 | **Not changed** | They describe the notebook at the time they were written, like the earlier guides. This guide lists what changes |

**Run time:** the changed cells take the same time as before. Moving the files takes a second.

---

## Move the files first

Before you change any cell, move the 2 files that are already committed, in the notebook folder:

```bash
mkdir -p outputs
git mv carvet_fuel_model.joblib carvet_co2_factors.json outputs/
shasum -a 256 outputs/carvet_fuel_model.joblib   # must still be f18867f934473c3e598a9054683072e82acd0aa99c425de389bef4e99b059d65
```

If an earlier run left `carvet_fuel_model.DATA440.joblib` or the 3 backend files (`carvet_fuel_v1.json`, `carvet_vehicles_v1.csv`, `golden_v1.csv`) in the top folder, delete them. The export run makes them again inside `outputs/`.

In `.gitignore`, replace the 005 lines:

````text
# Backup of the DATA440 model, made by the 005 export guide (not committed)
carvet_fuel_model.DATA440.joblib
````

with:

````text
# Backup of the DATA440 model, made by the cell before 9.2 (005 and 006 guides, not committed)
outputs/carvet_fuel_model.DATA440.joblib
````

In `README.md`, add this line to the list of guides, after the 005 line:

````markdown
- [006](docs/006-outputs-folder-guide.md): save every file the notebook writes in the `outputs/` folder.
````

---

## Before 9.2: the DATA440 copy cells

**1.** Replace the Markdown cell that starts with `**Before saving: keep the DATA440 model file.**` with:

**Markdown cell**
````markdown
**Before saving: keep the DATA440 model file.** Every file this notebook writes goes into the `outputs/` folder, set once here as `OUTPUT_DIR`. The model file we reported in DATA440 is `outputs/carvet_fuel_model.joblib`, with SHA-256 `f18867f934473c3e598a9054683072e82acd0aa99c425de389bef4e99b059d65`. A **SHA-256 hash** is a 64-character fingerprint of a file: if one byte changes, the hash changes.

9.2 overwrites this file with the model we just trained. Training again may give a file with a different hash, even when the model is the same. So before 9.2 runs, we copy the DATA440 file to `outputs/carvet_fuel_model.DATA440.joblib` and check the copy's hash. In 9.5 we load the copy and prove that the new model gives the same predictions.

The cell only copies the file if the copy does not exist yet, so running the notebook again does not overwrite the copy with a newer model.
````

**2.** Replace the Code cell that starts with `# Keep the DATA440 model file:` with:

**Code cell**
```python
# Keep the DATA440 model file: copy it before 9.2 overwrites it, and check its hash
import hashlib, os, shutil

OUTPUT_DIR = 'outputs'                      # every file this notebook writes goes into this folder
os.makedirs(OUTPUT_DIR, exist_ok=True)

DATA440_SHA256 = 'f18867f934473c3e598a9054683072e82acd0aa99c425de389bef4e99b059d65'
model_file     = os.path.join(OUTPUT_DIR, 'carvet_fuel_model.joblib')          # 9.2 saves the model here
data440_file   = os.path.join(OUTPUT_DIR, 'carvet_fuel_model.DATA440.joblib')

def sha256_of(path):
    # SHA-256 of a file, read in 1 MB blocks
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

if not os.path.exists(data440_file):
    assert os.path.exists(model_file), \
        f'{model_file} not found. Move the DATA440 model into {OUTPUT_DIR}/ first (guide 006)'
    assert sha256_of(model_file) == DATA440_SHA256, \
        f'{model_file} is not the DATA440 file. Restore it with: git checkout -- {model_file}'
    shutil.copyfile(model_file, data440_file)
    print(f'Copied {model_file} to {data440_file}')
else:
    print(f'{data440_file} already exists, not copied again')

assert sha256_of(data440_file) == DATA440_SHA256, f'{data440_file} does not have the DATA440 hash'
print(f'{data440_file} SHA-256: {sha256_of(data440_file)} (matches DATA440)')
```

**3.** Replace the Observation cell after it with:

**Markdown cell**
````markdown
**Observation:** The cell created the `outputs/` folder (if it was missing), copied `outputs/carvet_fuel_model.joblib` to `outputs/carvet_fuel_model.DATA440.joblib`, and the copy's SHA-256 is `f18867f934473c3e598a9054683072e82acd0aa99c425de389bef4e99b059d65`, the DATA440 hash. So the DATA440 model is kept safe before 9.2 overwrites `outputs/carvet_fuel_model.joblib`. When the notebook runs again, the cell prints that the copy already exists and only checks its hash.
````

---

## 9.2 and 9.4: the model and the CO2 factors

**4.** In the `#### 9.2. Save the pipeline with joblib` Markdown cell, add this sentence at the end of the first paragraph (after "The web app only needs to send the 7 raw specs."):

````markdown
The file goes into the `outputs/` folder, with every other file this notebook writes.
````

**5.** Replace the Code cell that starts with `# Save the whole pipeline (preprocessing + model) to one file` with:

**Code cell**
```python
# Save the whole pipeline (preprocessing + model) to one file
import joblib, os, sklearn, xgboost

# model_file is outputs/carvet_fuel_model.joblib, set in the cell before 9.2
joblib.dump(final_model, model_file, compress=3)

print(f'Saved {model_file} ({os.path.getsize(model_file) / 1e6:.1f} MB)')
print('Versions used (install the same ones in the web app):')
print('  scikit-learn', sklearn.__version__)
print('  xgboost     ', xgboost.__version__)
print('  pandas      ', pd.__version__)
```

**6.** In the 9.2 Observation cell, replace `The file `carvet_fuel_model.joblib` is 3.2 MB.` with:

````markdown
The file `outputs/carvet_fuel_model.joblib` is 3.2 MB.
````

**7.** Replace the Code cell that starts with `# CO2 per litre for each fuel type` with:

**Code cell**
```python
# CO2 per litre for each fuel type, so the web app can turn predicted fuel use into CO2
co2_factors = (df['CO2 emissions (g/km)'] / df['Combined (L/100 km)']).groupby(df['Fuel type'])
co2_table = co2_factors.agg(['median', 'std', 'count']).round(2)
co2_table.columns = ['g/km per L/100 km (median)', 'Std', 'Rows']
display(co2_table)

import json
co2_file = os.path.join(OUTPUT_DIR, 'carvet_co2_factors.json')
with open(co2_file, 'w') as f:
    json.dump(co2_table['g/km per L/100 km (median)'].to_dict(), f, indent=2)

# Example: CO2 for the vehicle in 9.3, using the factor for ITS fuel type
fuel_pred = loaded_model.predict(new_vehicle)[0]
fuel_type = new_vehicle['Fuel type'].iloc[0]
factor = co2_table.loc[fuel_type, 'g/km per L/100 km (median)']
print(f'{fuel_pred:.2f} L/100 km x {factor} (fuel type {fuel_type}) = {fuel_pred * factor:.0f} g/km CO2')
```

**8.** In the 9.4 Observation cell, replace `The factors are saved in `carvet_co2_factors.json`.` with:

````markdown
The factors are saved in `outputs/carvet_co2_factors.json`.
````

9.3 and the 9.5 equivalence check need no change: they use `model_file` and `data440_file`, which now point into `outputs/`.

---

## 9.6 to 9.10: the backend files

**9.** Replace the Code cell that starts with `# 9.6 Search dataset:` with:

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

vehicles_file = 'carvet_vehicles_v1.csv'                       # plain name: this goes into the model card
vehicles_path = os.path.join(OUTPUT_DIR, vehicles_file)        # where the file is saved
vehicles.to_csv(vehicles_path, index=False)

# Repeated vehicles whose rows have different official values (the first row was kept)
official_per_vehicle = df.groupby(vehicle_key_cols)[official_cols].nunique()
conflicts = (official_per_vehicle > 1).any(axis=1).sum()

print(f'Rows in df: {len(df):,} | vehicles saved: {len(vehicles):,} | repeated rows removed: {len(df) - len(vehicles):,}')
print(f'Repeated vehicles with different official values (first row kept): {conflicts:,}')
print(f'Saved {vehicles_path} ({os.path.getsize(vehicles_path) / 1e6:.1f} MB)')
print('Columns:', list(vehicles.columns))
display(vehicles.head(3))
```

**10.** Replace the Code cell that starts with `# 9.7 Golden file:` with:

**Code cell**
```python
# 9.7 Golden file: 200 test vehicles with the exported model's unrounded prediction
golden = X_test.sample(n=200, random_state=RANDOM_STATE).copy()
golden['prediction'] = export_model.predict(golden).astype(float)   # full precision, not rounded

golden_file = 'golden_v1.csv'                                  # plain name: this goes into the model card
golden_path = os.path.join(OUTPUT_DIR, golden_file)            # where the file is saved
golden.to_csv(golden_path, index=False)

print(f'Saved {golden_path}: {len(golden)} rows')
print('Columns:', list(golden.columns))
print('Fuel types:', golden['Fuel type'].value_counts().to_dict())
print(f"Prediction range: {golden['prediction'].min():.2f} to {golden['prediction'].max():.2f} L/100 km")
```

**11.** In the 9.8 Code cell (it starts with `# 9.8 Model card:`), make 2 changes.

Replace the line:
```python
card_file = 'carvet_fuel_v1.json'
```
with:
```python
card_file = os.path.join(OUTPUT_DIR, 'carvet_fuel_v1.json')
```

And directly after the closing `}` of `card = {...}` (before `with open(card_file, ...)`), add:
```python

# The backend finds each file next to the card, so the card must hold plain file names, not paths
for key in ['model_file', 'vehicles_file', 'golden_file']:
    assert os.path.basename(card[key]) == card[key], f'{key} must be a plain file name, not {card[key]!r}'
```

**12.** Replace the Code cell that starts with `# 9.9 Hash last:` with:

**Code cell**
```python
# 9.9 Hash last: SHA-256 of the model, vehicles and golden files, written into the model card
card['sha256']          = sha256_of(model_file)
card['vehicles_sha256'] = sha256_of(vehicles_path)
card['golden_sha256']   = sha256_of(golden_path)

with open(card_file, 'w', encoding='utf-8') as f:
    json.dump(card, f, indent=2, ensure_ascii=False)

for path, key in [(model_file, 'sha256'), (vehicles_path, 'vehicles_sha256'), (golden_path, 'golden_sha256')]:
    print(f'{path:34} {card[key]}')
print(f'Model is the DATA440 file: {card["sha256"] == DATA440_SHA256}')
print(f'Saved {card_file}')
```

**13.** In the `#### 9.10. Download the files` Markdown cell, replace the first sentence with:

````markdown
In Colab, files are deleted when the session ends, so we download every file in `outputs/`.
````

**14.** Replace the Code cell that starts with `# Download every file Step 9 wrote` with:

**Code cell**
```python
# Download every file Step 9 wrote (only works in Google Colab)
step9_files = [model_file, co2_file, card_file, vehicles_path, golden_path]
try:
    from google.colab import files
    for path in step9_files:
        files.download(path)
except ImportError:
    print(f'Not running in Colab: the files are saved in {OUTPUT_DIR}/:')
    for path in step9_files:
        print(f'  {path} ({os.path.getsize(path) / 1e6:.2f} MB)')
```

**15.** In the 9.10 Observation cell, replace the first sentence (up to `golden_v1.csv` (0.01 MB).) with:

````markdown
**Observation:** Outside Colab the cell lists the 5 files Step 9 wrote, all in `outputs/`: `carvet_fuel_model.joblib` (3.15 MB), `carvet_co2_factors.json`, `carvet_fuel_v1.json` (0.01 MB), `carvet_vehicles_v1.csv` (1.95 MB) and `golden_v1.csv` (0.01 MB).
````

---

## Step 10 Summary

**16.** In the Summary table, replace 3 rows:

The `Saved model` row:
````markdown
| Saved model | `outputs/carvet_fuel_model.joblib` (3.2 MB): the full pipeline, re-trained on all 25,822 rows |
````

The `CO2` row:
````markdown
| CO2 | Predicted fuel consumption × factor per fuel type (`outputs/carvet_co2_factors.json`) |
````

The `Backend files (9.6 to 9.9)` row:
````markdown
| Backend files (9.6 to 9.9) | In `outputs/`: `carvet_fuel_v1.json` (model card with metrics, CO2 factors, category counts and file hashes), `carvet_vehicles_v1.csv` (29,181 vehicles), `golden_v1.csv` (200 test vehicles with predictions) |
````

---

## Copy the files to the backend

This replaces the copy step in guide 005: the files now come from `outputs/`. After **Restart Kernel & Run All** passes:

1. Commit `CarVet.ipynb` with its outputs and the 4 export files in `outputs/` (`carvet_fuel_model.joblib`, `carvet_fuel_v1.json`, `carvet_vehicles_v1.csv`, `golden_v1.csv`), plus `outputs/carvet_co2_factors.json`. `git status` must not show `outputs/carvet_fuel_model.DATA440.joblib`.
2. Copy the 4 files into the backend repo as `models/v1/`, renaming the model to `carvet_fuel_v1.joblib`. From this repo, with `BACKEND` set to the backend repo folder:
   ```bash
   mkdir -p "$BACKEND/models/v1"
   cp outputs/carvet_fuel_model.joblib "$BACKEND/models/v1/carvet_fuel_v1.joblib"
   cp outputs/carvet_fuel_v1.json outputs/carvet_vehicles_v1.csv outputs/golden_v1.csv "$BACKEND/models/v1/"
   shasum -a 256 "$BACKEND/models/v1/carvet_fuel_v1.joblib"   # must equal "sha256" in the card
   ```
3. Send the commit SHA of this repo that the files came from, so the backend PR can name it.

If the model file ever has to be restored to the DATA440 version, the command is now `git checkout -- outputs/carvet_fuel_model.joblib`.

---

## Done when

- `git status` shows `carvet_fuel_model.joblib` and `carvet_co2_factors.json` as renamed into `outputs/`, and the top folder has no `.joblib`, `.json` or `.csv` files left.
- **Restart Kernel & Run All** runs from top to bottom without errors, in the dev container (not Colab, not directly on macOS).
- Every file Step 9 writes is in `outputs/`. The 9.9 output lists the 3 hashed files with their `outputs/` paths, and 9.10 lists 5 files in `outputs/`.
- `outputs/carvet_fuel_v1.json` has plain names in `model_file`, `vehicles_file` and `golden_file` (no `outputs/`). The `assert` in 9.8 checks this.
- The Observation cells changed by this guide (DATA440 copy, 9.2, 9.4, 9.10) and the 3 Summary rows say `outputs/`. The numbers in them are checked against your run as guide 005 describes.
- No em dashes in any new text.
