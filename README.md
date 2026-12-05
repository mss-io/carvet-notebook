# CarVet Notebooks

Jupyter notebooks for **CarVet**, the DATA 440 Group 3 project (Phase 2). The models predict a vehicle's fuel consumption and smog rating from 7 specs that are known before the vehicle is tested.

**Dataset:** [Fuel Consumption Ratings](https://open.canada.ca/data/en/dataset/98f1a129-f628-4ce4-b24d-6f16bf24dd64), Natural Resources Canada (internal combustion vehicles, model years 1995 to 2026, 29,215 rows).

## Notebooks

| Notebook | Target | Problem type | Rows used | Leading model (5-fold CV) |
|---|---|---|---|---|
| [`CarVet.ipynb`](CarVet.ipynb) | `Combined (L/100 km)` | Regression | 25,822 (1995 to 2026) | Random Forest: RMSE 0.671 L/100 km, R² 0.955 |
| [`CarVet_smog.ipynb`](CarVet_smog.ipynb) | `Smog rating` (1 to 8 in the data) | Classification | 5,124 (2017 to 2026) | Random Forest: accuracy 0.748, macro F1 0.693, within ±1 0.838 |

**`CarVet.ipynb` (main model)** covers data exploration, EDA (univariate, bivariate and multivariate), Pearson correlation and feature importance, data wrangling, the 80/20 train/test split, the preprocessing pipeline and a k-fold comparison of Linear Regression, Decision Tree and Random Forest. CO2 isn't modelled separately because it can be calculated from the predicted fuel consumption with a fixed factor per fuel type.

**`CarVet_smog.ipynb` (second output)** uses the same 7 predictors and the same preprocessing. It only uses model years 2017 to 2026, because smog ratings are missing for every earlier vehicle. It compares a most-frequent baseline, Logistic Regression, Decision Tree and Random Forest using stratified 5-fold CV, and shows a confusion matrix for the Random Forest.

The `docs/` folder holds step-by-step guides for building the notebooks:
- [001](docs/001-smog-rating-mini-notebook-guide.md): build the smog notebook (Steps 1 to 6).
- [002](docs/002-fuel-models-tuning-joblib-guide.md): add XGBoost, tuning, the final test and the saved model to `CarVet.ipynb`.
- [003](docs/003-smog-models-tuning-joblib-guide.md): the same for `CarVet_smog.ipynb`.
- [004](docs/004-fuel-time-check-guide.md): a time-based check of the final model on newer vehicles (train on model years up to 2023, test on 2024 to 2026).
- [005](docs/005-backend-export-guide.md): export the model card, search dataset and golden file for the CarVet backend, and check the re-run against the DATA440 model.
- [006](docs/006-outputs-folder-guide.md): save every file the notebook writes in the `outputs/` folder.
- [007](docs/007-observation-fixes-guide.md): update the Step 9 Observations to match the export run in the dev container.
- [008](docs/008-phase-4-evaluation-guide.md): align `CarVet.ipynb` with the Phase 4 instructions (metric explanations, plots for every model, the tuning choice) and re-run it in the dev container.


### Predictors (both notebooks)

| Numeric | Categorical |
|---|---|
| Model year, Engine size (L), Cylinders | Make, Vehicle class, Transmission, Fuel type |

Both notebooks leave out fuel consumption, CO2 and CO2 rating as predictors, because those are test results (target leakage). They also leave out `Model`, because it has too many distinct values. Preprocessing is `MinMaxScaler` plus `OneHotEncoder(handle_unknown='ignore')` inside a scikit-learn `Pipeline`, fitted on the training data only. The test sets are held back for Phase 3.

## Running the notebooks

The data is loaded straight from the project's public CSV mirror (`https://s3.mss.io/sait/data440/project/`), so you need an internet connection, but you don't need to download anything first.

### Option 1: Google Colab

Upload the notebook and run all cells. Colab already has every library the notebooks use.

### Option 2: Local with uv

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # create .venv from pyproject.toml / uv.lock
uv run jupyter lab      # open http://localhost:8888
```

### Option 3: Dev container (VS Code)

Open the folder in VS Code and choose **Dev Containers: Reopen in Container**. The container installs uv, runs `uv sync`, and starts JupyterLab in the background on port 8888 (log: `/tmp/jupyter.log`). The Jupyter config (including the login token) is bind-mounted from `~/.config/mss/jupyter-devcontainer` on the host.

## Reproducibility

- All randomness uses `random_state=42`.
- Results for tree models can differ slightly between scikit-learn versions. If you get different numbers, update the Observation cells to match your output.
- Run **Restart Kernel & Run All** before submitting, so outputs and run numbers follow top-to-bottom order.

## Project layout

```
.
├── CarVet.ipynb            # Main model: fuel consumption (regression)
├── CarVet_smog.ipynb       # Second output: smog rating (classification)
├── docs/                   # Notebook build guides
├── pyproject.toml          # Python dependencies (managed with uv)
├── uv.lock
└── .devcontainer/          # VS Code dev container running JupyterLab
```
