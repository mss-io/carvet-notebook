# Notebook Guide: Update the Step 9 Observations After the Export Run

Guide [005-backend-export-guide.md](005-backend-export-guide.md) wrote its Observation cells from a test run directly on macOS, where the equivalence check in 9.5 failed and the notebook used the fallback (it exported the DATA440 model file). Our team's run in the **dev container** passed the check. So several Observation cells in Step 9 and one row of the Summary describe a fallback that did not happen in our run.

This guide replaces that text with what our run printed. It changes **Markdown cells only**: no code changes and no re-run. Every number below comes from the outputs saved in `CarVet.ipynb` and from `outputs/carvet_fuel_v1.json`.

Each change names the cell by the text it starts with. "Replace the cell" means: select that cell, delete all of its text and paste the new block. "Replace the sentence" or "Replace the paragraph" means: change only that part and keep the rest of the cell.

**Before you edit:** close `CarVet.ipynb` in every other Jupyter tab or window. If an open tab saves later, it writes its older copy over your changes.

## What our run printed

| Cell | Output |
| :--- | :--- |
| 5.7 | Decision Tree CV RMSE **0.805** (the same as DATA440) |
| 9.3 | `Predicted Combined: 5.83 L/100 km` |
| 9.5 equivalence | `Re-run model matches the DATA440 model on all 25,822 rows: True`, `Reference vehicle: 5.83 L/100 km, 134 g/km CO2` |
| 9.5 metrics | All 15 rows `Match True`, `All metrics match DATA440: True` |
| 9.8 card | `"allclose": true` (no note), `"trained_at": "2026-11-28"` |
| 9.9 hashes | Model `f18867f9...9d65` (the DATA440 hash), `Model is the DATA440 file: True` |
| 9.10 sizes | `carvet_fuel_v1.json (0.00 MB)` |

---

## 9.5: the equivalence check

**1.** Replace the Observation cell that starts with `**Observation:** In our run the check printed **`False`**` with:

**Markdown cell**
````markdown
**Observation:** The check printed **`True`**: the re-trained model gives the same predictions as the DATA440 model on all 25,822 rows. So no fallback was needed, and every export below uses the re-run model (`final_model`) and the file 9.2 saved. The reference vehicle gives **5.83 L/100 km** and **134 g/km**, as reported in DATA440. The saved file is even byte for byte the same as the DATA440 file: 9.9 shows the same SHA-256.

We ran the notebook in the dev container (Linux), the same environment as the DATA440 run. A run directly on macOS gives slightly different numbers from 5.7 on (for example a Decision Tree CV RMSE of 0.798 instead of 0.805): the macOS builds of the libraries round slightly differently, and tree models can then choose a different split. In that case this cell prints `False`, restores the DATA440 file and the exports use it.
````

**2.** Replace the Observation cell that starts with `**Observation:** Because our model did not match` with:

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

So the whole run, not only the final model, is the same as DATA440. The model card in 9.8 stores these numbers.
````

---

## 9.7 to 9.10: the export cells

**3.** In the 9.7 Observation cell (it starts with `**Observation:** `golden_v1.csv` has 200 rows`), replace the last sentence:

`In our run these are the predictions of the DATA440 model (fallback in 9.5).`

with:

````markdown
In our run these are the predictions of the re-run model, which 9.5 showed is the same model as DATA440.
````

**4.** In the 9.8 Observation cell (it starts with `**Observation:** The card has the 22 keys`), replace the last paragraph (it starts with `In our run 9.5 used the fallback`) with:

````markdown
In our run 9.5 printed `True`, so `equivalence_check` has `"allclose": true` and no note, `trained_at` is `2026-11-28` (the date of our run) and `metrics` holds our run's numbers, which are the same as DATA440. The E85 note says 0.57 against 0.43 L/100 km for regular gasoline.
````

**5.** In the 9.9 Observation cell (it starts with `**Observation:**` followed by the `| File | SHA-256 |` table), keep the table and replace the paragraph under it (it starts with `The model hash is the DATA440 hash, because`) with:

````markdown
The model hash is the DATA440 hash, and the cell printed `Model is the DATA440 file: True`. No fallback ran: 9.2 saved a new file, and because the re-run trained exactly the same model, that file came out byte for byte the same as the DATA440 file. The card now has all 3 hashes, and the backend refuses to start if a file it loads has a different hash.
````

**6.** In the 9.10 Markdown cell (it starts with `In Colab, files are deleted when the session ends`), replace the sentence:

`The backend export must be run locally (see 9.5), so for the backend files this cell is only a fallback.`

with:

````markdown
The backend export must be run in the dev container (see 9.5), so for the backend files this cell is only a fallback.
````

**7.** In the 9.10 Observation cell (it starts with `**Observation:** Outside Colab the cell lists the 5 files`), replace `` `carvet_fuel_v1.json` (0.01 MB) `` with:

````markdown
`carvet_fuel_v1.json` (0.00 MB)
````

The card is smaller than in the guide 005 test run because it has no fallback note.

---

## Step 10 Summary

**8.** In the Summary table (the cell after `### 10. Summary`; the Step 5 summary has a table with the same header, leave it), replace the `Equivalence check (9.5)` row with:

````markdown
| Equivalence check (9.5) | The re-trained model matches the DATA440 model on all 25,822 rows (`allclose` true), all 15 metrics match, and the saved file has the DATA440 SHA-256 (`f18867f9...9d65`). Reference vehicle: 5.83 L/100 km, 134 g/km |
````

---

## README

In `README.md`, add this line to the list of guides, after the 006 line:

````markdown
- [007](docs/007-observation-fixes-guide.md): update the Step 9 Observations to match the export run in the dev container.
````

---

## Done when

- No Step 9 Markdown cell and no Summary row still contains the old fallback text: `In our run the check printed **`False`**`, `Because our model did not match`, `(fallback in 9.5)`, `In our run 9.5 used the fallback`, `because in our run the fallback restored`, `did **not** match the DATA440 model`, `2026-11-21` or `must be run locally`. The Markdown cells before the 9.5 and 9.9 code still explain what the fallback **would** do, and the new 9.5 Observation explains when a run prints `False`. That is expected.
- The 9.5, 9.7, 9.8, 9.9 and 9.10 Observations and the Summary row match the outputs listed in [What our run printed](#what-our-run-printed).
- No code cell changed, and every code cell still has its output from the run (no re-run needed).
- No em dashes in any new text.
