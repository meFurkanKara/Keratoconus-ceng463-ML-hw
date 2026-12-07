# CENG 463 Take-Home Midterm – Furkan Kara (310201008)

Keratoconus screening from standard-device corneal measurements (Tomey CASIA SS-1000 data, Yousefi et al., PLOS ONE 2018, doi:10.1371/journal.pone.0205998).

Repository: https://github.com/meFurkanKara/Keratoconus-ceng463-ML-hw

## Environment
- Python 3.12.3 (Linux-7.0.0-44-generic-x86_64-with-glibc2.39)
- Install: `python -m pip install -r requirements.txt`
- Global random seed: 156 (all splits, folds, models, resampling and corruptions)

## Folder layout (the notebook finds this folder by its name, `310201008`)
- `ceng463_midterm.ipynb` – all experiments (Q1–Q5, R)
- `data/dataset.csv` – raw data (3162 eyes × 448 columns)
- `scripts/feature_groups.py`, `scripts/make_datasets.py` – column classification and the two input files
- `data/processed/cheap.csv`, `data/processed/cheap_medium.csv` – the two input sets used by the notebook
- `results/` – every table (CSV) and figure (PNG); `results/cache/` holds saved results of long cells
- `report/` – LaTeX source and PDF of the report

## Reproduce
1. `python scripts/feature_groups.py` (run inside `310201008`) → `outputs/feature_groups.csv`
2. `python scripts/make_datasets.py` → `data/processed/cheap.csv`, `data/processed/cheap_medium.csv`
3. Open `ceng463_midterm.ipynb` and run all cells from the top (Restart & Run All).

Long cells save their results in `results/cache/` and load them on the next run.
Set `RECOMPUTE = True` in cell 0.1 (or delete `results/cache/`) to compute everything again.
The test set is evaluated once (Q5.e); `results/q5e_TEST_DONE.json` prevents a second evaluation.
