# Bias mitigation in machine learning models for readmission and extended length of stay after head and neck cancer surgery

Analysis code and summary outputs for the manuscript *Bias Mitigation in Machine
Learning Models for Readmission and Extended Postoperative Length of Stay After
Head and Neck Cancer Surgery*, a retrospective study of the National Cancer
Database (NCDB), diagnoses 2004–2022.

The repository contains everything needed to rebuild the cohort from the NCDB
Participant User Files and regenerate each table and figure. It contains no
patient-level data.

## What the analysis does

1. Builds a pooled cohort of surgically treated head and neck cancers from ten
   NCDB site files (244,142 operations).
2. Compares seven models for two outcomes, unplanned 30-day readmission and
   extended postoperative length of stay (12 days or more, the cohort's 90th
   percentile), over three random 80/20 splits.
3. Ranks predictors of the best model (LightGBM) with SHAP.
4. Measures five fairness ratios across eight demographic and socioeconomic
   attributes, then compares three bias mitigation strategies from Fairlearn,
   selecting on a calibration slice and reporting on a held-out test set.

## Data

NCDB Participant User File data are released to investigators at Commission on
Cancer accredited programs under a data use agreement and cannot be
redistributed. Nothing in this repository is at the level of an individual
record: the committed outputs are counts, model metrics and figures.

To run the code, obtain the head and neck Participant User Files from the
American College of Surgeons (the file names below are those of the release
used here) and place them, with the SAS layout file, in a folder named `NCDB_PUF_DATA_Jul-17-2026/` at the repository root (the name is
set by `DATA_DIR` in `src/salivary/config.py`):

```
NCDB_PUF_DATA_Jul-17-2026/
  ncdb-puf-sas-labels-2024.sas
  NCDBPUF_Tongue.0.2024.0.dat      NCDBPUF_Orophary.0.2024.0.dat
  NCDBPUF_GumOtMth.0.2024.0.dat    NCDBPUF_Nasophar.0.2024.0.dat
  NCDBPUF_MouthFlr.0.2024.0.dat    NCDBPUF_Hypophar.0.2024.0.dat
  NCDBPUF_Lip.0.2024.0.dat         NCDBPUF_Pharynx.0.2024.0.dat
  NCDBPUF_Tonsil.0.2024.0.dat      NCDBPUF_SalivGld.0.2024.0.dat
```

That folder, and every record-level file the scripts derive from it (`*.parquet`),
is excluded by `.gitignore`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest            # 94 tests, no NCDB data needed
```

The committed outputs were produced with Python 3.14; the package versions are
listed in `requirements.txt`.

## Reproducing the results

Run from the repository root, in this order. Each script's header documents its
options.

```bash
# 1. Cohort and modeling frame (reads the ten site files; writes local parquet files)
python scripts/run_hn_all_histologies.py --frame-only

# 2. Cohort attrition and Table 1
python scripts/make_hn_consort.py
python scripts/make_hn_table1.py

# 3. Model comparison over three splits, both outcomes
python scripts/run_hn_pooled_model.py --seeds 3
python scripts/run_hn_pooled_model.py --seeds 3 --target OUT_READMIT_UNPLANNED

# 4. LightGBM against logistic regression on the first split (DeLong test for AUROC)
python scripts/run_hn_pooled_delong.py
python scripts/run_hn_pooled_delong.py --target OUT_READMIT_UNPLANNED

# 5. ROC and precision-recall curves, first split
python scripts/make_hn_publication_figures.py
python scripts/make_hn_publication_figures.py --target OUT_READMIT_UNPLANNED

# 6. SHAP feature importance for both outcomes
python scripts/make_hn_shap_merged.py

# 7. Fairness ratios and bias mitigation, then the fairness figures
python scripts/run_hn_fairness_mitigation.py
python scripts/run_hn_fairness_mitigation.py --target OUT_READMIT_UNPLANNED
python scripts/make_hn_fairness_figures.py
```

Step 7 is the slow one. The reduction methods refit a classifier up to 50 times
per attribute, and a run takes from minutes to several hours depending on the
number of cores. `--subsample 30000 --max-iter 10` gives a quick smoke test.

All randomness is seeded, and re-running steps 2, 4 and 6 reproduces the
committed files exactly.

## Where each result comes from

| In the manuscript | Script | Output |
|---|---|---|
| Cohort attrition (Figure S1) | `make_hn_consort.py` | `outputs/hn_consort_attrition.md`, `.csv` |
| Table 1 | `make_hn_table1.py` | `outputs/tables/Table1_hn_cohort.*` |
| Table S1, model performance over three splits | `run_hn_pooled_model.py` | `outputs/hn_pooled_model_fits*.csv` (one row per model and split) |
| AUPRC difference from logistic regression, paired bootstrap | `run_hn_pooled_model.py` | `outputs/hn_pooled_model_bootstrap*.csv` |
| AUROC difference from logistic regression, DeLong | `run_hn_pooled_delong.py` | `outputs/hn_pooled_model_delong*.csv` |
| Figure 1, ROC and precision-recall curves | `make_hn_publication_figures.py` | `outputs/figures/Figure1_roc_pr.*`, `outputs/figures/readmission/Figure1_roc_pr.*` |
| Figure 2 and the SHAP percentages in the text | `make_hn_shap_merged.py` | `outputs/hn_shap_endpoint_comparison_merged.csv`, `outputs/figures/shap_merged/` |
| Figure 3, fairness ratios before and after mitigation | `run_hn_fairness_mitigation.py`, `make_hn_fairness_figures.py` | `outputs/hn_fairness_ratios*.csv`, `outputs/figures/fairness/` |
| Table S2, selected strategies and balanced accuracy | `run_hn_fairness_mitigation.py` | `outputs/hn_fairness_selection*.csv`, `outputs/hn_fairness_performance*.csv`, `outputs/hn_fairness_tables*.md` |

Files without a suffix are for extended length of stay; files ending in
`__out_readmit_unplanned` are for readmission.

`make_hn_shap_comparison.py` writes the same SHAP table with every model
feature ranked separately (`outputs/hn_shap_endpoint_comparison.csv`). The
manuscript uses the combined version, in which a variable's derived forms are
summed per record before ranking, for example facility case volume with its
logarithm and tertile.

`make_hn_publication_figures.py` also writes a single-outcome SHAP plot, a
calibration plot and a decision curve. The manuscript does not use them and
they are not committed.

## Analysis settings

- **Outcomes.** Unplanned readmission within 30 days of discharge to the same
  hospital (NCDB codes 1 and 3 are events; 0 and 2 are not; 9 is missing).
  Extended length of stay is 12 or more days from surgery to discharge.
- **Models.** LightGBM, XGBoost, depth-1 XGBoost, random forest, a two-layer
  neural network, L2-penalized logistic regression, and Charlson–Deyo score
  alone. Hyperparameters are fixed in `src/salivary/models/zoo.py` and were not
  tuned. The logistic and tree-based models weight the outcome classes.
- **Splits.** 80/20 stratified, seeds 0 to 2. Statistical comparisons, SHAP and
  the fairness analysis use seed 0.
- **Fairness split.** The seed-0 training portion is divided again, giving 68%
  training, 12% calibration and 20% test (`hn.equity.make_split`). The test set
  is the same as in the model comparison.
- **Fairness ratios.** True-positive rate, false-positive rate, positive
  predictive value, selection rate and accuracy, each as a ratio against the
  reference group; values outside 0.80–1.25 are flagged. Confidence intervals
  use 500 bootstrap resamples of the test set.
- **Mitigation.** Fairlearn `ThresholdOptimizer`, and `ExponentiatedGradient`
  over a decision tree and a random forest, all targeting equalized odds. The
  selection rule is implemented in `hn.mitigation.select_strategy`.

## Layout

```
src/hn/            head and neck cohort, modeling frame, pooled models,
                   DeLong test, fairness ratios and mitigation
src/salivary/      shared library: PUF reader, variable recodes, outcomes,
                   preprocessing, model definitions, metrics, SHAP
scripts/           one entry point per analysis step (see above)
tests/             unit tests on synthetic data
outputs/           committed summary tables and figures
```

The shared library is named `salivary` because the code began as a salivary
gland analysis and was extended to all head and neck sites. Some comments cite
section numbers of the study's statistical analysis plan ("SAP"), which is not
part of this repository.

## License

Apache License 2.0. See `LICENSE` and `NOTICE`.
