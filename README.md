# prosper_loan_dataset

# Prosper Credit-Risk Capstone Project

I’m a graduate student building a **default-risk model** on the Prosper loan dataset. The goal is to predict charge-off risk **using only pre-origination features** (no post-approval leakage), then translate model performance into **actionable threshold economics** for underwriting.

## Highlights (Test Set)

* **Model**: XGBoost (with isotonic calibration)
* **ROC-AUC**: ~**0.866**
* **PR-AUC**: ~**0.531**
* **Lift (Top Decile)**: ~**3.78×**; captures ~**38%** of future bads
* **Brier Score**: ~**0.10** (after calibration)
* **Operating Threshold (τ)**: ~**0.43** for demo economics

> Why leakage-safe? I restrict inputs to **pre-origination fields only** to prevent using information that wouldn’t be known at decision time. This keeps evaluation honest and the model deployable.

---

## Repository Map

```
/sql/                 # DDL/ETL scripts and modeling mart views (pre-orig only)
/src/python/          # pipeline + modeling code (train, evaluate, calibrate)
/figures/             # ROC, PR, Lift, KS, Calibration, Confusion, etc. (PNGs)
/docs/                # Slides (Module 8 PDF), Project_Link.pdf, paper drafts
/data/       
README.md             # this file
```

---

## Data Access

* **Source**: Prosper loan performance data (publicly available).
* **Not included** in this repo due to size/licensing.
* See `/data/README.md` for instructions to obtain and place files, e.g.:

  ```
  /data/raw/prosperLoanData.csv
  /data/processed/...
  ```

---

## Quickstart

### 1) Environment

```bash
# Python 3.10+ recommended
python -m venv .venv
. .venv/Scripts/activate   # Windows
# or: source .venv/bin/activate

pip install -r requirements.txt
```

### 2) Configure

Create a `.env` (not committed) at the repo root:

```
DATA_DIR=./data
OUTPUT_DIR=./figures
RANDOM_SEED=42
```

### 3) Build typed tables / views (SQL)

Run the scripts in `/sql/` (order is commented at the top of each file) to:

* Create a **typed** schema from raw CSVs
* Build a **pre-origination modeling mart** (drops post-origination fields)
* Materialize train/valid/test splits (time-aware)

### 4) Train + Evaluate

```bash
# fit baseline + XGB, generate metrics and figures into /figures
python src/python/train_xgb.py

# (optional) calibrate probabilities and re-plot calibration/lift
python src/python/calibrate_isotonic.py
```

Outputs (saved to `/figures/`):

* `roc_curve.png`, `pr_curve.png`, `lift_curve.png`
* `calibration_curve.png`, `ks_curve.png`, `confusion_at_tau.png`
* `feature_importance.png` (or SHAP summary)

---

## Modeling Notes

* **Target**: default/charge-off indicator within observation window.
* **Features (examples)**: credit tier/score, stated APR, DTI, open credit lines, employment indicators, state, income band, loan purpose (encoded).
* **Leakage policy**: any field determined **after** approval or influenced by **post-origination** behavior is excluded from training and validation.
* **Calibration**: isotonic improves probability accuracy (↓Brier to ~0.10).
* **Evaluation**: time-aware split; PR-AUC emphasized due to class imbalance.

---

## Reproducing Figures

Once data paths are set and SQL views are built:

```bash
python src/python/make_figures.py
# regenerates ROC, PR, Lift, Calibration, KS, Confusion @ τ
```

---

## Results Summary

* Strong rank-ordering (lift ~3.78× in top decile) suggests effective triage for underwriting queues.
* Calibrated probabilities enable **policy setting** (e.g., approve if P(default) < τ) and **scenario analysis** (approve-rate vs bad-rate vs expected profit).
* Out-of-time validation is recommended for final deployment.

---

## Ethics & Risk

* **Fairness**: monitored group-wise bad-rate and approval-rate deltas; features tied to protected classes are excluded or carefully encoded.
* **Explainability**: feature importance and SHAP summaries provided for review.
* **Data governance**: no PII is published; raw data is not committed.

---

## Requirements

 Core libs:

* `pandas`, `numpy`, `scikit-learn`, `xgboost`, `matplotlib`, `scipy`, `shap`

---

## How to Cite / Reference

If you reference this repo in coursework or a portfolio:

```
Ladrillono, J. (2025). Prosper Credit-Risk Capstone (Leakage-Safe).
GitHub repository. URL: https://github.com/jladrillono/prosper_loan_dataset
```

### Notes for Reviewers

* The **docs** folder includes the powerpoint presentation
