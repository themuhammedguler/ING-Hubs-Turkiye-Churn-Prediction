# ING Hubs Türkiye Datathon 2025 — Customer Churn Prediction

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)
[![Kaggle Competition](https://img.shields.io/badge/Kaggle-Competition-20BEFF.svg)](https://www.kaggle.com/competitions/ing-hubs-turkiye-datathon)

End-to-end 6-month retail banking customer churn prediction solution built for the **ING Hubs Türkiye Datathon 2025**, packaged as both a **modular Python CLI pipeline (`src/`)** for GitHub reproducibility and a **standalone Kaggle Notebook (`notebooks/`)** ready for *Save & Run All* under *Internet Off*.

---

## Overview

- **Competition:** [ING Hubs Türkiye Datathon 2025](https://www.kaggle.com/competitions/ing-hubs-turkiye-datathon) (10 Oct – 22 Oct 2025)
- **Objective:** Predict the probability that a retail banking customer will churn within 6 months following their reference date (`ref_date`).
- **Leaderboard Result:** **1.20706** Public & Private LB (**Rank #160**; 1st place: 1.26459, gap: 0.05753).
- **Cross-Validation Result:** **1.1602** 5-fold Stratified OOF composite score vs **1.00** competition baseline (+16.0% uplift).

---

## Repository Structure

```text
ING-Hubs-Turkiye-Churn-Prediction/
├── configs/
│   └── base.yaml                                   # Hyperparameters, CV folds, metric baselines & paths
├── docs/
│   └── project-communications-pack.md              # Kaggle description, HF model card & short summary
├── notebooks/
│   ├── ing-hubs-turkiye-churn-prediction.ipynb     # Clean standalone Kaggle notebook (Internet-Off ready)
│   └── experiments/
│       └── ing_datathon_solution.ipynb             # Archived local multi-layer stacking experiment
├── src/
│   ├── __init__.py
│   ├── config.py                                   # YAML loader & Kaggle/local dataset path resolver
│   ├── metrics.py                                  # Official Gini / Recall@10% / Lift@10% composite metric
│   ├── features.py                                 # Leakage-safe (date < ref_date) multi-window FE
│   ├── models.py                                   # 5-fold LGBM/XGB/CatBoost, OOF stacking & SHAP
│   ├── train.py                                    # End-to-end training & artifact export CLI
│   └── predict.py                                  # Batch inference CLI from saved joblib checkpoint
├── tests/
│   └── test_pipeline.py                            # Unit tests for metric, leakage guards & inference
├── .gitignore
├── LICENSE                                         # MIT License
└── requirements.txt
```

---

## Dataset Setup

> **Note on Data Redistribution:** Raw competition CSV files (including `customer_history.csv`, ~205 MB) are intentionally excluded via `.gitignore` to comply with Kaggle competition rules and GitHub file-size limits.

Download the official dataset directly from Kaggle after accepting the competition rules:

```bash
kaggle competitions download -c ing-hubs-turkiye-datathon -p ing-hubs-turkiye-datathon
unzip ing-hubs-turkiye-datathon/ing-hubs-turkiye-datathon.zip -d ing-hubs-turkiye-datathon
```

| File | Description |
| --- | --- |
| `customer_history.csv` | Monthly aggregated mobile EFT & credit card transaction history (`cust_id`, `date`, counts/amounts, active product categories) |
| `customers.csv` | Customer demographics and tenure (`gender`, `age`, `province`, `religion`, `work_type`, `work_sector`, `tenure`) |
| `referance_data.csv` | Training cohort (`133,287` customers, `ref_date`, binary 6-month `churn` label — 14.16% positive rate) |
| `referance_data_test.csv` | Test cohort (`43,006` customers, `cust_id`, `ref_date`) |

Both the CLI (`src/`) and the Kaggle notebook automatically detect `/kaggle/input/ing-hubs-turkiye-datathon` on Kaggle, `ING_DATA_DIR` if set, or `./ing-hubs-turkiye-datathon` locally.

---

## Methodology

### 1. Leakage-Safe Feature Engineering (`src/features.py`)
- **Strict temporal boundary:** Filters transactions with `history.date < ref.ref_date` and deterministically sorts by `["cust_id", "date"]` before computing `'last'` aggregations.
- **Multi-horizon aggregates:** Computes `mean`, `sum`, `std`, and `count` across **30 / 90 / 180 / 365 / 730-day** windows plus full-history statistics for all 5 transactional channels.
- **Behavioral signals:**
  - `recency` (days since last transaction before `ref_date`, with tenure-based fallback)
  - `avg_cc_amount_overall` and `avg_eft_amount_overall` (average ticket sizes)
  - 90-day vs. preceding 90-day momentum ratios (`*_trend_90d_vs_180d`) for CC spend, EFT amount, and CC count
  - `activity_ratio_tenure`, `inactive_months_total`, and `cc_usage_ratio`
- **Categorical & missing handling:** Numeric NaNs filled with `0.0`; categoricals (`gender`, `province`, `religion`, `work_type`, `work_sector`) cast to consistent `category` levels for LightGBM, strings for CatBoost, and fold-scoped `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)` for XGBoost.

### 2. Modeling Stack & Ensembling (`src/models.py`)
All models are evaluated with **5-fold `StratifiedKFold`** (`seed=42`):
- **LightGBM:** 100-trial Optuna-tuned parameters (`learning_rate=0.0261`, `num_leaves=32`, `max_depth=12`, `subsample=0.905`, `colsample_bytree=0.754`, `reg_alpha=3.18`, `reg_lambda=1.24`, `n_estimators=5000` with early stopping 100, class-imbalance `scale_pos_weight`).
- **XGBoost:** `tree_method="hist"`, `max_depth=7`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `n_estimators=1000` with early stopping 100.
- **CatBoost:** `depth=7`, `learning_rate=0.05`, `iterations=1000`, `auto_class_weights="Balanced"`, `allow_writing_files=False`.
- **Ensembling:** Compares **score-squared weighted averaging** (`w_i ∝ score_i²`, yielding ~0.33 each) against **out-of-fold Logistic Regression stacking** (`C=0.1`, fitted strictly out-of-fold to avoid in-sample meta leakage) and selects the best OOF strategy.

### 3. Explainability
- Computes **5-fold averaged LightGBM Gain Importance** (`artifacts/feature_importance.csv` and notebook Top-25 chart).
- Computes **`shap.TreeExplainer` SHAP values** on a stratified 2,000-customer sample to surface directional churn drivers (sharp declines in 90d-vs-180d mobile EFT volume, elevated recency, low activity-to-tenure ratio, and narrow active product breadth).

---

## Evaluation Metric & Results

The competition evaluates a baseline-normalized composite score:

$$\text{Composite} = 0.40 \cdot \frac{\text{Gini}}{0.38515} + 0.30 \cdot \frac{\text{Recall@10\%}}{0.18469} + 0.30 \cdot \frac{\text{Lift@10\%}}{1.84715}$$

where $\text{Gini} = 2 \cdot \text{ROC AUC} - 1$ (official baseline ROC AUC = `0.69257268`).

| Metric | 5-Fold CV (OOF) | Public LB | Private LB | Competition Baseline |
| --- | --- | --- | --- | --- |
| Normalized Gini | 0.4334 | — | — | 0.38515 |
| Recall@10% | 0.2186 | — | — | 0.18469 |
| Lift@10% | 2.1861 | — | — | 1.84715 |
| **Composite Score** | **1.1602** | **1.20706 (Rank #160)** | **1.20706 (Final #160)** | **1.00000** |

> **Archived Experiment:** `notebooks/experiments/ing_datathon_solution.ipynb` documents an additional local multi-layer stacking + probability calibration exploration that reached **1.1859** local OOF (using `month_diff >= 0`).

---

## Quickstart & Reproducibility

### Option 1: Local CLI Pipeline

1. **Install dependencies:**
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Train the 5-fold ensemble and export artifacts + submission:**
   ```bash
   python src/train.py --config configs/base.yaml --folds 5 --stack auto
   ```
   Useful flags:
   - `--sample-size 2000 --folds 3` — run a fast end-to-end smoke test on a stratified sample
   - `--run-optuna` — re-run the Optuna LightGBM sweep instead of using the pre-tuned parameters in `configs/base.yaml`
   - `--data-dir /path/to/data` — override dataset directory

3. **Run batch inference from a saved checkpoint:**
   ```bash
   python src/predict.py \
     --checkpoint artifacts/ensemble_bundle.joblib \
     --data-dir ing-hubs-turkiye-datathon \
     --output submissions/submission.csv
   ```
   You can also pass precomputed feature tables via `--input path/to/features.pkl` (`.pkl`, `.parquet`, or `.csv`).

4. **Run unit tests:**
   ```bash
   python -m unittest discover -s tests -v
   ```

### Option 2: Kaggle Notebook
1. Upload `notebooks/ing-hubs-turkiye-churn-prediction.ipynb` to Kaggle.
2. Attach the `ing-hubs-turkiye-datathon` competition dataset.
3. Click **Save & Run All** (works with **Internet Off** and default `CFG.RUN_OPTUNA = False`).
4. Submit the generated `submission.csv`.

---

## License & Citation

This repository is licensed under the **MIT License** — see [LICENSE](LICENSE).

```bibtex
@misc{guler2025ingchurn,
  title        = {ING Hubs Türkiye Datathon 2025 — Customer Churn Prediction},
  author       = {Muhammed Güler},
  year         = {2025},
  howpublished = {\url{https://github.com/themuhammedguler/ING-Hubs-Turkiye-Churn-Prediction}}
}
```

## Acknowledgements
- **ING Hubs Türkiye** for hosting the Datathon and designing a realistic retail banking churn benchmark.
- Competition peers and Kaggle community discussions for validation and metric insights.
