# Project Communications Pack

Synchronized public copy for **Kaggle**, **Hugging Face**, and portfolio summaries for the [ING Datathon 2025: Banking Churn Prediction](https://github.com/themuhammedguler/ING-Hubs-Turkiye-Churn-Prediction) repository.

---

## 1. Kaggle Notebook Description

### TL;DR
- **Goal:** Predict 6-month retail banking customer churn probability.
- **Approach:** Strictly leakage-safe (`date < ref_date`) multi-horizon behavioral feature engineering + 5-fold **LightGBM**, **XGBoost**, and **CatBoost**, combined via score-squared weighted averaging and leakage-free out-of-fold Logistic Regression stacking.
- **Result:** **1.1613** 5-fold CV composite score vs **1.00** baseline; **1.20706** final Public & Private Leaderboard (**Rank #160**, winner: 1.26459).
- **GitHub Repository:** https://github.com/themuhammedguler/ING-Hubs-Turkiye-Churn-Prediction
- **Public Kaggle Notebook:** https://www.kaggle.com/code/themuhammedguler/ing-datathon-2025-banking-churn-prediction
- **Competition Link:** https://www.kaggle.com/competitions/ing-hubs-turkiye-datathon

### Competition Snapshot
| Item | Details |
| --- | --- |
| Timeline | 10 Oct 2025 – 22 Oct 2025 |
| Evaluation Metric | $0.40 \cdot \frac{\text{Gini}}{0.38515} + 0.30 \cdot \frac{\text{Recall@10\%}}{0.18469} + 0.30 \cdot \frac{\text{Lift@10\%}}{1.84715}$ |
| Baseline Composite | 1.00000 |
| Final Leaderboard Score | **1.20706** (Rank #160 / Winner: 1.26459) |

### Dataset Summary
- **Train:** `133,287` labeled customers (14.16% churn rate)
- **Test:** `43,006` customers (hidden labels)
- **Target Horizon:** +6 months after each customer's `ref_date`
- **Tables:** `customer_history.csv`, `customers.csv`, `referance_data.csv`, `referance_data_test.csv`

### Feature Engineering Pipeline
1. Enforce `history.date < ref.ref_date` and sort by `["cust_id", "date"]` to guarantee zero look-ahead leakage and deterministic `'last'` aggregations.
2. Build multi-window aggregates (`mean`, `sum`, `std`, `count`) across **30 / 90 / 180 / 365 / 730-day** horizons plus full-history stats.
3. Derive behavioral momentum & intensity ratios: `recency`, `avg_cc_amount_overall`, `avg_eft_amount_overall`, `*_trend_90d_vs_180d`, `activity_ratio_tenure`, `inactive_months_total`, and `cc_usage_ratio`.
4. Fill numeric missing values with `0.0`; encode categoricals (`gender`, `province`, `religion`, `work_type`, `work_sector`) natively for LightGBM/CatBoost and with fold-scoped `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)` for XGBoost.

### Modeling Stack
- **LightGBM:** Pre-tuned via 100-trial Optuna (`learning_rate=0.0261`, `num_leaves=32`, `max_depth=12`, `subsample=0.905`, `colsample_bytree=0.754`, `reg_alpha=3.18`, `reg_lambda=1.24`, `n_estimators=5000`, early stopping 100).
- **XGBoost:** `tree_method="hist"`, `max_depth=7`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `scale_pos_weight` balanced.
- **CatBoost:** `depth=7`, `learning_rate=0.05`, `iterations=1000`, `auto_class_weights="Balanced"`, `allow_writing_files=False`.
- **Ensembling:** Compares score-squared weighted averaging against out-of-fold Logistic Regression stacking (`C=0.1`) and automatically selects the best OOF ensemble.

### Notebook Guide (`notebooks/ing-hubs-turkiye-churn-prediction.ipynb`)
| Cell | Focus |
| --- | --- |
| Cell 1–2 | Environment setup (Internet-Off compatible) + automatic Kaggle/local path configuration |
| Cell 3–5 | Official competition metric, data loading, and EDA plots |
| Cell 6 | Leakage-safe `build_features` pipeline |
| Cell 7 | Optional Optuna sweep (guarded by `CFG.RUN_OPTUNA = False`) |
| Cell 8–9 | 5-fold LightGBM/XGBoost/CatBoost training + weighted & OOF stacking ensemble |
| Cell 10 | 5-fold mean LightGBM Gain Importance + `shap.TreeExplainer` summary plot |
| Cell 11 | Sanity checks + `submission.csv` export |

---

## 2. Hugging Face Model Card

### Model Details
- **Name:** `ing-hubs-turkiye-churn-ensemble`
- **Architecture:** 5-fold LightGBM + XGBoost + CatBoost base learners with score-squared weighted averaging and out-of-fold Logistic Regression stacking
- **Author:** Muhammed Güler (`themuhammedguler`)
- **Repository:** https://github.com/themuhammedguler/ING-Hubs-Turkiye-Churn-Prediction
- **License:** MIT

### Intended Use & Limitations
- **Intended use:** Retail banking 6-month churn risk scoring, proactive retention targeting, and top-decile marketing capacity planning.
- **Limitations:** Trained on anonymized ING Hubs Türkiye Datathon data; recalibration is required before applying to different geographies, time horizons, or schemas.
- **Out of scope:** Automated credit underwriting, adverse regulatory actions, or unreviewed account restrictions.

### Evaluation Summary
- **Validation:** 5-fold StratifiedKFold on `133,287` labeled customers.
- **OOF Metrics:** Normalized Gini `0.4333`, Recall@10% `0.2190`, Lift@10% `2.1897`, Composite `1.1613` (+16.1% over 1.00 baseline).
- **Competition Leaderboard:** Final Public & Private LB **1.20706** (Rank **#160** vs winner **1.26459**).

### How to Use
```python
import joblib
import pandas as pd

bundle = joblib.load("artifacts/ensemble_bundle.joblib")
features = pd.read_pickle("test_features.pkl")
probs = bundle.predict_proba(features)

pd.DataFrame({"cust_id": features["cust_id"], "churn": probs}).to_csv(
    "submission.csv", index=False
)
```

### Citation
```bibtex
@misc{guler2025ingchurn,
  title        = {ING Datathon 2025: Banking Churn Prediction},
  author       = {Muhammed Güler},
  year         = {2025},
  howpublished = {\url{https://github.com/themuhammedguler/ING-Hubs-Turkiye-Churn-Prediction}}
}
```

---

## 3. Short Portfolio Summary

Built an end-to-end 6-month retail banking customer churn prediction pipeline for the **ING Hubs Türkiye Datathon 2025** (`133,287` training customers), achieving **1.20706** on the final Public & Private Leaderboard (**Rank #160**) and **1.1613** 5-fold CV (+16.1% over the competition baseline). The solution enforces strict temporal leakage guards (`date < ref_date`), engineers multi-horizon EFT/credit-card momentum and recency features, ensembles 5-fold Optuna-tuned LightGBM, XGBoost, and CatBoost via weighted averaging and leakage-free out-of-fold stacking, explains key churn drivers with Gain Importance and SHAP, and ships as both a Kaggle *Internet-Off* notebook and a tested modular Python CLI (`src/train.py`, `src/predict.py`).
