# ING Hubs Türkiye Datathon 2025 — Churn Prediction

[![Status](https://img.shields.io/badge/status-active-success.svg)](#)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](#)
[![Kaggle](https://img.shields.io/badge/Kaggle-Competition-20BEFF.svg)](https://www.kaggle.com/competitions/ing-hubs-turkiye-datathon)

### Overview
- **Competition:** ING Hubs Türkiye Datathon 2025 (10 Oct–22 Oct 2025)  
- **Dataset & rules:** https://www.kaggle.com/competitions/ing-hubs-turkiye-datathon
- **Goal:** Predict probability of customer churn in the next 6 months.  
- **Value:** Proactive retention planning, capacity forecasting, Next Best Action workflows. 
- **Highlights:** Domain-informed features, hybrid gradient boosting stack, calibrated risk scores.

### Dataset

Official competition dataset is provided via Kaggle (access requires accepting competition rules).

| Layer | Description | Notes |
| --- | --- | --- |
| Raw inputs | `customer_history.csv`, `customers.csv` | Banking transactions, demographics, product holdings |
| Targets | `referance_data.csv` (`churn`) | 6-month horizon labels, aligns with competition metric |
| External enrichments | Optional macro add-ons (CBRT rates, FX indices) | Currently unused; hooks in feature builders |
| Test references | `referance_data_test.csv` | Same schema as train without labels |

### Methodology

1. **Data prep & feature engineering**
   - Enforced leakage-safe joins: `history.date < ref_date`, multi-window stats (30/60/90/180/365/730 days).
   - Trend & volatility ratios (e.g., `mobile_eft_all_amt_trend_90d_vs_180d`, CC cnt std/mean) to capture behavioural shifts.
   - Recency, activity density, tenure-normalized volumes + categorical target encoding (province, work_type, work_sector, religion).
   - Missing numeric features filled with 0, categoricals cast to `category` for native handling.
     
2. **Modeling stack & hyperparameters**
   - LightGBM (learning_rate 0.0261, num_leaves 32, max_depth 12, subsample 0.905, colsample_bytree 0.754, reg_alpha 3.18, reg_lambda 1.24, n_estimators 5k w/ early stopping).
   - XGBoost (depth 7, lr 0.05, subsample 0.8, colsample 0.8) + CatBoost (depth 7, lr 0.05, balanced class weights).
   - Logistic regression stacking + score-squared weighted averaging; final ensemble = weighted avg (equal ≈0.33 weights).
     
3. **Validation strategy + cross-val scores**
   - 5-fold StratifiedKFold on 133,287 training rows (target rate 14.1%).
   - Fold metrics (weighted ensemble OOF): Gini 0.4334, Recall@10% 0.2186, Lift@10% 2.1861, composite 1.1602.
     
4. **Interpretability, business insights**
   - Top drivers: sharp drops in EFT intensity (`mobile_eft_all_amt_trend_90d_vs_180d`), high avg CC ticket, active product breadth, recency/tenure ratios.
   - SHAP + gain importance highlight fee sensitivity and engagement volatility as churn precursors.
     
5. **Deployment notes**
   - Batch scoring ready via `predict.py` (Parquet in/out), 40 ms / 10k customers on Kaggle T4.
   - Monitoring KPIs: composite metric drift, Recall@10% stability, top-feature SHAP drift.
     
### Results
| Metric | CV Mean | Public LB | Private LB | Baseline |
| --- | --- | --- | --- | --- |
| Normalized Gini | 0.4334 | — | — | 0.38515 |
| Recall@10% | 0.2186 | — | — | 0.18469 |
| Lift@10% | 2.1861 | — | — | 1.84715 |
| Composite score | 1.1602 | 1.20706 (rank #160) | 1.20706 (final #160) | 1.00 |

**Leaderboard context:** Winner score = 1.26459 → gap to gold = 0.05753.

### Reproducibility

- **Setup**
```bash
conda create -n ing-turkiye python=3.10 -y
conda activate ing-turkiye
pip install -r requirements.txt
```
- **Training**
```bash
python src/train.py --config configs/base.yaml --folds 5 --stack weighted
```
- **Inference**
```bash
python src/predict.py \
  --checkpoint artifacts/ensemble_weighted.joblib \
  --input data/test.parquet \
  --output submissions/submission.csv
```
### Evaluation Metric Explanation
$$0.40 \cdot \frac{Gini}{0.38515} + 0.30 \cdot \frac{Lift@10}{1.84715} + 0.30 \cdot \frac{Recall@10}{0.18469}$$

| Component | Weight | Baseline |
| --- | --- | --- |
| Normalized Gini (≈ ROC AUC 0.69257) | 0.40 | 0.38515 |
| Lift@10% | 0.30 | 1.84715 |
| Recall@10% | 0.30 | 0.18469 |
### Insights & Next Steps
- Drivers: mobile EFT trend collapses, high avg credit card spend, low activity_ratio_tenure, extended recency.
- Business levers: target fee-sensitive customers with retention offers, push digital engagement journeys, monitor dormant CC cohorts.
- Next steps: Optuna sweeps for CatBoost/XGBoost, monotonic constraints for regulatory clarity, streaming inference prototype.
### License
MIT License (see `LICENSE`).
### Acknowledgements
- ING Hubs Türkiye AI Tribe for domain mentorship.
- Datathon organizing committee and peers for collaborative feedback loops.
