<div align="center">

# ING Datathon 2025: Banking Churn Prediction

**Leakage-safe behavioral feature engineering, 5-fold GBDT ensembling, and SHAP explainability for 6-month retail banking churn prediction.**

[![Kaggle Notebook](https://img.shields.io/badge/Kaggle-Public%20Notebook-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/themuhammedguler/ing-datathon-2025-banking-churn-prediction)
[![Kaggle Competition](https://img.shields.io/badge/Competition-ING%20Datathon%202025-FF6200?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/ing-hubs-turkiye-datathon)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f.svg)](LICENSE)

</div>

---

## Highlights

| Leaderboard Score | Final Rank | 5-Fold OOF CV | Uplift vs. Baseline | Training Cohort |
| :---: | :---: | :---: | :---: | :---: |
| **1.20706**<br/>*(Public & Private)* | **#160**<br/>*(Winner: 1.26459)* | **1.16133** | **+16.1%**<br/>*(1.00 baseline)* | **133,287** customers<br/>*(14.16% churn)* |

- **Zero Look-Ahead Leakage:** Strict `history.date < ref.ref_date` filtering and deterministic chronological sorting (`["cust_id", "date"]`) across 30/90/180/365/730-day behavioral windows.
- **Diverse GBDT Ensemble:** Combines Optuna-tuned **LightGBM**, **XGBoost**, and **CatBoost** via score-squared weighted averaging and leakage-free out-of-fold Logistic Regression stacking.
- **Production-Style Packaging:** Ships both as a **Public Kaggle Notebook** ([view on Kaggle](https://www.kaggle.com/code/themuhammedguler/ing-datathon-2025-banking-churn-prediction)) and a **tested modular CLI pipeline** (`src/train.py`, `src/predict.py`, `configs/base.yaml`, `tests/`).

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Raw Banking Tables<br/>(history, customers, ref_date)"] --> B["Leakage-Safe FE<br/>date &lt; ref_date · 5 Windows<br/>Momentum & Recency (142 feats)"]
    B --> C1["5-Fold LightGBM<br/>(Optuna-Tuned)"]
    B --> C2["5-Fold XGBoost<br/>(Fold OrdinalEncoder)"]
    B --> C3["5-Fold CatBoost<br/>(Native Categoricals)"]
    C1 --> D["Ensemble Layer<br/>Score² Weighted Avg<br/>&amp; OOF Meta-Stacking"]
    C2 --> D
    C3 --> D
    D --> E["Calibrated Risk Scores<br/>(submission.csv)"]
    C1 --> F["Explainability<br/>5-Fold Gain &amp; SHAP<br/>TreeExplainer"]
```

---

## Model Performance (5-Fold Stratified CV & Leaderboard)

The competition evaluates a baseline-normalized composite metric prioritizing both ranking quality (**Gini**) and top-decile retention targeting (**Recall@10%** and **Lift@10%**):

$$\text{Composite} = 0.40 \cdot \frac{\text{Gini}}{0.38515} + 0.30 \cdot \frac{\text{Recall@10\%}}{0.18469} + 0.30 \cdot \frac{\text{Lift@10\%}}{1.84715}$$

| Model / Strategy | Normalized Gini | Recall@10% | Lift@10% | Composite OOF | Public / Private LB |
| --- | :---: | :---: | :---: | :---: | :---: |
| Competition Baseline | 0.38515 | 0.18469 | 1.84715 | 1.00000 | 1.00000 |
| XGBoost *(5-fold)* | 0.4281 | 0.2174 | 2.1743 | 1.15088 | — |
| CatBoost *(5-fold)* | 0.4315 | 0.2176 | 2.1759 | 1.15497 | — |
| LightGBM *(Optuna-tuned, 5-fold)* | 0.4304 | 0.2180 | 2.1796 | 1.15506 | — |
| OOF Logistic Stacking *(leakage-free)* | 0.4332 | 0.2187 | 2.1870 | 1.16037 | — |
| **Weighted GBDT Ensemble *(0.33 / 0.33 / 0.33)*** | **0.4333** | **0.2190** | **2.1897** | **1.16133** | **1.20706 (Rank #160)** |

> **Why ensembling works here:** Combining three distinct tree-building strategies (leaf-wise LightGBM, depth-wise histogram XGBoost, and symmetric/oblivious CatBoost) improves Recall@10% and Lift@10% over every individual base learner without sacrificing Gini.

---

## Explainability & Banking Insights

### SHAP Directional Risk Drivers (`TreeExplainer`)

<p align="center">
  <img src="assets/shap_summary.png" alt="SHAP Summary Plot for Churn Risk Drivers" width="680"/>
</p>

### Top 25 Features by 5-Fold Mean Gain Importance

<p align="center">
  <img src="assets/feature_importance_gain.png" alt="LightGBM Top 25 Feature Importances (Gain)" width="780"/>
</p>

### Actionable Retention Takeaways
1. **Product Ecosystem Stickiness (`active_product_category_nbr_last_730d_mean`, `active_product_category_nbr_mean`):** Multi-product breadth is the single strongest protective factor against churn. Single-product customers carry sharply higher positive SHAP risk — making cross-sell onboarding the highest-leverage retention play.
2. **Recent Engagement Drop-Off (`cc_transaction_all_cnt_last`, `mobile_eft_all_amt_last`, `mobile_eft_all_cnt_last_90d_mean`):** Falling card frequency and mobile EFT volume in the most recent 90 days are early churn precursors, enabling proactive digital re-engagement triggers before dormancy sets in.
3. **Transfer Momentum Collapse (`mobile_eft_all_amt_trend_90d_vs_180d`):** Customers whose 90-day EFT volume slows relative to the prior 90-day baseline exhibit elevated exit risk — a classic signal of primary-bank migration.
4. **High-Ticket Card Sensitivity (`avg_cc_amount_overall`):** Higher average ticket size shifts SHAP positively, suggesting infrequent high-ticket spenders are more fee/offer-sensitive than frequent everyday card users.

<details>
<summary><strong>Exploratory Data Analysis — Customer Age &amp; Tenure Distributions</strong></summary>

<p align="center">
  <img src="assets/eda_distributions.png" alt="Age and Tenure Distributions by Churn Status" width="820"/>
</p>

</details>

---

## Technical Details

<details>
<summary><strong>Feature Engineering Pipeline (142 Engineered Features)</strong></summary>

Implemented in [`src/features.py`](src/features.py):
- **Leakage Guard & Determinism:** Filters `history.date < ref.ref_date` and sorts by `["cust_id", "date"]` before aggregation so `'last'` features never depend on raw CSV row ordering.
- **Multi-Window Rolling Aggregates:** `mean`, `sum`, `std`, and `count` across **30 / 90 / 180 / 365 / 730-day** horizons plus full-history stats across 5 banking activity signals (`mobile_eft_all_cnt`, `mobile_eft_all_amt`, `cc_transaction_all_cnt`, `cc_transaction_all_amt`, `active_product_category_nbr`).
- **Behavioral Ratios & Momentum:**
  - `recency` (days since last transaction prior to `ref_date`, with tenure fallback)
  - `avg_cc_amount_overall` & `avg_eft_amount_overall`
  - 90-day vs. preceding 90-day momentum ratios (`*_trend_90d_vs_180d`)
  - `activity_ratio_tenure`, `inactive_months_total`, `cc_usage_ratio`
- **Safe Categorical Encoding:** Native `category` levels for LightGBM (unseen test values mapped to `"Unknown"`), strings for CatBoost, and fold-scoped `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)` for XGBoost.

</details>

<details>
<summary><strong>Modeling Hyperparameters &amp; Validation Setup</strong></summary>

Configured in [`configs/base.yaml`](configs/base.yaml) and implemented in [`src/models.py`](src/models.py):
- **CV Split:** 5-fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- **LightGBM (100-trial Optuna tuned):** `learning_rate=0.0261`, `num_leaves=32`, `max_depth=12`, `subsample=0.905`, `colsample_bytree=0.754`, `reg_alpha=3.18`, `reg_lambda=1.24`, `n_estimators=5000` (early stopping 100), balanced `scale_pos_weight`.
- **XGBoost:** `tree_method="hist"`, `max_depth=7`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `n_estimators=1000` (early stopping 100), balanced `scale_pos_weight`.
- **CatBoost:** `depth=7`, `learning_rate=0.05`, `iterations=1000`, `rsm=0.8`, `auto_class_weights="Balanced"`, `allow_writing_files=False`.
- **Meta-Stacking:** Out-of-fold 5-fold `LogisticRegression(C=0.1)` to prevent in-sample meta overfitting.

</details>

<details>
<summary><strong>Repository Structure</strong></summary>

```text
ING-Hubs-Turkiye-Churn-Prediction/
├── assets/                                         # Extracted EDA, Gain Importance & SHAP visuals
├── configs/
│   └── base.yaml                                   # Hyperparameters, CV folds & metric baselines
├── docs/
│   └── project-communications-pack.md              # Kaggle description, HF card & short summary
├── notebooks/
│   ├── ing-hubs-turkiye-churn-prediction.ipynb     # Executed standalone Kaggle notebook (with plots)
│   └── experiments/
│       └── ing_datathon_solution.ipynb             # Archived local multi-layer stacking experiment
├── src/
│   ├── config.py                                   # YAML loader & Kaggle/local path resolver
│   ├── metrics.py                                  # Official Gini / Recall@10% / Lift@10% metric
│   ├── features.py                                 # Leakage-safe multi-window feature builder
│   ├── models.py                                   # 5-fold GBDT stack, OOF stacking & SHAP
│   ├── train.py                                    # End-to-end training & artifact export CLI
│   └── predict.py                                  # Batch inference CLI from saved checkpoint
├── tests/
│   └── test_pipeline.py                            # Unit tests (metrics, leakage guard, inference)
├── .gitignore
├── LICENSE
└── requirements.txt
```

</details>

---

## Quickstart & Reproducibility

### 1. Dataset Setup
> Raw competition CSVs (including `customer_history.csv`, ~205 MB) are excluded via `.gitignore` to comply with Kaggle competition rules and GitHub file limits.

Download directly from Kaggle after accepting the competition rules:
```bash
kaggle competitions download -c ing-hubs-turkiye-datathon -p ing-hubs-turkiye-datathon
unzip ing-hubs-turkiye-datathon/ing-hubs-turkiye-datathon.zip -d ing-hubs-turkiye-datathon
```

### 2. Local CLI Pipeline
```bash
# Install dependencies
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Train 5-fold ensemble & export checkpoint, metrics, feature importances, and submission
python src/train.py --config configs/base.yaml --folds 5 --stack auto

# Run batch inference from saved checkpoint
python src/predict.py \
  --checkpoint artifacts/ensemble_bundle.joblib \
  --data-dir ing-hubs-turkiye-datathon \
  --output submissions/submission.csv

# Run automated unit tests (metrics, temporal leakage guard, unseen categories)
python -m unittest discover -s tests -v
```

> Tip: Add `--sample-size 2000 --folds 3` to `src/train.py` for a ~1-minute end-to-end smoke test,  
> or `--run-optuna` to re-run the LightGBM Optuna sweep.

### 3. Kaggle Notebook
View the executed public notebook with all plots directly on Kaggle:
**[ING Datathon 2025: Banking Churn Prediction](https://www.kaggle.com/code/themuhammedguler/ing-datathon-2025-banking-churn-prediction)**

---

## License & Citation

Licensed under the **MIT License** — see [LICENSE](LICENSE).

```bibtex
@misc{guler2025ingchurn,
  title        = {ING Datathon 2025: Banking Churn Prediction},
  author       = {Muhammed Güler},
  year         = {2025},
  howpublished = {\url{https://github.com/themuhammedguler/ING-Hubs-Turkiye-Churn-Prediction}}
}
```
