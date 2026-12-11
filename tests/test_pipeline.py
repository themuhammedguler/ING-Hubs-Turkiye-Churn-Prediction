"""Unit tests for metrics, leakage-safe feature engineering, OOF stacking, and bundle inference."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import load_config
from src.features import build_features
from src.metrics import (
    BASELINE_SCORES,
    convert_auc_to_gini,
    evaluate_predictions,
    ing_hubs_datathon_metric,
    lift_at_k,
    recall_at_k,
)
from src.models import fit_oof_stacking, train_ensemble_cv


def _make_synthetic_tables(n_customers: int = 80, seed: int = 42):
    rng = np.random.default_rng(seed)
    cust_ids = np.arange(1, n_customers + 1)
    ref_dates = pd.to_datetime("2018-06-01")

    ref_df = pd.DataFrame(
        {
            "cust_id": cust_ids,
            "ref_date": [ref_dates] * n_customers,
            "churn": (rng.random(n_customers) < 0.25).astype(int),
        }
    )
    customers_df = pd.DataFrame(
        {
            "cust_id": cust_ids,
            "gender": rng.choice(["F", "M", None], size=n_customers),
            "age": rng.integers(20, 70, size=n_customers),
            "province": rng.choice(["IST", "ANK", "IZM"], size=n_customers),
            "religion": rng.choice(["A", "B", None], size=n_customers),
            "work_type": rng.choice(["FT", "PT", "RET"], size=n_customers),
            "work_sector": rng.choice(["FIN", "TECH", "EDU"], size=n_customers),
            "tenure": rng.integers(6, 120, size=n_customers),
        }
    )

    hist_rows = []
    for cid in cust_ids:
        for months_back in (1, 2, 4, 8, 14):
            dt = ref_dates - pd.DateOffset(months=months_back)
            hist_rows.append(
                {
                    "cust_id": cid,
                    "date": dt,
                    "mobile_eft_all_cnt": float(rng.poisson(4)),
                    "active_product_category_nbr": float(rng.integers(1, 5)),
                    "mobile_eft_all_amt": float(rng.uniform(10.0, 500.0)),
                    "cc_transaction_all_amt": float(rng.uniform(0.0, 1000.0)),
                    "cc_transaction_all_cnt": float(rng.poisson(6)),
                }
            )
        # Add an exact ref_date row and a future row that MUST be excluded by leakage guard
        for future_offset in (0, 1):
            hist_rows.append(
                {
                    "cust_id": cid,
                    "date": ref_dates + pd.DateOffset(months=future_offset),
                    "mobile_eft_all_cnt": 999999.0,
                    "active_product_category_nbr": 999999.0,
                    "mobile_eft_all_amt": 999999.0,
                    "cc_transaction_all_amt": 999999.0,
                    "cc_transaction_all_cnt": 999999.0,
                }
            )
    history_df = pd.DataFrame(hist_rows)
    return ref_df, history_df, customers_df


class TestCompetitionMetrics(unittest.TestCase):
    def test_perfect_predictions_beat_baseline(self):
        y_true = np.array([0] * 80 + [1] * 20)
        y_prob = np.linspace(0.01, 0.99, 100)
        metrics = evaluate_predictions(y_true, y_prob)
        self.assertAlmostEqual(metrics["roc_auc"], 1.0, places=6)
        self.assertAlmostEqual(metrics["gini"], 1.0, places=6)
        self.assertAlmostEqual(metrics["recall_at_10"], 0.5, places=6)
        self.assertAlmostEqual(metrics["lift_at_10"], 5.0, places=6)
        self.assertGreater(metrics["composite_score"], 2.5)
        self.assertAlmostEqual(
            ing_hubs_datathon_metric(y_true, y_prob),
            metrics["composite_score"],
            places=8,
        )

    def test_baseline_normalization_constants(self):
        baseline_gini = convert_auc_to_gini(BASELINE_SCORES["roc_auc"])
        self.assertAlmostEqual(baseline_gini, 0.3851453515873816, places=10)
        self.assertEqual(recall_at_k([0, 0, 0], [0.1, 0.2, 0.3]), 0.0)
        self.assertEqual(lift_at_k([0, 0, 0], [0.1, 0.2, 0.3]), 0.0)


class TestFeatureEngineering(unittest.TestCase):
    def test_strict_temporal_leakage_guard_and_determinism(self):
        ref_df, history_df, customers_df = _make_synthetic_tables(n_customers=20, seed=7)

        feats_ordered = build_features(ref_df, history_df, customers_df)
        feats_shuffled = build_features(
            ref_df, history_df.sample(frac=1.0, random_state=99), customers_df
        )

        # Future & ref_date sentinel values (999999.0) must never leak into engineered features
        self.assertLess(feats_ordered["mobile_eft_all_amt_sum"].max(), 10000.0)
        self.assertLess(feats_ordered["mobile_eft_all_amt_last"].max(), 10000.0)

        # Row-order shuffling of history must not change any feature (including 'last')
        pd.testing.assert_frame_equal(feats_ordered, feats_shuffled)

        # Zero NaNs in numeric columns
        num_cols = feats_ordered.select_dtypes(include=[np.number]).columns
        self.assertFalse(feats_ordered[num_cols].isna().any().any())


class TestModelingAndInference(unittest.TestCase):
    def test_oof_stacking_returns_valid_probabilities(self):
        rng = np.random.default_rng(123)
        y = rng.integers(0, 2, size=120)
        oof_mat = np.column_stack(
            [
                np.clip(y * 0.4 + rng.normal(0.3, 0.15, size=120), 0.01, 0.99),
                np.clip(y * 0.35 + rng.normal(0.3, 0.15, size=120), 0.01, 0.99),
                np.clip(y * 0.45 + rng.normal(0.3, 0.15, size=120), 0.01, 0.99),
            ]
        )
        test_mat = rng.uniform(0.05, 0.95, size=(25, 3))
        oof_meta, test_meta, meta_model = fit_oof_stacking(
            oof_mat, y, test_mat, n_splits=3, c_value=0.1, seed=42
        )
        self.assertEqual(oof_meta.shape, (120,))
        self.assertEqual(test_meta.shape, (25,))
        self.assertTrue(((oof_meta >= 0.0) & (oof_meta <= 1.0)).all())
        self.assertIsNotNone(meta_model)

    def test_bundle_roundtrip_and_unseen_categories(self):
        ref_df, history_df, customers_df = _make_synthetic_tables(n_customers=90, seed=11)
        train_feats = build_features(ref_df.iloc[:70], history_df, customers_df)
        test_feats = build_features(
            ref_df.iloc[70:].drop(columns=["churn"]), history_df, customers_df
        )

        # Inject a brand-new unseen category in test_feats to ensure no encoder crash
        test_feats["province"] = test_feats["province"].astype(str)
        test_feats.loc[test_feats.index[0], "province"] = "UNSEEN_CITY_XYZ"

        cfg = load_config()
        cfg["n_splits"] = 2
        cfg["models"]["lightgbm"]["n_estimators"] = 20
        cfg["models"]["xgboost"]["n_estimators"] = 20
        cfg["models"]["catboost"]["iterations"] = 20
        cfg["explainability"]["compute_shap"] = False

        res = train_ensemble_cv(train_feats, test_feats, cfg)
        bundle = res["bundle"]

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "bundle.joblib"
            joblib.dump(bundle, ckpt)
            loaded = joblib.load(ckpt)
            preds = loaded.predict_proba(test_feats)

        self.assertEqual(len(preds), len(test_feats))
        self.assertFalse(np.isnan(preds).any())
        self.assertTrue(((preds >= 0.0) & (preds <= 1.0)).all())


if __name__ == "__main__":
    unittest.main()
