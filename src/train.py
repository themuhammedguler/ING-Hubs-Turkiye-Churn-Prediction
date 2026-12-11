"""CLI training entrypoint for the ING Hubs Türkiye Datathon churn ensemble."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Allow running both `python src/train.py` and `python -m src.train`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config, resolve_data_dir  # noqa: E402
from src.features import build_features, load_competition_data  # noqa: E402
from src.models import train_ensemble_cv  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the 5-fold LightGBM/XGBoost/CatBoost churn ensemble."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "base.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Path to competition CSV directory (auto-detects Kaggle or local dir if omitted).",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=None,
        help="Override number of StratifiedKFold splits.",
    )
    parser.add_argument(
        "--stack",
        type=str,
        choices=["auto", "weighted", "stacking", "lgbm", "xgb", "cat"],
        default=None,
        help="Ensemble selection strategy (default: from config).",
    )
    parser.add_argument(
        "--run-optuna",
        action="store_true",
        help="Run Optuna hyperparameter tuning for LightGBM before CV training.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Optional stratified training sample size (and proportional test cap) for fast smoke tests.",
    )
    parser.add_argument(
        "--artifact-dir",
        type=str,
        default=None,
        help="Directory to write ensemble_bundle.joblib, metrics.json, and feature_importance.csv.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output path for the generated submission CSV.",
    )
    return parser.parse_args()


def _stratified_sample(df: pd.DataFrame, target_col: str, n: int, seed: int) -> pd.DataFrame:
    if n >= len(df):
        return df
    from sklearn.model_selection import train_test_split

    sampled, _ = train_test_split(
        df,
        train_size=n,
        stratify=df[target_col],
        random_state=seed,
    )
    return sampled.reset_index(drop=True)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    data_dir = resolve_data_dir(args.data_dir, cfg)
    seed = int(cfg.get("seed", 42))
    target_col = cfg.get("target_col", "churn")

    print(f"Loading competition data from: {data_dir}")
    history, customers, train_ref, test_ref = load_competition_data(data_dir)

    if args.sample_size is not None:
        print(f"Smoke-test sampling active: limiting train rows to ~{args.sample_size}")
        train_ref = _stratified_sample(train_ref, target_col, args.sample_size, seed)
        test_ref = test_ref.head(min(len(test_ref), max(200, args.sample_size // 2))).copy()
        active_ids = set(train_ref["cust_id"]).union(set(test_ref["cust_id"]))
        history = history.loc[history["cust_id"].isin(active_ids)].copy()
        customers = customers.loc[customers["cust_id"].isin(active_ids)].copy()

    fe_cfg = cfg.get("features", {})
    print("Building leakage-safe multi-window features...")
    train_features = build_features(
        ref_df=train_ref,
        history_df=history,
        customers_df=customers,
        time_windows=fe_cfg.get("time_windows_days", [30, 90, 180, 365, 730]),
        numerical_cols=fe_cfg.get("numerical_cols"),
        categorical_cols=fe_cfg.get("categorical_cols"),
    )
    test_features = build_features(
        ref_df=test_ref,
        history_df=history,
        customers_df=customers,
        time_windows=fe_cfg.get("time_windows_days", [30, 90, 180, 365, 730]),
        numerical_cols=fe_cfg.get("numerical_cols"),
        categorical_cols=fe_cfg.get("categorical_cols"),
    )
    print(f"Train feature matrix: {train_features.shape} | Test feature matrix: {test_features.shape}")

    results = train_ensemble_cv(
        train_df=train_features,
        test_df=test_features,
        cfg=cfg,
        n_splits_override=args.folds,
        stack_strategy_override=args.stack,
        run_optuna_override=True if args.run_optuna else None,
    )

    print("\n=== Out-of-Fold Evaluation Summary ===")
    for name, m in results["metrics"].items():
        print(
            f"  {name:<10s} | Composite: {m['composite_score']:.5f} | "
            f"Gini: {m['gini']:.4f} | Recall@10%: {m['recall_at_10']:.4f} | Lift@10%: {m['lift_at_10']:.4f}"
        )
    print(
        f"Selected strategy: {results['selected_strategy']} "
        f"(weights: { {k: round(v, 4) for k, v in results['weights'].items()} })"
    )
    if not results["shap_computed"]:
        print("Note: 'shap' is not installed in this Python environment; skipped SHAP values.")

    artifact_dir = Path(args.artifact_dir or cfg["paths"].get("artifact_dir", "artifacts"))
    artifact_dir.mkdir(parents=True, exist_ok=True)

    bundle_path = artifact_dir / "ensemble_bundle.joblib"
    joblib.dump(results["bundle"], bundle_path)

    metrics_path = artifact_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "selected_strategy": results["selected_strategy"],
                "weights": results["weights"],
                "metrics": results["metrics"],
                "shap_computed": results["shap_computed"],
            },
            fh,
            indent=2,
        )

    importance_path = artifact_dir / "feature_importance.csv"
    results["importance_df"].to_csv(importance_path, index=False)

    submission_path = Path(args.output or cfg["paths"].get("submission_path", "submissions/submission.csv"))
    submission_path.parent.mkdir(parents=True, exist_ok=True)
    submission = pd.DataFrame(
        {
            "cust_id": test_features["cust_id"].to_numpy(),
            "churn": np.clip(results["final_test"], 0.0, 1.0),
        }
    )
    submission.to_csv(submission_path, index=False)

    print(f"\nSaved model bundle      : {bundle_path}")
    print(f"Saved OOF metrics       : {metrics_path}")
    print(f"Saved feature importance: {importance_path}")
    print(f"Saved submission CSV    : {submission_path} ({len(submission)} rows)")


if __name__ == "__main__":
    main()
