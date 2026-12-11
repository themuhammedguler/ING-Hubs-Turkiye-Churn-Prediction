"""CLI batch inference entrypoint using a saved ChurnEnsembleBundle checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Allow running both `python src/predict.py` and `python -m src.predict`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import load_config, resolve_data_dir  # noqa: E402
from src.features import build_features, load_competition_data  # noqa: E402
from src.models import ChurnEnsembleBundle  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run batch churn probability inference from a saved ensemble checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to saved ensemble_bundle.joblib checkpoint.",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Optional precomputed feature table (.pkl, .parquet, or .csv).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Raw competition CSV directory (used to build test features when --input is omitted).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "base.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Optional row cap for quick inference smoke tests.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="submissions/submission.csv",
        help="Output CSV path for predictions (columns: cust_id, churn).",
    )
    return parser.parse_args()


def _load_feature_table(input_path: Path) -> pd.DataFrame:
    suffix = input_path.suffix.lower()
    if suffix in {".pkl", ".pickle"}:
        return pd.read_pickle(input_path)
    if suffix == ".parquet":
        return pd.read_parquet(input_path)
    if suffix == ".csv":
        return pd.read_csv(input_path)
    raise ValueError(f"Unsupported input format '{suffix}'. Expected .pkl, .parquet, or .csv.")


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    bundle: ChurnEnsembleBundle = joblib.load(checkpoint_path)

    if args.input is not None:
        features_df = _load_feature_table(Path(args.input))
        if args.sample_size is not None:
            features_df = features_df.head(args.sample_size).copy()
    else:
        cfg = load_config(args.config)
        data_dir = resolve_data_dir(args.data_dir, cfg)
        history, customers, _, test_ref = load_competition_data(data_dir)
        if args.sample_size is not None:
            test_ref = test_ref.head(args.sample_size).copy()
            active_ids = set(test_ref["cust_id"])
            history = history.loc[history["cust_id"].isin(active_ids)].copy()
            customers = customers.loc[customers["cust_id"].isin(active_ids)].copy()
        fe_cfg = cfg.get("features", {})
        features_df = build_features(
            ref_df=test_ref,
            history_df=history,
            customers_df=customers,
            time_windows=fe_cfg.get("time_windows_days", [30, 90, 180, 365, 730]),
            numerical_cols=fe_cfg.get("numerical_cols"),
            categorical_cols=fe_cfg.get("categorical_cols"),
        )

    probs = bundle.predict_proba(features_df)
    if np.isnan(probs).any():
        raise ValueError("Inference produced NaN predictions.")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission = pd.DataFrame(
        {
            "cust_id": features_df["cust_id"].to_numpy(),
            "churn": np.clip(probs, 0.0, 1.0),
        }
    )
    submission.to_csv(output_path, index=False)
    print(
        f"Saved {len(submission)} predictions to {output_path} "
        f"(mean={submission['churn'].mean():.4f}, min={submission['churn'].min():.4f}, max={submission['churn'].max():.4f})"
    )


if __name__ == "__main__":
    main()
