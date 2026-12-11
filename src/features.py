"""Leakage-safe behavioral feature engineering for customer churn prediction."""

from __future__ import annotations

import gc
from functools import reduce
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

DEFAULT_TIME_WINDOWS: tuple[int, ...] = (30, 90, 180, 365, 730)
DEFAULT_NUMERICAL_COLS: tuple[str, ...] = (
    "mobile_eft_all_cnt",
    "active_product_category_nbr",
    "mobile_eft_all_amt",
    "cc_transaction_all_amt",
    "cc_transaction_all_cnt",
)
DEFAULT_CATEGORICAL_COLS: tuple[str, ...] = (
    "gender",
    "province",
    "religion",
    "work_type",
    "work_sector",
)


def load_competition_data(
    data_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and parse the four raw ING Hubs Türkiye Datathon CSV tables."""
    root = Path(data_dir)
    history = pd.read_csv(root / "customer_history.csv")
    customers = pd.read_csv(root / "customers.csv")
    train_ref = pd.read_csv(root / "referance_data.csv")
    test_ref = pd.read_csv(root / "referance_data_test.csv")

    history["date"] = pd.to_datetime(history["date"])
    train_ref["ref_date"] = pd.to_datetime(train_ref["ref_date"])
    test_ref["ref_date"] = pd.to_datetime(test_ref["ref_date"])
    return history, customers, train_ref, test_ref


def build_features(
    ref_df: pd.DataFrame,
    history_df: pd.DataFrame,
    customers_df: pd.DataFrame,
    time_windows: Sequence[int] = DEFAULT_TIME_WINDOWS,
    numerical_cols: Sequence[str] = DEFAULT_NUMERICAL_COLS,
    categorical_cols: Sequence[str] = DEFAULT_CATEGORICAL_COLS,
) -> pd.DataFrame:
    """Build leakage-safe multi-horizon behavioral features for each reference customer.

    Leakage & determinism guarantees:
      - Strictly enforces `history.date < ref.ref_date` to eliminate look-ahead leakage.
      - Sorts merged transactions by `["cust_id", "date"]` before aggregating so `'last'`
        features are independent of raw CSV row order.
      - Avoids pandas 3.x chained-assignment mutations.
    """
    ref_clean = ref_df.copy()
    ref_clean["ref_date"] = pd.to_datetime(ref_clean["ref_date"])

    hist_clean = history_df.copy()
    hist_clean["date"] = pd.to_datetime(hist_clean["date"])

    # Filter strictly before ref_date and sort deterministically by customer & date
    merged = ref_clean[["cust_id", "ref_date"]].merge(hist_clean, on="cust_id", how="left")
    merged = merged.loc[merged["date"] < merged["ref_date"]].sort_values(
        ["cust_id", "date"], kind="mergesort"
    )

    feature_frames: list[pd.DataFrame] = [ref_clean]

    # 1. Multi-window rolling behavioral aggregates
    for days in time_windows:
        threshold_date = merged["ref_date"] - pd.to_timedelta(days, unit="D")
        window_df = merged.loc[merged["date"] >= threshold_date]

        agg_spec: dict[str, list[str]] = {col: ["mean", "sum", "std", "count"] for col in numerical_cols}
        agg_spec["date"] = ["count"]

        window_features = window_df.groupby("cust_id", sort=False).agg(agg_spec)
        window_features.columns = [
            f"{col}_{f'last_{days}d'}_{stat}" for col, stat in window_features.columns.to_flat_index()
        ]
        feature_frames.append(window_features.reset_index())

    # 2. Full-history customer aggregates
    overall_spec: dict[str, list[str]] = {"date": ["max", "count"]}
    for col in numerical_cols:
        overall_spec[col] = ["mean", "std", "sum", "last"]

    overall_features = merged.groupby("cust_id", sort=False).agg(overall_spec)
    overall_features.columns = [
        f"{col}_{stat}" for col, stat in overall_features.columns.to_flat_index()
    ]
    overall_features = overall_features.rename(
        columns={
            "date_count": "total_active_months",
            "date_max": "last_transaction_date",
        }
    ).reset_index()
    feature_frames.append(overall_features)

    # 3. Merge feature layers with static customer attributes
    df = reduce(lambda left, right: left.merge(right, on="cust_id", how="left"), feature_frames)
    df = df.merge(customers_df, on="cust_id", how="left")

    # 4. Derived behavioral, recency, intensity, and trend features
    recency_days = (df["ref_date"] - pd.to_datetime(df["last_transaction_date"])).dt.days
    fallback_recency = df["tenure"].fillna(0) * 30.0 + 90.0
    df["recency"] = recency_days.fillna(fallback_recency)

    df["avg_cc_amount_overall"] = df["cc_transaction_all_amt_sum"] / (
        df["cc_transaction_all_cnt_sum"] + 1e-6
    )
    df["avg_eft_amount_overall"] = df["mobile_eft_all_amt_sum"] / (
        df["mobile_eft_all_cnt_sum"] + 1e-6
    )

    if 90 in time_windows and 180 in time_windows:
        for col in ("cc_transaction_all_amt", "mobile_eft_all_amt", "cc_transaction_all_cnt"):
            last_90d = df[f"{col}_last_90d_sum"].fillna(0.0)
            prev_90d = df[f"{col}_last_180d_sum"].fillna(0.0) - last_90d
            df[f"{col}_trend_90d_vs_180d"] = (last_90d + 1e-6) / (prev_90d + 1e-6)

    df["activity_ratio_tenure"] = df["total_active_months"] / (df["tenure"] + 1e-6)
    df["inactive_months_total"] = df["tenure"] - df["total_active_months"]
    if 365 in time_windows:
        df["cc_usage_ratio"] = df["cc_transaction_all_cnt_last_365d_count"] / (
            df["date_last_365d_count"] + 1e-6
        )

    # 5. Clean missing values and enforce dtypes
    exclude_fill = {"cust_id", "churn"}
    numeric_cols_to_fill = [
        c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude_fill
    ]
    df[numeric_cols_to_fill] = df[numeric_cols_to_fill].fillna(0.0)

    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown").astype(str).astype("category")

    df = df.drop(columns=["last_transaction_date"], errors="ignore")
    gc.collect()
    return df
