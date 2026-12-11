"""5-fold GBDT modeling stack, leakage-free OOF stacking, ensembling, and SHAP explainability."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import catboost as ctb
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OrdinalEncoder

from src.metrics import evaluate_predictions, ing_hubs_datathon_metric


@dataclass
class ChurnEnsembleBundle:
    """Serializable multi-family GBDT ensemble ready for batch inference."""

    feature_cols: list[str]
    categorical_cols: list[str]
    category_levels: dict[str, list[str]]
    lgb_models: list[Any]
    xgb_models: list[tuple[Any, OrdinalEncoder | None]]
    cat_models: list[Any]
    selected_strategy: str  # "weighted" | "stacking" | "lgbm" | "xgb" | "cat"
    weights: dict[str, float]
    meta_model: LogisticRegression | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def _align_features(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.feature_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required feature columns for inference: {missing[:10]}")
        X = df[self.feature_cols].copy()
        for col in self.categorical_cols:
            if col in X.columns:
                X[col] = X[col].astype("object").fillna("Unknown").astype(str)
        return X

    def predict_base_models(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        """Return fold-averaged churn probabilities for each base model family."""
        X_base = self._align_features(df)
        n = len(X_base)

        # LightGBM (consistent CategoricalDtype; unseen values mapped to 'Unknown')
        X_lgb = X_base.copy()
        for col in self.categorical_cols:
            if col in X_lgb.columns:
                levels = self.category_levels[col]
                mapped = X_lgb[col].where(X_lgb[col].isin(levels), "Unknown")
                X_lgb[col] = pd.Categorical(mapped, categories=levels)
        lgb_preds = np.mean([m.predict_proba(X_lgb)[:, 1] for m in self.lgb_models], axis=0)

        # XGBoost (per-fold OrdinalEncoder with unknown_value=-1)
        xgb_fold_preds = []
        for model, encoder in self.xgb_models:
            X_xgb = X_base.copy()
            if encoder is not None and self.categorical_cols:
                X_xgb[self.categorical_cols] = encoder.transform(
                    X_xgb[self.categorical_cols].astype(str)
                )
            xgb_fold_preds.append(model.predict_proba(X_xgb)[:, 1])
        xgb_preds = np.mean(xgb_fold_preds, axis=0)

        # CatBoost (string categorical columns)
        X_cat = X_base.copy()
        for col in self.categorical_cols:
            if col in X_cat.columns:
                X_cat[col] = X_cat[col].astype(str)
        cat_preds = np.mean([m.predict_proba(X_cat)[:, 1] for m in self.cat_models], axis=0)

        assert len(lgb_preds) == n and len(xgb_preds) == n and len(cat_preds) == n
        return {"lgbm": lgb_preds, "xgb": xgb_preds, "cat": cat_preds}

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Predict final churn probabilities (1D array clipped to [0, 1])."""
        base = self.predict_base_models(df)
        if self.selected_strategy == "stacking":
            if self.meta_model is None:
                raise RuntimeError("Stacking strategy selected but meta_model is None.")
            stack_X = np.column_stack([base["lgbm"], base["xgb"], base["cat"]])
            probs = self.meta_model.predict_proba(stack_X)[:, 1]
        elif self.selected_strategy == "weighted":
            probs = (
                self.weights["lgbm"] * base["lgbm"]
                + self.weights["xgb"] * base["xgb"]
                + self.weights["cat"] * base["cat"]
            )
        elif self.selected_strategy in base:
            probs = base[self.selected_strategy]
        else:
            raise ValueError(f"Unknown ensemble strategy: {self.selected_strategy}")
        return np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)


def run_optuna_lgbm_tuning(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    categorical_cols: list[str],
    n_splits: int = 5,
    n_trials: int = 100,
    n_estimators: int = 2000,
    early_stopping_rounds: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Optional Optuna hyperparameter search maximizing the official competition metric."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    pos_weight = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    def objective(trial: Any) -> float:
        params = {
            "objective": "binary",
            "metric": "auc",
            "random_state": seed,
            "verbosity": -1,
            "n_estimators": n_estimators,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.05),
            "num_leaves": trial.suggest_int("num_leaves", 20, 80),
            "max_depth": trial.suggest_int("max_depth", 5, 12),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.01, 5.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.01, 5.0),
            "scale_pos_weight": pos_weight,
        }
        oof = np.zeros(len(X_train), dtype=float)
        for tr_idx, va_idx in cv.split(X_train, y_train):
            model = lgb.LGBMClassifier(**params)
            model.fit(
                X_train.iloc[tr_idx],
                y_train.iloc[tr_idx],
                eval_set=[(X_train.iloc[va_idx], y_train.iloc[va_idx])],
                eval_metric="auc",
                callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
                categorical_feature=categorical_cols,
            )
            oof[va_idx] = model.predict_proba(X_train.iloc[va_idx])[:, 1]
        return ing_hubs_datathon_metric(y_train, oof)

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials)
    return dict(study.best_params)


def fit_oof_stacking(
    oof_matrix: np.ndarray,
    y_true: np.ndarray,
    test_matrix: np.ndarray | None = None,
    n_splits: int = 5,
    c_value: float = 0.1,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray | None, LogisticRegression]:
    """Train LogisticRegression meta-learner using out-of-fold CV to prevent in-sample leakage."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_meta = np.zeros(len(y_true), dtype=float)

    for tr_idx, va_idx in cv.split(oof_matrix, y_true):
        fold_meta = LogisticRegression(C=c_value, random_state=seed, max_iter=1000)
        fold_meta.fit(oof_matrix[tr_idx], y_true[tr_idx])
        oof_meta[va_idx] = fold_meta.predict_proba(oof_matrix[va_idx])[:, 1]

    final_meta = LogisticRegression(C=c_value, random_state=seed, max_iter=1000)
    final_meta.fit(oof_matrix, y_true)
    test_meta = (
        final_meta.predict_proba(test_matrix)[:, 1] if test_matrix is not None else None
    )
    return oof_meta, test_meta, final_meta


def compute_shap_importance(
    lgb_model: lgb.LGBMClassifier,
    X_df: pd.DataFrame,
    max_samples: int = 2000,
    seed: int = 42,
) -> tuple[pd.DataFrame | None, Any | None, pd.DataFrame | None]:
    """Compute mean absolute SHAP values via TreeExplainer with graceful fallback if unavailable."""
    try:
        import shap
    except ImportError:
        return None, None, None

    sample_n = min(len(X_df), max_samples)
    X_sample = X_df.sample(n=sample_n, random_state=seed) if len(X_df) > sample_n else X_df.copy()

    explainer = shap.TreeExplainer(lgb_model)
    raw_shap = explainer.shap_values(X_sample)
    if isinstance(raw_shap, list):
        shap_vals = np.asarray(raw_shap[-1], dtype=float)
    elif getattr(raw_shap, "ndim", 2) == 3:
        shap_vals = np.asarray(raw_shap[:, :, -1], dtype=float)
    else:
        shap_vals = np.asarray(raw_shap, dtype=float)

    mean_abs = np.abs(shap_vals).mean(axis=0)
    shap_df = (
        pd.DataFrame({"feature": X_sample.columns, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    return shap_df, shap_vals, X_sample


def train_ensemble_cv(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame | None,
    cfg: dict[str, Any],
    n_splits_override: int | None = None,
    stack_strategy_override: str | None = None,
    run_optuna_override: bool | None = None,
) -> dict[str, Any]:
    """Train 5-fold LightGBM, XGBoost, and CatBoost models and build the final ensemble."""
    seed = int(cfg.get("seed", 42))
    n_splits = int(n_splits_override or cfg.get("n_splits", 5))
    target_col = cfg.get("target_col", "churn")
    id_col = cfg.get("id_col", "cust_id")
    ref_date_col = cfg.get("ref_date_col", "ref_date")

    excluded = {id_col, ref_date_col, target_col}
    feature_cols = [c for c in train_df.columns if c not in excluded]
    categorical_cols = [
        c for c in feature_cols if isinstance(train_df[c].dtype, pd.CategoricalDtype) or train_df[c].dtype == "object"
    ]

    # Standardize categorical levels once from training data
    category_levels: dict[str, list[str]] = {}
    X_train_lgb = train_df[feature_cols].copy()
    X_test_lgb = test_df[feature_cols].copy() if test_df is not None else None
    X_train_cat = train_df[feature_cols].copy()
    X_test_cat = test_df[feature_cols].copy() if test_df is not None else None

    for col in categorical_cols:
        train_str = X_train_lgb[col].astype("object").fillna("Unknown").astype(str)
        levels = sorted(set(train_str.unique().tolist()).union({"Unknown"}))
        category_levels[col] = levels
        X_train_lgb[col] = pd.Categorical(train_str, categories=levels)
        X_train_cat[col] = train_str
        if X_test_lgb is not None and X_test_cat is not None:
            test_str = X_test_lgb[col].astype("object").fillna("Unknown").astype(str)
            test_mapped = test_str.where(test_str.isin(levels), "Unknown")
            X_test_lgb[col] = pd.Categorical(test_mapped, categories=levels)
            X_test_cat[col] = test_str

    y_train = train_df[target_col].astype(int).reset_index(drop=True)
    X_train_lgb = X_train_lgb.reset_index(drop=True)
    X_train_cat = X_train_cat.reset_index(drop=True)
    if X_test_lgb is not None and X_test_cat is not None:
        X_test_lgb = X_test_lgb.reset_index(drop=True)
        X_test_cat = X_test_cat.reset_index(drop=True)

    pos_weight = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))

    # Optional Optuna sweep for LightGBM
    optuna_cfg = cfg.get("optuna", {})
    do_optuna = run_optuna_override if run_optuna_override is not None else bool(optuna_cfg.get("enabled", False))

    lgb_cfg = dict(cfg["models"]["lightgbm"])
    lgb_es = int(lgb_cfg.pop("early_stopping_rounds", 100))
    if do_optuna:
        print(f"Running Optuna LightGBM sweep ({optuna_cfg.get('n_trials', 100)} trials)...")
        tuned_params = run_optuna_lgbm_tuning(
            X_train=X_train_lgb,
            y_train=y_train,
            categorical_cols=categorical_cols,
            n_splits=n_splits,
            n_trials=int(optuna_cfg.get("n_trials", 100)),
            n_estimators=int(optuna_cfg.get("n_estimators", 2000)),
            early_stopping_rounds=int(optuna_cfg.get("early_stopping_rounds", 100)),
            seed=seed,
        )
        lgb_cfg.update(tuned_params)
        print(f"Optuna best LightGBM params: {tuned_params}")

    lgb_cfg.setdefault("random_state", seed)
    lgb_cfg["scale_pos_weight"] = pos_weight

    xgb_cfg = dict(cfg["models"]["xgboost"])
    xgb_cfg.setdefault("random_state", seed)
    xgb_cfg["scale_pos_weight"] = pos_weight

    cat_cfg = dict(cfg["models"]["catboost"])
    cat_cfg.setdefault("random_seed", seed)
    cat_cfg.setdefault("allow_writing_files", False)
    cat_es = int(cat_cfg.pop("early_stopping_rounds", 100))

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    n_train = len(X_train_lgb)
    n_test = len(X_test_lgb) if X_test_lgb is not None else 0

    lgb_oof = np.zeros(n_train, dtype=float)
    xgb_oof = np.zeros(n_train, dtype=float)
    cat_oof = np.zeros(n_train, dtype=float)

    lgb_test = np.zeros(n_test, dtype=float) if n_test else None
    xgb_test = np.zeros(n_test, dtype=float) if n_test else None
    cat_test = np.zeros(n_test, dtype=float) if n_test else None

    lgb_models: list[lgb.LGBMClassifier] = []
    xgb_models: list[tuple[xgb.XGBClassifier, OrdinalEncoder | None]] = []
    cat_models: list[ctb.CatBoostClassifier] = []

    for fold, (tr_idx, va_idx) in enumerate(cv.split(X_train_lgb, y_train), start=1):
        print(f"--- Fold {fold}/{n_splits} ---")
        y_tr, y_va = y_train.iloc[tr_idx], y_train.iloc[va_idx]

        # 1. LightGBM
        lgb_model = lgb.LGBMClassifier(**lgb_cfg)
        lgb_model.fit(
            X_train_lgb.iloc[tr_idx],
            y_tr,
            eval_set=[(X_train_lgb.iloc[va_idx], y_va)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(lgb_es, verbose=False)],
            categorical_feature=categorical_cols,
        )
        lgb_oof[va_idx] = lgb_model.predict_proba(X_train_lgb.iloc[va_idx])[:, 1]
        if lgb_test is not None and X_test_lgb is not None:
            lgb_test += lgb_model.predict_proba(X_test_lgb)[:, 1] / n_splits
        lgb_models.append(lgb_model)

        # 2. XGBoost (fold-scoped OrdinalEncoder with safe unknown handling)
        X_tr_xgb = X_train_cat.iloc[tr_idx].copy()
        X_va_xgb = X_train_cat.iloc[va_idx].copy()
        X_te_xgb = X_test_cat.copy() if X_test_cat is not None else None
        encoder: OrdinalEncoder | None = None
        if categorical_cols:
            encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
                dtype=float,
            )
            X_tr_xgb[categorical_cols] = encoder.fit_transform(X_tr_xgb[categorical_cols])
            X_va_xgb[categorical_cols] = encoder.transform(X_va_xgb[categorical_cols])
            if X_te_xgb is not None:
                X_te_xgb[categorical_cols] = encoder.transform(X_te_xgb[categorical_cols])

        xgb_model = xgb.XGBClassifier(**xgb_cfg)
        xgb_model.fit(
            X_tr_xgb,
            y_tr,
            eval_set=[(X_va_xgb, y_va)],
            verbose=False,
        )
        xgb_oof[va_idx] = xgb_model.predict_proba(X_va_xgb)[:, 1]
        if xgb_test is not None and X_te_xgb is not None:
            xgb_test += xgb_model.predict_proba(X_te_xgb)[:, 1] / n_splits
        xgb_models.append((xgb_model, encoder))

        # 3. CatBoost
        cat_model = ctb.CatBoostClassifier(**cat_cfg)
        cat_model.fit(
            X_train_cat.iloc[tr_idx],
            y_tr,
            cat_features=categorical_cols,
            eval_set=(X_train_cat.iloc[va_idx], y_va),
            early_stopping_rounds=cat_es,
            verbose=False,
        )
        cat_oof[va_idx] = cat_model.predict_proba(X_train_cat.iloc[va_idx])[:, 1]
        if cat_test is not None and X_test_cat is not None:
            cat_test += cat_model.predict_proba(X_test_cat)[:, 1] / n_splits
        cat_models.append(cat_model)

    # Evaluate base learners
    metrics: dict[str, dict[str, float]] = {
        "lgbm": evaluate_predictions(y_train, lgb_oof),
        "xgb": evaluate_predictions(y_train, xgb_oof),
        "cat": evaluate_predictions(y_train, cat_oof),
    }

    # Ensemble A: Score-squared weighted average
    sq_scores = {k: metrics[k]["composite_score"] ** 2 for k in ("lgbm", "xgb", "cat")}
    sq_total = sum(sq_scores.values())
    weights = {k: float(v / sq_total) for k, v in sq_scores.items()}

    weighted_oof = weights["lgbm"] * lgb_oof + weights["xgb"] * xgb_oof + weights["cat"] * cat_oof
    weighted_test = (
        weights["lgbm"] * lgb_test + weights["xgb"] * xgb_test + weights["cat"] * cat_test
        if (lgb_test is not None and xgb_test is not None and cat_test is not None)
        else None
    )
    metrics["weighted"] = evaluate_predictions(y_train, weighted_oof)

    # Ensemble B: Leakage-free out-of-fold Logistic Regression stacking
    stack_train = np.column_stack([lgb_oof, xgb_oof, cat_oof])
    stack_test = (
        np.column_stack([lgb_test, xgb_test, cat_test])
        if (lgb_test is not None and xgb_test is not None and cat_test is not None)
        else None
    )
    stacking_c = float(cfg.get("ensemble", {}).get("stacking_c", 0.1))
    stacking_oof, stacking_test, meta_model = fit_oof_stacking(
        oof_matrix=stack_train,
        y_true=y_train.to_numpy(),
        test_matrix=stack_test,
        n_splits=n_splits,
        c_value=stacking_c,
        seed=seed,
    )
    metrics["stacking"] = evaluate_predictions(y_train, stacking_oof)

    requested_strategy = (
        stack_strategy_override or cfg.get("ensemble", {}).get("strategy", "auto")
    ).lower()
    if requested_strategy == "auto":
        selected_strategy = max(metrics, key=lambda name: metrics[name]["composite_score"])
    elif requested_strategy in metrics:
        selected_strategy = requested_strategy
    else:
        raise ValueError(f"Unsupported stack strategy: {requested_strategy}")

    oof_lookup = {
        "lgbm": lgb_oof,
        "xgb": xgb_oof,
        "cat": cat_oof,
        "weighted": weighted_oof,
        "stacking": stacking_oof,
    }
    test_lookup = {
        "lgbm": lgb_test,
        "xgb": xgb_test,
        "cat": cat_test,
        "weighted": weighted_test,
        "stacking": stacking_test,
    }

    # Fold-averaged LightGBM gain feature importance
    gain_importances = np.mean(
        [m.booster_.feature_importance(importance_type="gain") for m in lgb_models],
        axis=0,
    )
    importance_df = (
        pd.DataFrame({"feature": feature_cols, "lgbm_gain": gain_importances})
        .sort_values("lgbm_gain", ascending=False)
        .reset_index(drop=True)
    )

    # Optional SHAP analysis
    shap_cfg = cfg.get("explainability", {})
    shap_df = None
    if shap_cfg.get("compute_shap", True):
        shap_df, _, _ = compute_shap_importance(
            lgb_model=lgb_models[0],
            X_df=X_train_lgb,
            max_samples=int(shap_cfg.get("shap_sample_size", 2000)),
            seed=seed,
        )
        if shap_df is not None:
            importance_df = importance_df.merge(shap_df, on="feature", how="left")

    bundle = ChurnEnsembleBundle(
        feature_cols=feature_cols,
        categorical_cols=categorical_cols,
        category_levels=category_levels,
        lgb_models=lgb_models,
        xgb_models=xgb_models,
        cat_models=cat_models,
        selected_strategy=selected_strategy,
        weights=weights,
        meta_model=meta_model,
        metadata={
            "n_splits": n_splits,
            "seed": seed,
            "metrics": metrics,
            "selected_strategy": selected_strategy,
        },
    )

    return {
        "bundle": bundle,
        "metrics": metrics,
        "selected_strategy": selected_strategy,
        "weights": weights,
        "final_oof": oof_lookup[selected_strategy],
        "final_test": test_lookup[selected_strategy],
        "importance_df": importance_df,
        "shap_computed": shap_df is not None,
    }
