"""XGBoost model for sumo bout prediction.

Gradient-boosted trees naturally handle feature interactions and
non-linearities without explicit interaction terms. Typically outperforms
logistic regression on tabular data.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.schema import BOUT_FEATURE_NAMES


class XGBoostModel:
    """XGBoost wrapper with the same interface as LogRegModel."""

    def __init__(self, **kwargs):
        import xgboost as xgb

        defaults = dict(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_alpha=0.1,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
        )
        defaults.update(kwargs)
        self.model = xgb.XGBClassifier(**defaults)
        self.feature_names = list(BOUT_FEATURE_NAMES)

    def _get_X_y(self, df: pd.DataFrame):
        X = df[self.feature_names].values.astype(np.float32)
        y = df["label"].values.astype(np.float32)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X, y

    def train(self, train_df: pd.DataFrame, val_df: pd.DataFrame | None = None):
        X_train, y_train = self._get_X_y(train_df)
        fit_params: dict = {}
        if val_df is not None and len(val_df) > 0:
            X_val, y_val = self._get_X_y(val_df)
            fit_params["eval_set"] = [(X_val, y_val)]
            fit_params["verbose"] = 50
        else:
            fit_params["verbose"] = 50
        self.model.fit(X_train, y_train, **fit_params)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X, _ = self._get_X_y(df)
        return self.model.predict_proba(X)[:, 1]

    def predict_proba_flat(self, X: np.ndarray) -> np.ndarray:
        """Predict from raw numpy array (for stacking)."""
        X = np.nan_to_num(X.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        return self.model.predict_proba(X)[:, 1]

    def feature_importance(self, top_n: int = 15) -> list[tuple[str, float]]:
        importances = self.model.feature_importances_
        pairs = sorted(zip(self.feature_names, importances),
                       key=lambda x: x[1], reverse=True)
        return pairs[:top_n]

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "model": self.model,
                "feature_names": self.feature_names,
            }, f)

    def load(self, path: str | Path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.model = data["model"]
        self.feature_names = data.get("feature_names", list(BOUT_FEATURE_NAMES))


def train_xgboost(
    df: pd.DataFrame,
    val_year: int = 2023,
    test_year: int = 2024,
    sweep: bool = True,
) -> dict:
    """Train XGBoost with temporal split and optional hyperparameter sweep."""
    from src.models.evaluate import evaluate_predictions

    df = df.copy()
    df["year"] = df["bashoId"].astype(str).str[:4].astype(int)

    train_df = df[df["year"] < val_year]
    val_df = df[(df["year"] >= val_year) & (df["year"] < test_year)]
    test_df = df[df["year"] >= test_year]

    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    if sweep and len(val_df) > 0:
        print("\nXGBoost hyperparameter sweep:")
        best_loss = float("inf")
        best_params = {}
        sweep_configs = [
            {"max_depth": 4, "learning_rate": 0.05, "n_estimators": 500},
            {"max_depth": 6, "learning_rate": 0.05, "n_estimators": 500},
            {"max_depth": 6, "learning_rate": 0.03, "n_estimators": 800},
            {"max_depth": 8, "learning_rate": 0.05, "n_estimators": 500},
            {"max_depth": 6, "learning_rate": 0.05, "n_estimators": 500, "min_child_weight": 10},
            {"max_depth": 6, "learning_rate": 0.05, "n_estimators": 500, "subsample": 0.7, "colsample_bytree": 0.7},
        ]
        for params in sweep_configs:
            model = XGBoostModel(**params)
            model.train(train_df, val_df)
            probs = model.predict_proba(val_df)
            metrics = evaluate_predictions(val_df["label"].values, probs)
            marker = ""
            if metrics["log_loss"] < best_loss:
                best_loss = metrics["log_loss"]
                best_params = params
                marker = " <-- best"
            print(f"  {params}  val_loss={metrics['log_loss']:.4f}  val_acc={metrics['accuracy']:.3f}{marker}")

        print(f"\nBest XGB params: {best_params}")
    else:
        best_params = {}

    # Retrain on train+val with best params
    model = XGBoostModel(**best_params)
    train_plus_val = df[df["year"] < test_year]
    model.train(train_plus_val)

    # Feature importance
    print("\nTop 15 features by importance:")
    for name, imp in model.feature_importance(15):
        print(f"  {name:>35s}: {imp:.4f}")

    # Evaluate
    results = {}
    for name, split_df in [("val", val_df), ("test", test_df)]:
        if len(split_df) == 0:
            continue
        probs = model.predict_proba(split_df)
        labels = split_df["label"].values
        metrics = evaluate_predictions(labels, probs)
        results[name] = metrics
        print(f"\n{name}: {metrics}")

    model.save("models/xgboost.pkl")
    return results
