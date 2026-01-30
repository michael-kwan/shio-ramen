"""Logistic regression baseline model with hyperparameter sweep."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.features.schema import BOUT_FEATURE_NAMES


class LogRegModel:
    def __init__(self, C: float = 1.0, penalty: str = "l2"):
        self.scaler = StandardScaler()
        solver = "saga" if penalty == "l1" else "lbfgs"
        self.model = LogisticRegression(C=C, penalty=penalty, max_iter=1000, solver=solver)
        self.feature_names = list(BOUT_FEATURE_NAMES)

    def _get_X_y(self, df: pd.DataFrame):
        X = df[self.feature_names].values.astype(np.float32)
        y = df["label"].values.astype(np.float32)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X, y

    @staticmethod
    def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
        """Add interaction features to the dataframe."""
        df = df.copy()
        df["ix_rank_x_weight"] = df["rank_diff"] * df["weight_diff"]
        df["ix_h2h_x_total"] = df["h2h_win_rate"] * df["h2h_total_bouts"]
        df["ix_rank_x_career_wr"] = df["rank_diff"] * df["diff_career_win_rate"]
        df["ix_age_x_form"] = df["age_diff"] * df["diff_last_3_basho_wr"]
        return df

    INTERACTION_FEATURES = [
        "ix_rank_x_weight",
        "ix_h2h_x_total",
        "ix_rank_x_career_wr",
        "ix_age_x_form",
    ]

    def train(self, train_df: pd.DataFrame, use_interactions: bool = True):
        if use_interactions:
            train_df = self.add_interaction_features(train_df)
            self.feature_names = list(BOUT_FEATURE_NAMES) + self.INTERACTION_FEATURES
        X, y = self._get_X_y(train_df)
        X = self.scaler.fit_transform(X)
        self.model.fit(X, y)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if any(f.startswith("ix_") for f in self.feature_names):
            df = self.add_interaction_features(df)
        X, _ = self._get_X_y(df)
        X = self.scaler.transform(X)
        return self.model.predict_proba(X)[:, 1]

    def predict_proba_single(self, features: np.ndarray) -> float:
        X = np.nan_to_num(features.reshape(1, -1), nan=0.0, posinf=0.0, neginf=0.0)
        # Pad with interaction features (zeros — caller should provide full vector)
        if X.shape[1] < len(self.feature_names):
            X = np.pad(X, ((0, 0), (0, len(self.feature_names) - X.shape[1])))
        X = self.scaler.transform(X)
        return float(self.model.predict_proba(X)[0, 1])

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "scaler": self.scaler,
                "model": self.model,
                "feature_names": self.feature_names,
            }, f)

    def load(self, path: str | Path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.scaler = data["scaler"]
        self.model = data["model"]
        self.feature_names = data.get("feature_names", list(BOUT_FEATURE_NAMES))


def train_logreg(
    df: pd.DataFrame,
    val_year: int = 2023,
    test_year: int = 2024,
    sweep: bool = True,
) -> dict:
    """Train logistic regression with temporal split and optional hyperparam sweep."""
    from src.models.evaluate import evaluate_predictions

    df = df.copy()
    df["year"] = df["bashoId"].astype(str).str[:4].astype(int)

    train_df = df[df["year"] < val_year]
    val_df = df[(df["year"] >= val_year) & (df["year"] < test_year)]
    test_df = df[df["year"] >= test_year]

    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    if sweep and len(val_df) > 0:
        print("\nHyperparameter sweep:")
        best_C = 1.0
        best_val_loss = float("inf")
        best_interactions = False
        best_penalty = "l2"
        for penalty in ["l2", "l1"]:
            for C in [0.01, 0.1, 1.0, 10.0]:
                for use_ix in [False, True]:
                    model = LogRegModel(C=C, penalty=penalty)
                    model.train(train_df, use_interactions=use_ix)
                    probs = model.predict_proba(val_df)
                    metrics = evaluate_predictions(val_df["label"].values, probs)
                    tag = "+ix" if use_ix else "   "
                    marker = ""
                    if metrics["log_loss"] < best_val_loss:
                        best_val_loss = metrics["log_loss"]
                        best_C = C
                        best_interactions = use_ix
                        best_penalty = penalty
                        marker = " <-- best"
                    print(f"  {penalty} C={C:<5} {tag}  val_acc={metrics['accuracy']:.3f}  val_loss={metrics['log_loss']:.4f}{marker}")
        print(f"\nBest: penalty={best_penalty}, C={best_C}, interactions={best_interactions}")
    else:
        best_C = 1.0
        best_interactions = True
        best_penalty = "l2"

    model = LogRegModel(C=best_C, penalty=best_penalty)
    model.train(train_df, use_interactions=best_interactions)

    # Feature importance report
    coefs = model.model.coef_[0]
    feat_names = model.feature_names
    importance = sorted(zip(feat_names, coefs), key=lambda x: abs(x[1]), reverse=True)
    print("\nTop 15 features by |coefficient|:")
    for name, coef in importance[:15]:
        print(f"  {name:>35s}: {coef:+.4f}")
    if best_penalty == "l1":
        n_zero = sum(1 for _, c in importance if abs(c) < 1e-6)
        print(f"\n  L1 zeroed out {n_zero}/{len(importance)} features")

    results = {}
    for name, split_df in [("val", val_df), ("test", test_df)]:
        if len(split_df) == 0:
            continue
        probs = model.predict_proba(split_df)
        labels = split_df["label"].values
        metrics = evaluate_predictions(labels, probs)
        results[name] = metrics
        print(f"\n{name}: {metrics}")

    model.save("models/logreg.pkl")
    return results
