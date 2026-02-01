"""Stacking ensemble: meta-learner over base model predictions.

Instead of a simple linear/log-odds blend of 2 models, trains a
second-level model on out-of-fold predictions from all base models.
This captures nonlinear complementarities between models.

Base models: LogReg, XGBoost, MLP, best RNN/TCN.
Meta-learner: Logistic regression on base model probabilities.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.models.evaluate import evaluate_predictions


class StackingEnsemble:
    """Two-level stacking ensemble.

    Level 0: Base model predictions (probabilities).
    Level 1: Logistic regression meta-learner.

    The meta-learner takes base model probabilities (and optionally their
    log-odds) as input and outputs final predictions.
    """

    def __init__(self, use_logodds: bool = True, C: float = 1.0):
        self.use_logodds = use_logodds
        self.meta = LogisticRegression(C=C, max_iter=1000, solver="lbfgs")
        self.scaler = StandardScaler()
        self.model_names: list[str] = []

    def _build_meta_features(self, base_preds: dict[str, np.ndarray]) -> np.ndarray:
        """Build meta-feature matrix from base model predictions.

        For each base model, includes the raw probability and optionally
        its log-odds transformation.
        """
        self.model_names = sorted(base_preds.keys())
        cols = []
        for name in self.model_names:
            p = np.clip(base_preds[name], 1e-7, 1 - 1e-7)
            cols.append(p)
            if self.use_logodds:
                cols.append(np.log(p / (1 - p)))
        return np.column_stack(cols)

    def fit(self, base_preds: dict[str, np.ndarray], y_true: np.ndarray):
        """Fit meta-learner on validation set base model predictions.

        Args:
            base_preds: {model_name: probabilities} on validation set.
            y_true: true labels for validation set.
        """
        X = self._build_meta_features(base_preds)
        X = self.scaler.fit_transform(X)
        self.meta.fit(X, y_true)

        # Report meta-learner weights
        coefs = self.meta.coef_[0]
        feat_names = []
        for name in self.model_names:
            feat_names.append(f"{name}_prob")
            if self.use_logodds:
                feat_names.append(f"{name}_logodds")
        print("  Meta-learner weights:")
        for fname, c in sorted(zip(feat_names, coefs), key=lambda x: abs(x[1]), reverse=True):
            print(f"    {fname:>25s}: {c:+.4f}")

    def predict_proba(self, base_preds: dict[str, np.ndarray]) -> np.ndarray:
        """Predict using meta-learner.

        Args:
            base_preds: {model_name: probabilities} — must have same keys as fit().
        """
        X = self._build_meta_features(base_preds)
        X = self.scaler.transform(X)
        return self.meta.predict_proba(X)[:, 1]

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "meta": self.meta,
                "scaler": self.scaler,
                "model_names": self.model_names,
                "use_logodds": self.use_logodds,
            }, f)

    def load(self, path: str | Path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.meta = data["meta"]
        self.scaler = data["scaler"]
        self.model_names = data["model_names"]
        self.use_logodds = data["use_logodds"]


def train_stacking_ensemble(
    val_preds: dict[str, np.ndarray],
    val_labels: np.ndarray,
    test_preds: dict[str, np.ndarray],
    test_labels: np.ndarray,
) -> tuple[StackingEnsemble, dict]:
    """Train and evaluate stacking ensemble.

    Args:
        val_preds: {model_name: val_probabilities} for fitting meta-learner.
        val_labels: true validation labels.
        test_preds: {model_name: test_probabilities} for evaluation.
        test_labels: true test labels.

    Returns:
        (ensemble, test_metrics)
    """
    print("\nStacking ensemble:")
    print(f"  Base models: {sorted(val_preds.keys())}")

    # Try with and without log-odds features
    best_ensemble = None
    best_val_loss = float("inf")
    for use_lo in [True, False]:
        tag = "+logodds" if use_lo else "prob-only"
        for C in [0.1, 1.0, 10.0]:
            ens = StackingEnsemble(use_logodds=use_lo, C=C)
            ens.fit(val_preds, val_labels)
            val_meta_preds = ens.predict_proba(val_preds)
            val_metrics = evaluate_predictions(val_labels, val_meta_preds)
            marker = ""
            if val_metrics["log_loss"] < best_val_loss:
                best_val_loss = val_metrics["log_loss"]
                best_ensemble = ens
                marker = " <-- best"
            print(f"  {tag} C={C}: val_loss={val_metrics['log_loss']:.4f}{marker}")

    # Evaluate best on test
    test_meta_preds = best_ensemble.predict_proba(test_preds)
    test_metrics = evaluate_predictions(test_labels, test_meta_preds)
    print(f"\n  Stacking test: acc={test_metrics['accuracy']:.3f}  loss={test_metrics['log_loss']:.4f}")

    best_ensemble.save("models/stacking_ensemble.pkl")
    return best_ensemble, test_metrics
