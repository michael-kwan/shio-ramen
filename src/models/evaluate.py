"""Evaluation metrics for bout prediction models."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import log_loss, accuracy_score, brier_score_loss


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """Compute evaluation metrics."""
    y_prob = np.clip(y_prob, 1e-7, 1 - 1e-7)
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "log_loss": float(log_loss(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
    }


def calibration_data(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict:
    """Compute calibration curve data."""
    bins = np.linspace(0, 1, n_bins + 1)
    centers, freqs, counts = [], [], []
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        if i == n_bins - 1:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        n = mask.sum()
        if n > 0:
            centers.append((bins[i] + bins[i + 1]) / 2)
            freqs.append(float(y_true[mask].mean()))
            counts.append(int(n))
    return {"bin_centers": centers, "bin_true_freq": freqs, "bin_counts": counts}


def evaluate_by_rank(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    rank_values: np.ndarray,
) -> dict:
    """Break down accuracy by rank tier of the east rikishi.

    rank_values should be the east rikishi's remapped rank value for each bout.
    Uses the remapped scale: Y=1-2, O=3-4, S=5-6, K=7-8, M=9-25, J=26+
    """
    tiers = {
        "Sanyaku (Y/O/S/K)": (0, 9),
        "Upper Maegashira (M1-M5)": (9, 14),
        "Mid Maegashira (M6-M10)": (14, 19),
        "Lower Maegashira (M11+)": (19, 26),
        "Juryo": (26, 100),
    }
    results = {}
    for tier_name, (lo, hi) in tiers.items():
        mask = (rank_values >= lo) & (rank_values < hi)
        n = mask.sum()
        if n > 0:
            metrics = evaluate_predictions(y_true[mask], y_prob[mask])
            metrics["count"] = int(n)
            results[tier_name] = metrics
    return results


def calibrate_predictions(
    y_true_val: np.ndarray,
    y_prob_val: np.ndarray,
    y_prob_test: np.ndarray,
    method: str = "isotonic",
) -> np.ndarray:
    """Calibrate predictions using validation set, apply to test set.

    Args:
        y_true_val: true labels on validation set
        y_prob_val: raw predictions on validation set
        y_prob_test: raw predictions on test set to calibrate
        method: "platt" (logistic) or "isotonic"

    Returns calibrated test predictions.
    """
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.base import BaseEstimator, ClassifierMixin

    class _PreCalibrated(BaseEstimator, ClassifierMixin):
        """Wrapper to use sklearn calibration on pre-computed probabilities."""
        classes_ = np.array([0, 1])

        def fit(self, X, y):
            return self

        def predict_proba(self, X):
            return np.column_stack([1 - X.ravel(), X.ravel()])

    base = _PreCalibrated()
    cal_method = "sigmoid" if method == "platt" else "isotonic"
    calibrator = CalibratedClassifierCV(base, cv="prefit", method=cal_method)
    calibrator.fit(y_prob_val.reshape(-1, 1), y_true_val)
    calibrated = calibrator.predict_proba(y_prob_test.reshape(-1, 1))[:, 1]
    return calibrated


def walk_forward_cv(
    df: "pd.DataFrame",
    train_fn,
    predict_fn,
    year_col: str = "year",
    n_splits: int = 4,
    first_test_year: int = 2021,
) -> dict:
    """Walk-forward (expanding window) cross-validation for time-series data.

    For each fold, train on all data before test_year, evaluate on test_year.
    This avoids data leakage from future bouts.

    Args:
        df: DataFrame with features and labels, must have year_col column.
        train_fn: callable(train_df) -> model — trains and returns a model.
        predict_fn: callable(model, test_df) -> np.ndarray — returns probabilities.
        year_col: column name containing the year.
        n_splits: number of folds (consecutive years).
        first_test_year: first year used as test set.

    Returns dict with per-fold and aggregate metrics.
    """
    fold_results = []
    all_probs = []
    all_labels = []

    for i in range(n_splits):
        test_year = first_test_year + i
        train_df = df[df[year_col] < test_year]
        test_df = df[df[year_col] == test_year]
        if len(train_df) == 0 or len(test_df) == 0:
            continue

        model = train_fn(train_df)
        probs = predict_fn(model, test_df)
        labels = test_df["label"].values

        metrics = evaluate_predictions(labels, probs)
        metrics["year"] = test_year
        metrics["n_train"] = len(train_df)
        metrics["n_test"] = len(test_df)
        fold_results.append(metrics)
        all_probs.extend(probs.tolist())
        all_labels.extend(labels.tolist())

        print(f"  Fold {i+1}: test_year={test_year}  "
              f"train={len(train_df)}  test={len(test_df)}  "
              f"acc={metrics['accuracy']:.3f}  loss={metrics['log_loss']:.4f}")

    overall = evaluate_predictions(np.array(all_labels), np.array(all_probs))
    return {"folds": fold_results, "overall": overall}


def plot_calibration(
    predictions: dict[str, tuple[np.ndarray, np.ndarray]],
    save_path: str = "calibration.png",
):
    """Generate calibration plot comparing multiple models.

    Args:
        predictions: {model_name: (y_true, y_prob)}
        save_path: output file path
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))

    # Calibration curves
    ax1.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect")
    for name, (y_true, y_prob) in predictions.items():
        cal = calibration_data(y_true, y_prob)
        metrics = evaluate_predictions(y_true, y_prob)
        label = f"{name} (acc={metrics['accuracy']:.1%}, loss={metrics['log_loss']:.3f})"
        ax1.plot(cal["bin_centers"], cal["bin_true_freq"], "o-", label=label)
    ax1.set_xlabel("Predicted probability")
    ax1.set_ylabel("Observed frequency")
    ax1.set_title("Calibration")
    ax1.legend(fontsize=8)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)

    # Prediction distribution
    for name, (y_true, y_prob) in predictions.items():
        ax2.hist(y_prob, bins=30, alpha=0.5, label=name, density=True)
    ax2.set_xlabel("Predicted probability")
    ax2.set_ylabel("Density")
    ax2.set_title("Prediction Distribution")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {save_path}")
