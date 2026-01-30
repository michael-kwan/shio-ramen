"""Backtest predictions on historical basho.

For each basho in the test period, predict every day's bouts and compute
accuracy vs actual results. Shows how predictions perform day-by-day.

Usage:
    python -m src.backtest [--year 2024]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.schema import BOUT_FEATURE_NAMES
from src.models.evaluate import evaluate_predictions


def backtest(year: int = 2024):
    """Run backtest on all basho in the given year using saved LogReg model."""
    from src.models.logreg import LogRegModel

    # Load feature CSV (built during training)
    csv_path = Path("data_features.csv")
    if not csv_path.exists():
        print("No data_features.csv found. Run training first.")
        return

    df = pd.read_csv(csv_path)
    df["year"] = df["bashoId"].astype(str).str[:4].astype(int)
    test_df = df[df["year"] == year].copy()

    if len(test_df) == 0:
        print(f"No data for year {year}")
        return

    model_path = Path("models/logreg.pkl")
    if not model_path.exists():
        print("No trained logreg model found.")
        return

    model = LogRegModel()
    model.load(model_path)

    basho_ids = sorted(test_df["bashoId"].astype(str).unique())
    print(f"Backtesting {len(basho_ids)} basho in {year}\n")

    overall_correct = 0
    overall_total = 0
    all_probs = []
    all_labels = []

    for basho_id in basho_ids:
        basho_df = test_df[test_df["bashoId"].astype(str) == basho_id]
        days = sorted(basho_df["day"].unique())

        print(f"{'='*50}")
        print(f"Basho {basho_id} ({len(basho_df)} bouts)")
        print(f"{'='*50}")

        basho_correct = 0
        basho_total = 0

        for day in days:
            day_df = basho_df[basho_df["day"] == day]
            probs = model.predict_proba(day_df)
            labels = day_df["label"].values

            preds = (probs >= 0.5).astype(int)
            correct = (preds == labels).sum()
            total = len(labels)

            basho_correct += correct
            basho_total += total
            overall_correct += correct
            overall_total += total
            all_probs.extend(probs.tolist())
            all_labels.extend(labels.tolist())

            print(f"  Day {day:>2d}: {correct}/{total} = {correct/total:.0%}")

        basho_acc = basho_correct / basho_total if basho_total else 0
        print(f"  {'Basho total':>8s}: {basho_correct}/{basho_total} = {basho_acc:.1%}\n")

    # Overall summary
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    metrics = evaluate_predictions(all_labels, all_probs)

    print(f"{'='*50}")
    print(f"OVERALL ({year})")
    print(f"{'='*50}")
    print(f"  Bouts: {overall_total}")
    print(f"  Accuracy: {overall_correct}/{overall_total} = {metrics['accuracy']:.1%}")
    print(f"  Log-loss: {metrics['log_loss']:.4f}")
    print(f"  Brier: {metrics['brier_score']:.4f}")

    # Accuracy by day across all basho
    print(f"\nAccuracy by day-of-basho:")
    for day in sorted(test_df["day"].unique()):
        day_mask = test_df["day"] == day
        day_probs = model.predict_proba(test_df[day_mask])
        day_labels = test_df[day_mask]["label"].values
        day_preds = (day_probs >= 0.5).astype(int)
        day_acc = (day_preds == day_labels).mean()
        print(f"  Day {day:>2d}: {day_acc:.1%} ({day_mask.sum()} bouts)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backtest predictions")
    parser.add_argument("--year", type=int, default=2024, help="Year to backtest")
    args = parser.parse_args()
    backtest(args.year)
