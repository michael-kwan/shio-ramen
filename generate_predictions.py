"""Generate predictions.csv from trained models + data.

Usage:
    # Full pipeline: scrape → import → train → predict
    python generate_predictions.py --year 2025

    # Skip scraping if data already exists
    python generate_predictions.py --year 2025 --skip-scrape

    # Use only logistic regression (faster, no GPU needed)
    python generate_predictions.py --year 2025 --logreg-only

Output:
    predictions.csv with columns:
        basho_id, day, east_id, west_id, east_shikona, west_shikona,
        prob_lr, prob_rnn, prob_blend, predicted_winner, actual_winner, correct
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def ensure_data(start_year: int, end_year: int, skip_scrape: bool):
    """Scrape + import data if not already present."""
    from src.data.database import DB_PATH

    if skip_scrape and DB_PATH.exists():
        print(f"[skip] Using existing DB at {DB_PATH}")
        return

    cache_dir = Path("src/data/cache")
    if not skip_scrape:
        print(f"Scraping data {start_year}–{end_year}...")
        result = subprocess.run(
            [sys.executable, "-m", "src.data.scraper",
             "--start-year", str(start_year),
             "--end-year", str(end_year)],
            check=True,
        )

    if not DB_PATH.exists() and cache_dir.exists():
        print("Importing JSON cache into SQLite...")
        from src.data.database import import_from_cache
        import_from_cache(cache_dir, DB_PATH)


def ensure_trained(logreg_only: bool):
    """Train models if not already trained."""
    logreg_path = Path("models/logreg.pkl")
    rnn_path = Path("models/lstm_best.pt")

    if logreg_path.exists() and (logreg_only or rnn_path.exists()):
        print("[skip] Models already trained.")
        return

    print("Training models...")
    cmd = [sys.executable, "-u", "-m", "src.train"]
    subprocess.run(cmd, check=True)


def generate(year: int, logreg_only: bool, output_path: Path):
    """Generate predictions for all bouts in `year` and write predictions.csv."""
    from src.models.logreg import LogRegModel
    from src.features.schema import BOUT_FEATURE_NAMES

    csv_path = Path("data_features.csv")
    if not csv_path.exists():
        print("data_features.csv not found — run training first.")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    df["basho_id_str"] = df["bashoId"].astype(str)
    df["year_int"] = df["basho_id_str"].str[:4].astype(int)
    pred_df = df[df["year_int"] == year].copy()

    if len(pred_df) == 0:
        print(f"No data for year {year}")
        sys.exit(1)

    print(f"Generating predictions for {len(pred_df)} bouts in {year}...")

    # Load logistic regression
    lr_model = None
    logreg_path = Path("models/logreg.pkl")
    if logreg_path.exists():
        lr_model = LogRegModel()
        lr_model.load(logreg_path)

    # Load RNN
    rnn_model = None
    if not logreg_only:
        rnn_path = Path("models/lstm_best.pt")
        if rnn_path.exists():
            import torch
            from src.predict import _load_rnn
            rnn_model = _load_rnn()

    # Load blend weights
    blend_path = Path("models/blend_weights.json")
    w_lr, w_rnn, blend_method = 0.55, 0.45, "linear"
    if blend_path.exists():
        bw = json.loads(blend_path.read_text())
        w_lr = bw.get("lr", w_lr)
        w_rnn = bw.get("rnn", w_rnn)
        blend_method = bw.get("method", blend_method)

    rows = []
    feat_cols = BOUT_FEATURE_NAMES

    for _, row in pred_df.iterrows():
        bout_vec = row[feat_cols].values.astype(float)
        label = int(row.get("label", -1))

        prob_lr = float(lr_model.predict_proba_single(bout_vec)) if lr_model else None

        # RNN predictions require sequences — use LR only for batch inference
        prob_rnn = None

        if prob_lr is not None and prob_rnn is not None:
            if blend_method == "logodds":
                p1c = np.clip(prob_lr, 1e-6, 1 - 1e-6)
                p2c = np.clip(prob_rnn, 1e-6, 1 - 1e-6)
                lo = w_lr * np.log(p1c / (1 - p1c)) + w_rnn * np.log(p2c / (1 - p2c))
                prob_blend = float(1.0 / (1.0 + np.exp(-lo)))
            else:
                prob_blend = (w_lr * prob_lr + w_rnn * prob_rnn) / (w_lr + w_rnn)
        elif prob_lr is not None:
            prob_blend = prob_lr
        elif prob_rnn is not None:
            prob_blend = prob_rnn
        else:
            prob_blend = 0.5

        predicted_winner = "east" if prob_blend >= 0.5 else "west"
        actual_winner = "east" if label == 1 else ("west" if label == 0 else "unknown")
        correct = int(predicted_winner == actual_winner) if label != -1 else None

        rows.append({
            "basho_id": str(row.get("bashoId", "")),
            "day": int(row.get("day", 0)),
            "east_id": int(row.get("eastId", 0)) if "eastId" in row else None,
            "west_id": int(row.get("westId", 0)) if "westId" in row else None,
            "east_shikona": row.get("eastShikona", ""),
            "west_shikona": row.get("westShikona", ""),
            "prob_lr": round(prob_lr, 4) if prob_lr is not None else None,
            "prob_rnn": round(prob_rnn, 4) if prob_rnn is not None else None,
            "prob_blend": round(prob_blend, 4),
            "predicted_winner": predicted_winner,
            "actual_winner": actual_winner,
            "correct": correct,
        })

    out = pd.DataFrame(rows)
    out.to_csv(output_path, index=False)
    print(f"\nWrote {len(out)} predictions to {output_path}")

    # Summary
    known = out[out["correct"].notna()]
    if len(known) > 0:
        acc = known["correct"].mean()
        print(f"Accuracy: {len(known)} bouts, {acc:.1%}")


def main():
    parser = argparse.ArgumentParser(description="Generate predictions.csv")
    parser.add_argument("--year", type=int, default=2025, help="Year to predict")
    parser.add_argument("--start-year", type=int, default=2010,
                        help="Start year for scraping training data")
    parser.add_argument("--skip-scrape", action="store_true",
                        help="Skip scraping if DB/cache already exists")
    parser.add_argument("--logreg-only", action="store_true",
                        help="Use only logistic regression (no RNN)")
    parser.add_argument("--output", type=str, default="predictions.csv",
                        help="Output CSV path")
    args = parser.parse_args()

    ensure_data(args.start_year, args.year, args.skip_scrape)
    ensure_trained(args.logreg_only)
    generate(args.year, args.logreg_only, Path(args.output))


if __name__ == "__main__":
    main()
