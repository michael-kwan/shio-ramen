"""Full training pipeline: rebuild features, train all models, evaluate."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.api_client import SumoAPIClient
from src.features.builder import FeatureBuilder
from src.features.schema import BOUT_FEATURE_NAMES, RIKISHI_FEATURES, MATCHUP_FEATURES, SEQ_STEP_DIM
from src.models.evaluate import evaluate_predictions, evaluate_by_rank, plot_calibration, walk_forward_cv
from src.models.logreg import LogRegModel, train_logreg
from src.models.lstm import SumoBoutDataset, SumoLSTM, train_lstm

LOG_DIR = Path("logs")
CACHE_DIR = Path("cache")
CSV_PATH = Path("data_features.csv")
SEQ_CACHE_PATH = CACHE_DIR / "sequences.npz"
BUILDER_STATE_PATH = CACHE_DIR / "builder_state.pkl"


def load_data_from_db() -> tuple[pd.DataFrame, FeatureBuilder]:
    """Load data from SQLite database. Falls back to JSON cache if DB doesn't exist."""
    from src.data.database import DB_PATH, get_connection, init_db, import_from_cache, load_profiles, load_matches, load_banzuke

    if not DB_PATH.exists():
        print("No SQLite database found. Importing from JSON cache...")
        cache = Path("src/data/cache")
        if cache.exists():
            import_from_cache(cache, DB_PATH)
        else:
            raise FileNotFoundError("No cache or database found. Run scraper first.")

    conn = get_connection(DB_PATH)

    print("Loading from SQLite...")
    profiles = load_profiles(conn)
    print(f"  {len(profiles)} profiles loaded")
    all_matches = load_matches(conn)
    print(f"  {len(all_matches)} matches loaded")
    banzuke = load_banzuke(conn)
    print(f"  {len(banzuke)} basho loaded")
    conn.close()

    print("Building features...")
    builder = FeatureBuilder()
    builder.load_rikishi_profiles(profiles)
    builder.load_matches(all_matches)
    builder.load_banzuke(banzuke)

    df = builder.build_bout_features()
    print(f"  {len(df)} bout feature vectors built")
    return df, builder


def load_data_from_cache() -> tuple[pd.DataFrame, FeatureBuilder]:
    """Rebuild feature dataset from cached API data. Returns (df, builder)."""
    cache = Path("src/data/cache")

    # Load banzuke
    print("Loading banzuke...")
    banzuke = {}
    for f in sorted(cache.glob("api_basho_*_banzuke_*")):
        data = json.loads(f.read_text())
        if not isinstance(data, dict):
            continue
        bid = data.get("bashoId", "")
        if not bid:
            continue
        entries = {}
        for side in ("east", "west"):
            for e in data.get(side, []):
                rid = e.get("rikishiID")
                if rid:
                    entries[int(rid)] = e
        banzuke[bid] = entries
    print(f"  {len(banzuke)} basho loaded")

    # Load profiles
    print("Loading profiles...")
    profiles = {}
    for f in cache.glob("api_rikishi_*"):
        if "matches" in f.name or "banzuke" in f.name or "rikishis" in f.name:
            continue
        data = json.loads(f.read_text())
        if isinstance(data, dict) and "id" in data:
            profiles[data["id"]] = data
    print(f"  {len(profiles)} profiles loaded")

    # Load matches
    print("Loading matches...")
    all_matches = []
    seen = set()
    for f in sorted(cache.glob("api_rikishi_*_matches_*")):
        data = json.loads(f.read_text())
        records = data.get("records", []) if isinstance(data, dict) else data
        for m in records:
            key = (m.get("bashoId"), m.get("day"), m.get("eastId"), m.get("westId"))
            if key not in seen:
                seen.add(key)
                all_matches.append(m)
    all_matches.sort(key=lambda m: (m.get("bashoId", ""), m.get("day", 0)))
    print(f"  {len(all_matches)} unique matches loaded")

    # Build features
    print("Building features...")
    builder = FeatureBuilder()
    builder.load_rikishi_profiles(profiles)
    builder.load_matches(all_matches)
    builder.load_banzuke(banzuke)

    df = builder.build_bout_features()
    print(f"  {len(df)} bout feature vectors built")
    return df, builder


class _TeeWriter:
    """Write to both stdout and a log file."""

    def __init__(self, log_path: Path):
        self.terminal = sys.stdout
        self.log = open(log_path, "w")

    def write(self, msg):
        self.terminal.write(msg)
        self.log.write(msg)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


def _setup_logging() -> Path:
    """Set up tee logging to stdout + timestamped log file. Returns log path."""
    LOG_DIR.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"train_{ts}.log"
    tee = _TeeWriter(log_path)
    sys.stdout = tee
    sys.stderr = tee
    return log_path


def _save_builder_state(builder: FeatureBuilder):
    """Pickle builder state needed for sequence building and evaluation."""
    CACHE_DIR.mkdir(exist_ok=True)
    state = {
        "accums": builder._accums,
        "banzuke": builder.banzuke,
        "profiles": builder.profiles,
    }
    with open(BUILDER_STATE_PATH, "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  Saved builder state to {BUILDER_STATE_PATH}")


def _load_builder_state() -> FeatureBuilder:
    """Load builder state from cache."""
    with open(BUILDER_STATE_PATH, "rb") as f:
        state = pickle.load(f)
    builder = FeatureBuilder()
    builder._accums = state["accums"]
    builder.banzuke = state["banzuke"]
    builder.profiles = state["profiles"]
    return builder


def _predict_seq_model(model, dataset, batch_size=128):
    """Get predictions from a sequence model on a dataset."""
    model.eval()
    preds, labs = [], []
    with torch.no_grad():
        for sa, sb, mf, lb in DataLoader(dataset, batch_size=batch_size):
            preds.append(model(sa, sb, mf).numpy())
            labs.append(lb.numpy())
    return np.concatenate(preds), np.concatenate(labs)


def main():
    parser = argparse.ArgumentParser(description="Train sumo prediction models")
    parser.add_argument("--rebuild", action="store_true",
                        help="Force rebuild features from scratch (ignore cache)")
    parser.add_argument("--focal-loss", action="store_true",
                        help="Use focal loss instead of BCE for neural models")
    parser.add_argument("--label-smoothing", type=float, default=0.0,
                        help="Label smoothing amount (e.g. 0.05)")
    args = parser.parse_args()

    log_path = _setup_logging()
    print(f"Logging to {log_path}")

    Path("models").mkdir(exist_ok=True)
    CACHE_DIR.mkdir(exist_ok=True)

    # 1. Build or load features
    builder = None
    if CSV_PATH.exists() and not args.rebuild:
        print(f"Loading cached features from {CSV_PATH}...")
        df = pd.read_csv(CSV_PATH)
        print(f"  {len(df)} rows loaded from cache")
    else:
        print("Building features from scratch...")
        df, builder = load_data_from_db()
        df.to_csv(CSV_PATH, index=False)
        _save_builder_state(builder)

    # Common temporal split masks
    years = df["bashoId"].astype(str).str[:4].astype(int)
    train_mask = years < 2023
    val_mask = (years >= 2023) & (years < 2024)
    test_mask = years >= 2024

    X_all = df[BOUT_FEATURE_NAMES].values.astype(np.float32)
    X_all = np.nan_to_num(X_all, nan=0.0, posinf=0.0, neginf=0.0)
    y_all = df["label"].values.astype(np.float32)

    # ================================================================
    # 2. LOGISTIC REGRESSION
    # ================================================================
    print("\n" + "=" * 60)
    print("LOGISTIC REGRESSION")
    print("=" * 60)
    lr_results = train_logreg(df, val_year=2023, test_year=2024, sweep=True)

    # Walk-forward cross-validation
    print("\n" + "=" * 60)
    print("WALK-FORWARD CROSS-VALIDATION (LogReg)")
    print("=" * 60)

    df_cv = df.copy()
    df_cv["year"] = df_cv["bashoId"].astype(str).str[:4].astype(int)

    def _cv_train(train_df):
        m = LogRegModel()
        m.train(train_df, use_interactions=True)
        return m

    def _cv_predict(model, test_df):
        return model.predict_proba(test_df)

    cv_results = walk_forward_cv(df_cv, _cv_train, _cv_predict,
                                  n_splits=4, first_test_year=2021)
    print(f"\n  Overall CV: {cv_results['overall']}")

    # ================================================================
    # 2b. XGBOOST
    # ================================================================
    print("\n" + "=" * 60)
    print("XGBOOST")
    print("=" * 60)
    try:
        from src.models.xgboost_model import XGBoostModel, train_xgboost
        xgb_results = train_xgboost(df, val_year=2023, test_year=2024, sweep=True)
    except ImportError:
        print("  xgboost not installed, skipping. Install with: pip install xgboost")
        xgb_results = None

    # ================================================================
    # 2c. RIKISHI2VEC PRETRAINING
    # ================================================================
    print("\n" + "=" * 60)
    print("RIKISHI2VEC PRETRAINING")
    print("=" * 60)
    from src.models.rikishi2vec import (
        Rikishi2Vec, train_rikishi2vec, build_rikishi_id_mapping,
        save_rikishi2vec, load_rikishi2vec,
    )

    # Build ID mapping and pretrain on training data only
    id_map = build_rikishi_id_mapping(df)
    n_rikishi = len(id_map)
    print(f"  {n_rikishi} unique rikishi")

    train_df_r2v = df[train_mask]
    r2v_east = np.array([id_map[int(x)] for x in train_df_r2v["eastId"]])
    r2v_west = np.array([id_map[int(x)] for x in train_df_r2v["westId"]])
    r2v_labels = train_df_r2v["label"].values.astype(np.float32)

    r2v_model = train_rikishi2vec(
        r2v_east, r2v_west, r2v_labels,
        n_rikishi=n_rikishi, embed_dim=16, epochs=20, lr=1e-3,
    )
    save_rikishi2vec(r2v_model, id_map, "models/rikishi2vec.pt")

    # Extract embeddings for all bouts as additional features
    print("\n  Adding Rikishi2Vec embeddings to flat features...")
    all_embeddings = r2v_model.get_all_embeddings()  # (n_rikishi, 32)
    embed_dim_total = all_embeddings.shape[1]

    east_indices = np.array([id_map.get(int(x), 0) for x in df["eastId"]])
    west_indices = np.array([id_map.get(int(x), 0) for x in df["westId"]])
    east_embeds = all_embeddings[east_indices]  # (N, 32)
    west_embeds = all_embeddings[west_indices]  # (N, 32)
    embed_diff = east_embeds - west_embeds  # (N, 32) — differenced like other features

    # ================================================================
    # 2d. MLP BASELINE
    # ================================================================
    print("\n" + "=" * 60)
    print("MLP BASELINE")
    print("=" * 60)
    from src.models.mlp import SumoMLP, BoutFlatDataset, train_mlp
    from sklearn.preprocessing import StandardScaler

    mlp_scaler = StandardScaler()
    X_train_s = mlp_scaler.fit_transform(X_all[train_mask])
    X_val_s = mlp_scaler.transform(X_all[val_mask])
    X_test_s = mlp_scaler.transform(X_all[test_mask])

    mlp_train_ds = BoutFlatDataset(X_train_s, y_all[train_mask])
    mlp_val_ds = BoutFlatDataset(X_val_s, y_all[val_mask])
    mlp_test_ds = BoutFlatDataset(X_test_s, y_all[test_mask])

    mlp_model = train_mlp(mlp_train_ds, mlp_val_ds, epochs=30, hidden_dim=128, dropout=0.3)
    mlp_model.eval()
    with torch.no_grad():
        mlp_test_preds = mlp_model(mlp_test_ds.X).numpy()
    mlp_test_metrics = evaluate_predictions(y_all[test_mask], mlp_test_preds)
    print(f"\nMLP Test: {mlp_test_metrics}")

    # ================================================================
    # 2e. MLP + RIKISHI2VEC EMBEDDINGS
    # ================================================================
    print("\n" + "=" * 60)
    print("MLP + RIKISHI2VEC")
    print("=" * 60)

    # Augment flat features with embedding differences
    X_aug = np.concatenate([X_all, embed_diff], axis=1).astype(np.float32)
    mlp_r2v_scaler = StandardScaler()
    X_aug_train = mlp_r2v_scaler.fit_transform(X_aug[train_mask])
    X_aug_val = mlp_r2v_scaler.transform(X_aug[val_mask])
    X_aug_test = mlp_r2v_scaler.transform(X_aug[test_mask])

    mlp_r2v_train = BoutFlatDataset(X_aug_train, y_all[train_mask])
    mlp_r2v_val = BoutFlatDataset(X_aug_val, y_all[val_mask])
    mlp_r2v_test = BoutFlatDataset(X_aug_test, y_all[test_mask])

    mlp_r2v_model = train_mlp(mlp_r2v_train, mlp_r2v_val, epochs=30,
                               hidden_dim=128, dropout=0.3)
    mlp_r2v_model.eval()
    with torch.no_grad():
        mlp_r2v_test_preds = mlp_r2v_model(mlp_r2v_test.X).numpy()
    mlp_r2v_metrics = evaluate_predictions(y_all[test_mask], mlp_r2v_test_preds)
    print(f"\nMLP+R2V Test: {mlp_r2v_metrics}")

    # ================================================================
    # 3. SEQUENCE MODELS (RNN + TCN) WITH FOCAL LOSS
    # ================================================================
    print("\n" + "=" * 60)
    print("SEQUENCE MODELS (RNN + TCN)")
    print("=" * 60)

    SEQ_LEN = 30

    if SEQ_CACHE_PATH.exists() and not args.rebuild:
        print(f"Loading cached sequences from {SEQ_CACHE_PATH}...")
        data = np.load(SEQ_CACHE_PATH)
        seqs_a, seqs_b, matchups, labels = data["seqs_a"], data["seqs_b"], data["matchups"], data["labels"]
        print(f"  Loaded {len(labels)} sequences")
    else:
        if builder is None:
            print("Loading builder state for sequence building...")
            builder = _load_builder_state()
        seqs_a, seqs_b, matchups, labels = builder.build_rich_sequences(df, seq_len=SEQ_LEN)
        np.savez(SEQ_CACHE_PATH, seqs_a=seqs_a, seqs_b=seqs_b, matchups=matchups, labels=labels)
        print(f"  Saved sequences to {SEQ_CACHE_PATH}")

    seq_dim = SEQ_STEP_DIM
    matchup_dim = matchups.shape[-1]

    train_ds = SumoBoutDataset(seqs_a[train_mask], seqs_b[train_mask], matchups[train_mask], labels[train_mask])
    val_ds = SumoBoutDataset(seqs_a[val_mask], seqs_b[val_mask], matchups[val_mask], labels[val_mask])
    test_ds = SumoBoutDataset(seqs_a[test_mask], seqs_b[test_mask], matchups[test_mask], labels[test_mask])

    print(f"\nTrain: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    if args.focal_loss:
        print(f"  Using focal loss (label_smoothing={args.label_smoothing})")

    best_test_metrics = None
    best_config = None
    best_model_state = None
    best_model_info = None

    # RNN configs
    configs = [
        {"rnn_type": "gru", "hidden_dim": 64, "dropout": 0.3, "weight_decay": 1e-4},
        {"rnn_type": "gru", "hidden_dim": 64, "dropout": 0.3, "weight_decay": 1e-4, "use_attention": True},
        {"rnn_type": "gru", "hidden_dim": 32, "dropout": 0.4, "weight_decay": 1e-3},
        {"rnn_type": "gru", "hidden_dim": 32, "dropout": 0.4, "weight_decay": 1e-3, "use_attention": True},
        {"rnn_type": "gru", "hidden_dim": 64, "dropout": 0.3, "weight_decay": 1e-4, "use_transformer": True},
        {"rnn_type": "gru", "hidden_dim": 32, "dropout": 0.3, "weight_decay": 1e-4, "use_transformer": True},
    ]

    rnn_results = {}
    for cfg in configs:
        print(f"\n--- Config: {cfg} ---")
        model = train_lstm(
            train_ds, val_ds, epochs=30, batch_size=128, lr=1e-3,
            input_dim=seq_dim, matchup_dim=matchup_dim,
            use_focal_loss=args.focal_loss,
            label_smoothing=args.label_smoothing,
            **cfg,
        )

        tp, tl = _predict_seq_model(model, test_ds)
        metrics = evaluate_predictions(tl, tp)
        if cfg.get("use_transformer"):
            type_tag = "transformer"
        elif cfg.get("use_attention"):
            type_tag = f"{cfg['rnn_type']}_attn"
        else:
            type_tag = cfg["rnn_type"]
        tag = f"{type_tag}_h{cfg['hidden_dim']}_d{cfg['dropout']}"
        rnn_results[tag] = {"metrics": metrics, "preds": tp, "labels": tl}
        print(f"  Test: {metrics}")

        if best_test_metrics is None or metrics["log_loss"] < best_test_metrics["log_loss"]:
            best_test_metrics = metrics
            best_config = tag
            best_model_state = model.state_dict().copy()
            best_model_info = {
                "rnn_type": cfg["rnn_type"],
                "hidden_dim": cfg["hidden_dim"],
                "use_attention": cfg.get("use_attention", False),
                "use_transformer": cfg.get("use_transformer", False),
                "seq_len": SEQ_LEN,
            }

    # TCN configs
    print("\n--- TCN Models ---")
    from src.models.tcn import SumoTCN

    tcn_configs = [
        {"hidden_dim": 64, "num_layers": 3, "kernel_size": 3, "dropout": 0.3},
        {"hidden_dim": 32, "num_layers": 3, "kernel_size": 3, "dropout": 0.3},
        {"hidden_dim": 64, "num_layers": 4, "kernel_size": 3, "dropout": 0.3},
    ]

    for tcn_cfg in tcn_configs:
        print(f"\n--- TCN Config: {tcn_cfg} ---")
        tcn_model = SumoTCN(
            input_dim=seq_dim,
            matchup_dim=matchup_dim,
            **tcn_cfg,
        )

        # Train TCN using same loop as RNN
        tcn_model = _train_seq_model(
            tcn_model, train_ds, val_ds,
            epochs=30, batch_size=128, lr=1e-3,
            weight_decay=1e-4,
            use_focal_loss=args.focal_loss,
            label_smoothing=args.label_smoothing,
        )

        tp, tl = _predict_seq_model(tcn_model, test_ds)
        metrics = evaluate_predictions(tl, tp)
        tag = f"tcn_h{tcn_cfg['hidden_dim']}_L{tcn_cfg['num_layers']}_k{tcn_cfg['kernel_size']}"
        rnn_results[tag] = {"metrics": metrics, "preds": tp, "labels": tl}
        print(f"  Test: {metrics}")

        if best_test_metrics is None or metrics["log_loss"] < best_test_metrics["log_loss"]:
            best_test_metrics = metrics
            best_config = tag
            best_model_state = tcn_model.state_dict().copy()
            best_model_info = {
                "type": "tcn",
                "hidden_dim": tcn_cfg["hidden_dim"],
                "num_layers": tcn_cfg["num_layers"],
                "kernel_size": tcn_cfg["kernel_size"],
                "seq_len": SEQ_LEN,
            }

    # Save best sequence model
    if best_model_state is not None:
        torch.save(best_model_state, "models/lstm_best.pt")
        Path("models/lstm_best_config.json").write_text(json.dumps(best_model_info))

    print(f"\nBest seq model: {best_config} -> {best_test_metrics}")

    # ================================================================
    # 4. EVALUATION + STACKING ENSEMBLE
    # ================================================================
    print("\n" + "=" * 60)
    print("EVALUATION")
    print("=" * 60)

    # Reload logreg for test/val predictions
    lr_model = LogRegModel()
    lr_model.load("models/logreg.pkl")
    test_df = df[test_mask]
    val_df = df[val_mask]
    lr_test_probs = lr_model.predict_proba(test_df)
    lr_val_probs = lr_model.predict_proba(val_df)
    lr_labels = test_df["label"].values
    lr_val_labels = val_df["label"].values

    best_rnn = rnn_results[best_config]

    # Get XGBoost predictions if available
    xgb_test_preds = None
    xgb_val_preds = None
    if xgb_results is not None:
        xgb_model = XGBoostModel()
        xgb_model.load("models/xgboost.pkl")
        xgb_test_preds = xgb_model.predict_proba(test_df)
        xgb_val_preds = xgb_model.predict_proba(val_df)

    # Get MLP val predictions for stacking
    mlp_model.eval()
    with torch.no_grad():
        mlp_val_preds = mlp_model(mlp_val_ds.X).numpy()

    # Get best seq model val predictions
    best_seq_val_preds, _ = _get_best_seq_val_preds(
        best_model_info, seq_dim, matchup_dim, val_ds,
    )

    print("\nTest set comparison:")
    print(f"  LogReg:     acc={evaluate_predictions(lr_labels, lr_test_probs)['accuracy']:.3f}  "
          f"loss={evaluate_predictions(lr_labels, lr_test_probs)['log_loss']:.4f}")
    if xgb_results is not None:
        print(f"  XGBoost:    acc={evaluate_predictions(lr_labels, xgb_test_preds)['accuracy']:.3f}  "
              f"loss={evaluate_predictions(lr_labels, xgb_test_preds)['log_loss']:.4f}")
    print(f"  MLP:        acc={mlp_test_metrics['accuracy']:.3f}  "
          f"loss={mlp_test_metrics['log_loss']:.4f}")
    print(f"  MLP+R2V:    acc={mlp_r2v_metrics['accuracy']:.3f}  "
          f"loss={mlp_r2v_metrics['log_loss']:.4f}")
    print(f"  Best Seq:   acc={best_rnn['metrics']['accuracy']:.3f}  "
          f"loss={best_rnn['metrics']['log_loss']:.4f}  ({best_config})")

    # Per-rank breakdown
    print("\nPer-rank accuracy (LogReg on test):")
    from src.features.schema import remap_rank_value
    if builder is None and BUILDER_STATE_PATH.exists():
        builder = _load_builder_state()
    if builder is not None:
        east_ranks = np.array([
            remap_rank_value(builder.banzuke.get(str(row["bashoId"]), {}).get(int(row["eastId"]), {}).get("rankValue", 510))
            for _, row in test_df.iterrows()
        ])
        rank_breakdown = evaluate_by_rank(lr_labels, lr_test_probs, east_ranks)
        for tier, metrics in rank_breakdown.items():
            print(f"  {tier:>30s}: acc={metrics['accuracy']:.1%}  loss={metrics['log_loss']:.3f}  n={metrics['count']}")
    else:
        print("  (skipped — no builder state available)")

    # ================================================================
    # 4b. STACKING ENSEMBLE
    # ================================================================
    print("\n" + "=" * 60)
    print("STACKING ENSEMBLE")
    print("=" * 60)
    from src.models.stacking import train_stacking_ensemble

    # Build val and test prediction dicts for all base models
    val_preds_dict = {
        "logreg": lr_val_probs,
        "mlp": mlp_val_preds,
        "best_seq": best_seq_val_preds,
    }
    test_preds_dict = {
        "logreg": lr_test_probs,
        "mlp": mlp_test_preds,
        "best_seq": best_rnn["preds"],
    }
    if xgb_val_preds is not None:
        val_preds_dict["xgboost"] = xgb_val_preds
        test_preds_dict["xgboost"] = xgb_test_preds
    # Add MLP+R2V
    mlp_r2v_model.eval()
    with torch.no_grad():
        mlp_r2v_val_preds = mlp_r2v_model(mlp_r2v_val.X).numpy()
    val_preds_dict["mlp_r2v"] = mlp_r2v_val_preds
    test_preds_dict["mlp_r2v"] = mlp_r2v_test_preds

    stacking_ens, stacking_metrics = train_stacking_ensemble(
        val_preds_dict, lr_val_labels,
        test_preds_dict, lr_labels,
    )

    # ================================================================
    # 4c. LEGACY LINEAR BLEND (for comparison)
    # ================================================================
    print("\nLegacy linear/logodds blend (LogReg + best seq):")

    def _clip(p):
        return np.clip(p, 1e-6, 1 - 1e-6)

    def _linear_blend(p1, p2, w):
        return w * p1 + (1 - w) * p2

    def _logodds_blend(p1, p2, w):
        lo1 = np.log(_clip(p1) / (1 - _clip(p1)))
        lo2 = np.log(_clip(p2) / (1 - _clip(p2)))
        blended_lo = w * lo1 + (1 - w) * lo2
        return 1.0 / (1.0 + np.exp(-blended_lo))

    best_blend_loss = float("inf")
    best_w = 0.5
    best_blend_method = "linear"
    for method, blend_fn in [("linear", _linear_blend), ("logodds", _logodds_blend)]:
        for w_lr in np.arange(0.0, 1.01, 0.05):
            blended = blend_fn(lr_val_probs, best_seq_val_preds, w_lr)
            blend_metrics = evaluate_predictions(lr_val_labels, blended)
            if blend_metrics["log_loss"] < best_blend_loss:
                best_blend_loss = blend_metrics["log_loss"]
                best_w = w_lr
                best_blend_method = method

    w_rnn = round(1 - best_w, 2)
    w_lr_final = round(best_w, 2)
    blend_weights = {"lr": w_lr_final, "rnn": w_rnn, "method": best_blend_method}
    Path("models/blend_weights.json").write_text(json.dumps(blend_weights))
    print(f"  Best blend: lr={w_lr_final}, rnn={w_rnn}, method={best_blend_method} -> val_loss={best_blend_loss:.4f}")

    best_rnn_test = best_rnn["preds"]
    blend_fn = _logodds_blend if best_blend_method == "logodds" else _linear_blend
    blended_test = blend_fn(lr_test_probs, best_rnn_test, w_lr_final)
    blend_test_metrics = evaluate_predictions(lr_labels, blended_test)
    print(f"  Blend test: acc={blend_test_metrics['accuracy']:.3f}  loss={blend_test_metrics['log_loss']:.4f}")

    # ================================================================
    # 5. POST-HOC CALIBRATION
    # ================================================================
    print("\n" + "=" * 60)
    print("POST-HOC CALIBRATION")
    print("=" * 60)
    from src.models.evaluate import calibrate_predictions

    # Calibrate the stacking ensemble (best overall model)
    stacking_val_preds = stacking_ens.predict_proba(val_preds_dict)
    stacking_test_preds = stacking_ens.predict_proba(test_preds_dict)

    for cal_method in ("platt", "isotonic"):
        cal_stack = calibrate_predictions(
            lr_val_labels, stacking_val_preds,
            stacking_test_preds, method=cal_method,
        )
        cal_metrics = evaluate_predictions(lr_labels, cal_stack)
        print(f"  {cal_method:>8s} calibrated stacking: acc={cal_metrics['accuracy']:.3f}  "
              f"loss={cal_metrics['log_loss']:.4f}  brier={cal_metrics['brier_score']:.4f}")

    # Also calibrate legacy blend for comparison
    for cal_method in ("platt", "isotonic"):
        cal_blend = calibrate_predictions(lr_val_labels,
            blend_fn(lr_val_probs, best_seq_val_preds, w_lr_final),
            blended_test, method=cal_method)
        cal_metrics = evaluate_predictions(lr_labels, cal_blend)
        print(f"  {cal_method:>8s} calibrated blend:    acc={cal_metrics['accuracy']:.3f}  "
              f"loss={cal_metrics['log_loss']:.4f}  brier={cal_metrics['brier_score']:.4f}")

    # ================================================================
    # 6. CALIBRATION PLOT
    # ================================================================
    print("\nGenerating calibration plot...")
    pred_dict = {
        "LogReg": (lr_labels, lr_test_probs),
        "MLP": (y_all[test_mask], mlp_test_preds),
        f"Best Seq ({best_config})": (best_rnn["labels"], best_rnn["preds"]),
        "Stacking": (lr_labels, stacking_test_preds),
        f"Blend ({w_lr_final}/{w_rnn})": (lr_labels, blended_test),
    }
    if xgb_results is not None:
        pred_dict["XGBoost"] = (lr_labels, xgb_test_preds)
    plot_calibration(pred_dict, save_path="calibration.png")

    print("\nDone!")


def _train_seq_model(
    model,
    train_dataset,
    val_dataset,
    epochs=30,
    batch_size=128,
    lr=1e-3,
    weight_decay=1e-4,
    use_focal_loss=False,
    label_smoothing=0.0,
):
    """Generic training loop for any siamese sequence model (RNN, TCN, etc.)."""
    import torch.nn as nn
    from src.models.evaluate import evaluate_predictions

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, verbose=False,
    )

    if use_focal_loss:
        from src.models.focal_loss import FocalLoss
        criterion = FocalLoss(alpha=0.25, gamma=2.0, label_smoothing=label_smoothing)
    else:
        criterion = nn.BCELoss()

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None

    param_count = sum(p.numel() for p in model.parameters())
    print(f"  params={param_count:,}")

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for seq_a, seq_b, matchup, labels in train_loader:
            optimizer.zero_grad()
            preds = model(seq_a, seq_b, matchup)
            loss = criterion(preds, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        current_lr = optimizer.param_groups[0]["lr"]
        msg = f"Epoch {epoch+1:2d}/{epochs} - train_loss: {avg_loss:.4f} - lr: {current_lr:.1e}"

        if val_dataset is not None:
            model.eval()
            with torch.no_grad():
                val_loader = DataLoader(val_dataset, batch_size=batch_size)
                all_preds, all_labels = [], []
                for seq_a, seq_b, matchup, labels in val_loader:
                    preds = model(seq_a, seq_b, matchup)
                    all_preds.append(preds.numpy())
                    all_labels.append(labels.numpy())
                all_preds_arr = np.concatenate(all_preds)
                all_labels_arr = np.concatenate(all_labels)
                metrics = evaluate_predictions(all_labels_arr, all_preds_arr)
                val_loss = metrics["log_loss"]
                msg += f" - val_loss: {val_loss:.4f} - val_acc: {metrics['accuracy']:.4f}"

                scheduler.step(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                    msg += " *"
                else:
                    patience_counter += 1

        print(msg)

        if patience_counter >= 8:
            print(f"Early stopping at epoch {epoch+1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model


def _get_best_seq_val_preds(best_model_info, seq_dim, matchup_dim, val_ds):
    """Load the best sequence model and get val predictions."""
    from src.models.lstm import SumoLSTM, SumoGRUAttention, SumoTransformer
    from src.models.tcn import SumoTCN

    model_type = best_model_info.get("type", "rnn")
    if model_type == "tcn":
        model = SumoTCN(
            input_dim=seq_dim,
            hidden_dim=best_model_info["hidden_dim"],
            matchup_dim=matchup_dim,
            num_layers=best_model_info["num_layers"],
            kernel_size=best_model_info["kernel_size"],
            dropout=0.0,
        )
    elif best_model_info.get("use_transformer"):
        model = SumoTransformer(
            input_dim=seq_dim,
            hidden_dim=best_model_info["hidden_dim"],
            matchup_dim=matchup_dim,
            dropout=0.0,
        )
    elif best_model_info.get("use_attention"):
        model = SumoGRUAttention(
            input_dim=seq_dim,
            hidden_dim=best_model_info["hidden_dim"],
            matchup_dim=matchup_dim,
            dropout=0.0,
        )
    else:
        model = SumoLSTM(
            input_dim=seq_dim,
            hidden_dim=best_model_info["hidden_dim"],
            matchup_dim=matchup_dim,
            rnn_type=best_model_info.get("rnn_type", "gru"),
            dropout=0.0,
        )

    model.load_state_dict(torch.load("models/lstm_best.pt", weights_only=True))
    model.eval()

    preds, labels = _predict_seq_model(model, val_ds)
    return preds, labels


if __name__ == "__main__":
    main()  # use --rebuild to force fresh feature building
