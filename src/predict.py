"""CLI entry point for sumo match predictions.

Usage:
    python -m src.predict h2h "Onosato" "Kotozakura"
    python -m src.predict day 202501 8
    python -m src.predict basho 202501
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

from src.data.api_client import SumoAPIClient
from src.features.builder import FeatureBuilder, _parse_basho_date
from src.features.schema import (
    BOUT_FEATURE_NAMES, KIMARITE_TO_CATEGORY, MATCHUP_FEATURES,
    RIKISHI_FEATURES, SEQ_STEP_DIM,
)
from src.models.lstm import SumoLSTM, SumoGRUAttention, SumoTransformer


# --- Blend config ---
BLEND_WEIGHTS_FILE = Path("models/blend_weights.json")
DEFAULT_LR_WEIGHT = 0.55
DEFAULT_RNN_WEIGHT = 0.45


def _load_blend_weights() -> tuple[float, float, str]:
    if BLEND_WEIGHTS_FILE.exists():
        data = json.loads(BLEND_WEIGHTS_FILE.read_text())
        return data.get("lr", DEFAULT_LR_WEIGHT), data.get("rnn", DEFAULT_RNN_WEIGHT), data.get("method", "linear")
    return DEFAULT_LR_WEIGHT, DEFAULT_RNN_WEIGHT, "linear"


def _load_logreg(path: str = "models/logreg.pkl"):
    from src.models.logreg import LogRegModel
    model = LogRegModel()
    model.load(path)
    return model


def _load_xgboost(path: str = "models/xgboost.pkl"):
    """Load XGBoost model if available."""
    try:
        from src.models.xgboost_model import XGBoostModel
        p = Path(path)
        if p.exists():
            model = XGBoostModel()
            model.load(p)
            return model
    except ImportError:
        pass
    return None


def _load_stacking(path: str = "models/stacking_ensemble.pkl"):
    """Load stacking ensemble if available."""
    try:
        from src.models.stacking import StackingEnsemble
        p = Path(path)
        if p.exists():
            ens = StackingEnsemble()
            ens.load(p)
            return ens
    except Exception:
        pass
    return None


RNN_SEQ_LEN = 30  # default, overridden by config

def _load_rnn(path: str = "models/lstm_best.pt"):
    """Load the best sequence model (RNN or TCN) using saved config."""
    global RNN_SEQ_LEN
    config_path = Path("models/lstm_best_config.json")
    use_attention = False
    use_transformer = False
    rnn_type = "gru"
    hidden_dim = 64

    if config_path.exists():
        cfg = json.loads(config_path.read_text())
        model_type = cfg.get("type", "rnn")
        rnn_type = cfg.get("rnn_type", "gru")
        hidden_dim = cfg.get("hidden_dim", 64)
        use_attention = cfg.get("use_attention", False)
        use_transformer = cfg.get("use_transformer", False)
        RNN_SEQ_LEN = cfg.get("seq_len", 30)

        if model_type == "tcn":
            from src.models.tcn import SumoTCN
            model = SumoTCN(
                input_dim=SEQ_STEP_DIM,
                hidden_dim=hidden_dim,
                matchup_dim=len(MATCHUP_FEATURES),
                num_layers=cfg.get("num_layers", 3),
                kernel_size=cfg.get("kernel_size", 3),
                dropout=0.0,
            )
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            model.eval()
            return model

    if use_transformer:
        model = SumoTransformer(
            input_dim=SEQ_STEP_DIM,
            hidden_dim=hidden_dim,
            matchup_dim=len(MATCHUP_FEATURES),
            dropout=0.0,
        )
    elif use_attention:
        model = SumoGRUAttention(
            input_dim=SEQ_STEP_DIM,
            hidden_dim=hidden_dim,
            matchup_dim=len(MATCHUP_FEATURES),
            dropout=0.0,
        )
    else:
        model = SumoLSTM(
            input_dim=SEQ_STEP_DIM,
            hidden_dim=hidden_dim,
            matchup_dim=len(MATCHUP_FEATURES),
            rnn_type=rnn_type,
            dropout=0.0,
        )
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    model.eval()
    return model


def _try_load_feature_store():
    """Try to load the precomputed feature store for fast inference."""
    try:
        from src.features.store import STORE_PATH, load_feature_store
        if STORE_PATH.exists():
            builder, basho_ids = load_feature_store()
            print(f"  Loaded feature store ({len(builder.matches)} matches, {len(builder.profiles)} profiles)")
            return builder, basho_ids
    except Exception as e:
        print(f"  Feature store unavailable: {e}")
    return None, None


def _resolve_rikishi(client: SumoAPIClient, name: str) -> dict:
    results = client.search_rikishi(name)
    if not results:
        print(f"Rikishi '{name}' not found.")
        sys.exit(1)
    return results[0]


def _build_context(client: SumoAPIClient, rikishi_ids: list[int]) -> FeatureBuilder:
    """Build a FeatureBuilder with profiles and recent matches for given rikishi."""
    builder = FeatureBuilder()
    profiles = {}
    all_matches = []

    for rid in rikishi_ids:
        prof = client.get_rikishi(rid)
        profiles[rid] = prof
        data = client.get_rikishi_matches(rid, limit=1000)
        matches = data.get("records", []) if isinstance(data, dict) else data
        all_matches.extend(matches)

    seen = set()
    unique = []
    for m in all_matches:
        key = (m.get("bashoId"), m.get("day"), m.get("eastId"), m.get("westId"))
        if key not in seen:
            seen.add(key)
            unique.append(m)

    unique.sort(key=lambda m: (m.get("bashoId", ""), m.get("day", 0)))
    builder.load_rikishi_profiles(profiles)
    builder.load_matches(unique)

    basho_ids = sorted(set(m.get("bashoId", "") for m in unique))
    banzuke: dict[str, dict[int, dict]] = {}
    for bid in basho_ids:
        try:
            bdata = client.get_basho_banzuke(bid, "Makuuchi")
            entries = {}
            if isinstance(bdata, dict):
                for side in ("east", "west"):
                    for e in bdata.get(side, []):
                        rid = e.get("rikishiID") or e.get("rikishi_id")
                        if rid:
                            entries[int(rid)] = e
            banzuke[bid] = entries
        except Exception:
            banzuke[bid] = {}
    builder.load_banzuke(banzuke)
    return builder


def _build_rich_sequence_single(
    builder: FeatureBuilder,
    rikishi_id: int,
    match_date: datetime,
    basho_id: str,
    prior_matches: list[dict],
    seq_len: int = 15,
) -> np.ndarray:
    """Build a rich sequence for one rikishi at inference time.

    Mirrors the per-step features from build_rich_sequences but works
    from raw match history (no pre-built accumulators needed).
    """
    style_cats = ["push", "throw", "belt", "leg", "other"]
    own_matches = [
        m for m in prior_matches
        if m.get("eastId") == rikishi_id or m.get("westId") == rikishi_id
    ]
    recent = own_matches[-seq_len:]

    seq = np.zeros((seq_len, SEQ_STEP_DIM), dtype=np.float32)
    offset = seq_len - len(recent)

    # Track running stats for career_wr and basho_wr
    career_wins = 0
    career_total = 0
    basho_wins: dict[str, int] = {}
    basho_total: dict[str, int] = {}

    # Process ALL prior matches for this rikishi to get accurate career stats
    # up to the start of the recent window
    for m in own_matches[:-len(recent)] if recent else own_matches:
        won = m.get("winnerId") == rikishi_id
        career_total += 1
        if won:
            career_wins += 1
        bid = m.get("bashoId", "")
        basho_wins[bid] = basho_wins.get(bid, 0) + (1 if won else 0)
        basho_total[bid] = basho_total.get(bid, 0) + 1

    prev_date = None
    for j, m in enumerate(recent):
        bid = m.get("bashoId", "")
        day = m.get("day", 1)
        won = m.get("winnerId") == rikishi_id
        kimarite = m.get("kimarite", "")
        kim_cat = KIMARITE_TO_CATEGORY.get(kimarite, "other")

        is_east = m.get("eastId") == rikishi_id
        opp_id = m.get("westId") if is_east else m.get("eastId")

        own_rank = builder._get_rank_value(rikishi_id, bid)
        opp_rank = builder._get_rank_value(opp_id, bid)

        prof_own = builder.profiles.get(rikishi_id, {})
        prof_opp = builder.profiles.get(opp_id, {})
        weight_diff = float(prof_own.get("weight", 140)) - float(prof_opp.get("weight", 140))
        height_diff = float(prof_own.get("height", 180)) - float(prof_opp.get("height", 180))

        m_date = _parse_basho_date(bid) + timedelta(days=day - 1)
        age_own = builder._get_age(rikishi_id, m_date)
        age_opp = builder._get_age(opp_id, m_date)

        career_wr = career_wins / career_total if career_total else 0.5
        b_wr = basho_wins.get(bid, 0) / basho_total.get(bid, 1) if basho_total.get(bid, 0) > 0 else 0.5

        step = np.zeros(SEQ_STEP_DIM, dtype=np.float32)
        step[0] = 1.0 if won else 0.0
        step[1] = own_rank / 50.0
        step[2] = opp_rank / 50.0
        step[3] = (own_rank - opp_rank) / 50.0
        step[4] = weight_diff / 50.0
        step[5] = height_diff / 20.0
        step[6] = (age_own - age_opp) / 10.0
        step[7] = day / 15.0
        if prev_date is not None:
            step[8] = min((m_date - prev_date).days, 180) / 180.0
        else:
            step[8] = 1.0
        step[9] = b_wr
        step[10] = career_wr
        for k, cat in enumerate(style_cats):
            if kim_cat == cat:
                step[11 + k] = 1.0
        seq[offset + j, :] = step
        prev_date = m_date

        # Update running stats
        career_total += 1
        if won:
            career_wins += 1
        basho_wins[bid] = basho_wins.get(bid, 0) + (1 if won else 0)
        basho_total[bid] = basho_total.get(bid, 0) + 1

    return seq


def _predict_bout(
    builder: FeatureBuilder,
    east_id: int, west_id: int,
    match_date: datetime, basho_id: str, day: int,
    prior_matches: list[dict], basho_ids: list[str],
    lr_model=None, rnn_model=None,
    xgb_model=None, stacking_model=None,
) -> dict:
    """Predict a single bout. Returns dict with individual and ensemble probabilities."""
    import pandas as pd

    feats_a = builder.build_rikishi_features(east_id, match_date, basho_id, day, prior_matches, basho_ids)
    feats_b = builder.build_rikishi_features(west_id, match_date, basho_id, day, prior_matches, basho_ids)
    diff = feats_a - feats_b
    matchup = builder.build_matchup_features(east_id, west_id, feats_a, feats_b, prior_matches)
    bout_vec = np.concatenate([diff, matchup])

    result = {"feats_a": feats_a, "feats_b": feats_b, "matchup": matchup, "bout_vec": bout_vec}

    w_lr, w_rnn, blend_method = _load_blend_weights()
    base_preds = {}  # for stacking

    if lr_model is not None:
        prob_lr = lr_model.predict_proba_single(bout_vec)
        result["prob_lr"] = prob_lr
        base_preds["logreg"] = prob_lr

    if xgb_model is not None:
        bout_df = pd.DataFrame([bout_vec], columns=BOUT_FEATURE_NAMES)
        bout_df["label"] = 0.0  # dummy
        prob_xgb = xgb_model.predict_proba(bout_df)[0]
        result["prob_xgb"] = prob_xgb
        base_preds["xgboost"] = prob_xgb

    if rnn_model is not None:
        seq_a = _build_rich_sequence_single(builder, east_id, match_date, basho_id, prior_matches, seq_len=RNN_SEQ_LEN)
        seq_b = _build_rich_sequence_single(builder, west_id, match_date, basho_id, prior_matches, seq_len=RNN_SEQ_LEN)
        sa_t = torch.tensor(seq_a).unsqueeze(0)
        sb_t = torch.tensor(seq_b).unsqueeze(0)
        mu_t = torch.tensor(matchup).unsqueeze(0)
        with torch.no_grad():
            prob_rnn = rnn_model(sa_t, sb_t, mu_t).item()
        result["prob_rnn"] = prob_rnn
        base_preds["best_seq"] = prob_rnn

        # MC Dropout confidence interval
        mc_samples = 30
        def _enable_dropout(m):
            for mod in m.modules():
                if isinstance(mod, torch.nn.Dropout):
                    mod.train()
        _enable_dropout(rnn_model)
        mc_preds = []
        with torch.no_grad():
            for _ in range(mc_samples):
                mc_preds.append(rnn_model(sa_t, sb_t, mu_t).item())
        rnn_model.eval()
        mc_arr = np.array(mc_preds)
        result["ci_low"] = float(np.percentile(mc_arr, 5))
        result["ci_high"] = float(np.percentile(mc_arr, 95))
        result["ci_std"] = float(mc_arr.std())

    # Use stacking ensemble if available and has required models
    if stacking_model is not None and len(base_preds) >= 2:
        stacking_input = {k: np.array([v]) for k, v in base_preds.items()}
        # Add dummy entries for any models stacking expects but we don't have
        for name in stacking_model.model_names:
            if name not in stacking_input:
                # Use mean of available predictions as fallback
                fallback = np.mean([v for v in base_preds.values()])
                stacking_input[name] = np.array([fallback])
        prob_stack = stacking_model.predict_proba(stacking_input)[0]
        result["prob_stacking"] = prob_stack
        result["prob_blend"] = prob_stack
    elif base_preds:
        # Fallback to legacy 2-model blend
        probs = []
        if "logreg" in base_preds:
            probs.append((w_lr, base_preds["logreg"]))
        if "best_seq" in base_preds:
            probs.append((w_rnn, base_preds["best_seq"]))
        elif "xgboost" in base_preds:
            probs.append((w_rnn, base_preds["xgboost"]))

        if probs:
            total_w = sum(w for w, _ in probs)
            if blend_method == "logodds" and len(probs) == 2:
                p1, p2 = probs[0][1], probs[1][1]
                w1 = probs[0][0] / total_w
                p1c, p2c = np.clip(p1, 1e-6, 1-1e-6), np.clip(p2, 1e-6, 1-1e-6)
                lo = w1 * np.log(p1c/(1-p1c)) + (1-w1) * np.log(p2c/(1-p2c))
                result["prob_blend"] = float(1.0 / (1.0 + np.exp(-lo)))
            else:
                result["prob_blend"] = sum(w * p for w, p in probs) / total_w
        else:
            result["prob_blend"] = list(base_preds.values())[0]
    else:
        rank_diff = feats_a[3] - feats_b[3]
        result["prob_blend"] = float(1 / (1 + np.exp(rank_diff * 0.05)))

    return result


def _print_inference_stats(
    name_a: str, name_b: str,
    feats_a: np.ndarray, feats_b: np.ndarray,
    matchup: np.ndarray, bout_vec: np.ndarray,
    builder: FeatureBuilder, id_a: int, id_b: int,
    lr_model=None,
):
    """Print detailed inference statistics."""
    from src.features.schema import RIKISHI_FEATURES as RF, MATCHUP_FEATURES as MF

    print(f"\n{'─'*60}")
    print("RIKISHI PROFILES")
    print(f"{'─'*60}")
    print(f"  {'':>20s}  {'':>2s} {name_a:>14s}  {name_b:>14s}")
    print(f"  {'Height (cm)':>20s}  {'':>2s} {feats_a[0]:>14.0f}  {feats_b[0]:>14.0f}")
    print(f"  {'Weight (kg)':>20s}  {'':>2s} {feats_a[1]:>14.0f}  {feats_b[1]:>14.0f}")
    print(f"  {'Age':>20s}  {'':>2s} {feats_a[2]:>14.1f}  {feats_b[2]:>14.1f}")
    print(f"  {'Rank value':>20s}  {'':>2s} {feats_a[3]:>14.0f}  {feats_b[3]:>14.0f}")
    print(f"  {'Rank change':>20s}  {'':>2s} {feats_a[4]:>14.1f}  {feats_b[4]:>14.1f}")
    print(f"  {'Career win rate':>20s}  {'':>2s} {feats_a[5]:>14.1%}  {feats_b[5]:>14.1%}")
    print(f"  {'Division win rate':>20s}  {'':>2s} {feats_a[6]:>14.1%}  {feats_b[6]:>14.1%}")

    print(f"\n{'─'*60}")
    print("FORM & MOMENTUM")
    print(f"{'─'*60}")
    print(f"  {'':>20s}  {'':>2s} {name_a:>14s}  {name_b:>14s}")
    print(f"  {'Last 1 basho WR':>20s}  {'':>2s} {feats_a[7]:>14.1%}  {feats_b[7]:>14.1%}")
    print(f"  {'Last 3 basho WR':>20s}  {'':>2s} {feats_a[8]:>14.1%}  {feats_b[8]:>14.1%}")
    print(f"  {'Last 6 basho WR':>20s}  {'':>2s} {feats_a[9]:>14.1%}  {feats_b[9]:>14.1%}")
    print(f"  {'Current basho WR':>20s}  {'':>2s} {feats_a[10]:>14.1%}  {feats_b[10]:>14.1%}")
    print(f"  {'Win streak':>20s}  {'':>2s} {feats_a[11]:>14.0f}  {feats_b[11]:>14.0f}")
    print(f"  {'Loss streak':>20s}  {'':>2s} {feats_a[12]:>14.0f}  {feats_b[12]:>14.0f}")
    print(f"  {'Days since match':>20s}  {'':>2s} {feats_a[13]:>14.0f}  {feats_b[13]:>14.0f}")

    print(f"\n{'─'*60}")
    print("MATCHUP")
    print(f"{'─'*60}")
    print(f"  {'H2H win rate (' + name_a + ')':>30s}:  {matchup[0]:.1%}")
    print(f"  {'H2H total bouts':>30s}:  {matchup[1]:.0f}")
    print(f"  {'Rank diff (A-B)':>30s}:  {matchup[2]:+.0f}")
    print(f"  {'Weight diff (kg)':>30s}:  {matchup[3]:+.0f}")
    print(f"  {'Height diff (cm)':>30s}:  {matchup[4]:+.0f}")
    print(f"  {'Age diff (yrs)':>30s}:  {matchup[5]:+.1f}")

    if lr_model is not None:
        print(f"\n{'─'*60}")
        print("TOP FEATURE CONTRIBUTIONS (LogReg)")
        print(f"{'─'*60}")
        coefs = lr_model.model.coef_[0]
        scaled = lr_model.scaler.transform(bout_vec.reshape(1, -1))[0]
        contributions = coefs * scaled
        feat_names = [f"diff_{f}" for f in RF] + list(MF)
        pairs = sorted(zip(feat_names, contributions), key=lambda x: abs(x[1]), reverse=True)
        for fname, contrib in pairs[:10]:
            direction = f"favors {name_a}" if contrib > 0 else f"favors {name_b}"
            print(f"  {fname:>30s}: {contrib:+.4f}  ({direction})")


def predict_h2h(name_a: str, name_b: str):
    """Predict head-to-head win probability."""
    import time as _time

    client = SumoAPIClient()

    t0 = _time.perf_counter()
    r_a = _resolve_rikishi(client, name_a)
    r_b = _resolve_rikishi(client, name_b)
    id_a = r_a.get("id") or r_a.get("rikishiID")
    id_b = r_b.get("id") or r_b.get("rikishiID")
    t_resolve = _time.perf_counter() - t0

    sn_a = r_a.get("shikonaEn", name_a)
    sn_b = r_b.get("shikonaEn", name_b)

    print(f"\n{'='*60}")
    print(f"  {sn_a} (id={id_a})  vs  {sn_b} (id={id_b})")
    print(f"{'='*60}")

    t1 = _time.perf_counter()
    # Try precomputed feature store first
    builder, _ = _try_load_feature_store()
    if builder is None:
        builder = _build_context(client, [id_a, id_b])
    t_context = _time.perf_counter() - t1

    now = datetime.now()
    basho_ids = sorted(set(m.get("bashoId", "") for m in builder.matches))
    latest_basho = basho_ids[-1] if basho_ids else now.strftime("%Y%m")

    # Load models
    lr_model = None
    rnn_model = None
    xgb_model = None
    stacking_model = None
    logreg_path = Path("models/logreg.pkl")
    rnn_path = Path("models/lstm_best.pt")
    if logreg_path.exists():
        lr_model = _load_logreg()
    if rnn_path.exists():
        rnn_model = _load_rnn()
    xgb_model = _load_xgboost()
    stacking_model = _load_stacking()

    if lr_model is None and rnn_model is None and xgb_model is None:
        print("No trained models found. Train a model first.")
        client.close()
        return

    t2 = _time.perf_counter()
    result = _predict_bout(
        builder, id_a, id_b, now, latest_basho, 16,
        builder.matches, basho_ids, lr_model, rnn_model,
        xgb_model, stacking_model,
    )
    t_predict = _time.perf_counter() - t2

    _print_inference_stats(
        sn_a, sn_b, result["feats_a"], result["feats_b"],
        result["matchup"], result["bout_vec"],
        builder, id_a, id_b, lr_model,
    )

    w_lr, w_rnn, _ = _load_blend_weights()

    print(f"\n{'─'*60}")
    print("PREDICTIONS")
    print(f"{'─'*60}")
    if "prob_lr" in result:
        print(f"  Logistic Regression:  P({sn_a} wins) = {result['prob_lr']:.1%}")
    if "prob_xgb" in result:
        print(f"  XGBoost:              P({sn_a} wins) = {result['prob_xgb']:.1%}")
    if "prob_rnn" in result:
        ci_str = ""
        if "ci_low" in result:
            ci_str = f"  (90% CI: {result['ci_low']:.1%}–{result['ci_high']:.1%})"
        print(f"  Seq Model:            P({sn_a} wins) = {result['prob_rnn']:.1%}{ci_str}")
    if "prob_stacking" in result:
        print(f"  Stacking Ensemble:    P({sn_a} wins) = {result['prob_stacking']:.1%}")
    elif "prob_blend" in result:
        print(f"  Ensemble ({w_lr:.0%}/{w_rnn:.0%}):    P({sn_a} wins) = {result['prob_blend']:.1%}")

    print(f"\n{'─'*60}")
    print("INFERENCE TIMING")
    print(f"{'─'*60}")
    print(f"  {'Rikishi lookup':>25s}:  {t_resolve*1000:>8.1f} ms")
    print(f"  {'Context build (API/cache)':>25s}:  {t_context*1000:>8.1f} ms")
    print(f"  {'Prediction (feat+model)':>25s}:  {t_predict*1000:>8.1f} ms")
    t_total = _time.perf_counter() - t0
    print(f"  {'Total':>25s}:  {t_total*1000:>8.1f} ms")

    client.close()


def predict_day(basho_id: str, day: int):
    """Predict all bouts for a given day of a basho."""
    client = SumoAPIClient()
    banzuke = client.get_basho_banzuke(basho_id, "Makuuchi")

    if not isinstance(banzuke, dict):
        print(f"Could not fetch banzuke for {basho_id}")
        return

    rikishi_ids = set()
    for side in ("east", "west"):
        for entry in banzuke.get(side, []):
            rid = entry.get("rikishiID") or entry.get("rikishi_id")
            if rid:
                rikishi_ids.add(int(rid))

    builder = _build_context(client, list(rikishi_ids))
    basho_ids = sorted(set(m.get("bashoId", "") for m in builder.matches))
    match_date = _parse_basho_date(basho_id) + timedelta(days=day - 1)

    day_matches = [
        m for m in builder.matches
        if m.get("bashoId") == basho_id and m.get("day") == day
    ]

    if not day_matches:
        print(f"No bouts found for {basho_id} Day {day}.")
        print("Schedule data not available via API. Try with a past basho that has match data.")
        client.close()
        return

    prior = [m for m in builder.matches if (m.get("bashoId", ""), m.get("day", 0)) < (basho_id, day)]

    lr_model = None
    rnn_model = None
    xgb_model = None
    stacking_model = None
    if Path("models/logreg.pkl").exists():
        lr_model = _load_logreg()
    if Path("models/lstm_best.pt").exists():
        rnn_model = _load_rnn()
    xgb_model = _load_xgboost()
    stacking_model = _load_stacking()

    print(f"\n{'='*60}")
    print(f"Predictions for {basho_id} Day {day}")
    print(f"{'='*60}")

    correct = 0
    total = 0
    for m in day_matches:
        east_id = m.get("eastId")
        west_id = m.get("westId")
        east_name = m.get("eastShikona", str(east_id))
        west_name = m.get("westShikona", str(west_id))

        result = _predict_bout(
            builder, east_id, west_id, match_date, basho_id, day,
            prior, basho_ids, lr_model, rnn_model, xgb_model, stacking_model,
        )
        prob = result["prob_blend"]

        winner = m.get("winnerId")
        actual = "E" if winner == east_id else "W" if winner == west_id else "?"
        predicted = "E" if prob > 0.5 else "W"
        mark = "+" if predicted == actual else "-" if actual != "?" else " "
        if actual != "?":
            total += 1
            if predicted == actual:
                correct += 1

        print(f"  {east_name:>15s} vs {west_name:<15s}  P(E)={prob:.1%}  pred={predicted}  actual={actual}  {mark}")

    if total > 0:
        print(f"\n  Accuracy: {correct}/{total} = {correct/total:.1%}")

    client.close()


def predict_basho(basho_id: str, n_simulations: int = 1000):
    """Monte Carlo simulation of a full tournament."""
    client = SumoAPIClient()
    banzuke = client.get_basho_banzuke(basho_id, "Makuuchi")

    if not isinstance(banzuke, dict):
        print(f"Could not fetch banzuke for {basho_id}")
        return

    rikishi_ids = set()
    rikishi_names: dict[int, str] = {}
    for side in ("east", "west"):
        for entry in banzuke.get(side, []):
            rid = entry.get("rikishiID") or entry.get("rikishi_id")
            name = entry.get("shikonaEn", str(rid))
            if rid:
                rikishi_ids.add(int(rid))
                rikishi_names[int(rid)] = name

    builder = _build_context(client, list(rikishi_ids))
    basho_ids = sorted(set(m.get("bashoId", "") for m in builder.matches))

    basho_matches = [m for m in builder.matches if m.get("bashoId") == basho_id]
    if not basho_matches:
        print(f"No match data for {basho_id}.")
        client.close()
        return

    lr_model = None
    rnn_model = None
    xgb_model = None
    stacking_model = None
    if Path("models/logreg.pkl").exists():
        lr_model = _load_logreg()
    if Path("models/lstm_best.pt").exists():
        rnn_model = _load_rnn()
    xgb_model = _load_xgboost()
    stacking_model = _load_stacking()

    # Pre-compute probabilities for each bout
    days: dict[int, list[dict]] = {}
    for m in basho_matches:
        d = m.get("day", 1)
        days.setdefault(d, []).append(m)

    print(f"Pre-computing bout probabilities...")
    bout_probs: dict[tuple, float] = {}
    for d in sorted(days.keys()):
        prior = [m for m in builder.matches if (m.get("bashoId", ""), m.get("day", 0)) < (basho_id, d)]
        match_date = _parse_basho_date(basho_id) + timedelta(days=d - 1)
        for m in days[d]:
            eid = m.get("eastId")
            wid = m.get("westId")
            if not eid or not wid:
                continue
            result = _predict_bout(
                builder, eid, wid, match_date, basho_id, d,
                prior, basho_ids, lr_model, rnn_model,
                xgb_model, stacking_model,
            )
            bout_probs[(d, eid, wid)] = result["prob_blend"]

    # Monte Carlo
    win_totals: dict[int, list[int]] = {rid: [] for rid in rikishi_ids}

    for sim in range(n_simulations):
        wins: dict[int, int] = {rid: 0 for rid in rikishi_ids}
        for d in sorted(days.keys()):
            for m in days[d]:
                eid = m.get("eastId")
                wid = m.get("westId")
                if not eid or not wid:
                    continue
                prob = bout_probs.get((d, eid, wid), 0.5)
                if np.random.random() < prob:
                    wins[eid] = wins.get(eid, 0) + 1
                else:
                    wins[wid] = wins.get(wid, 0) + 1

        for rid in rikishi_ids:
            win_totals[rid].append(wins.get(rid, 0))

    print(f"\n{'='*60}")
    print(f"Basho {basho_id} Simulation ({n_simulations} runs)")
    print(f"{'='*60}")

    results = []
    for rid in rikishi_ids:
        totals = win_totals[rid]
        if not totals:
            continue
        avg = np.mean(totals)
        std = np.std(totals)
        results.append((rid, rikishi_names.get(rid, str(rid)), avg, std))

    results.sort(key=lambda x: -x[2])
    for rank, (rid, name, avg, std) in enumerate(results[:20], 1):
        losses = 15 - avg
        print(f"  {rank:2d}. {name:>15s}  avg={avg:.1f}-{losses:.1f}  std={std:.1f}")

    client.close()


def main():
    parser = argparse.ArgumentParser(description="Sumo match predictor")
    sub = parser.add_subparsers(dest="command")

    h2h = sub.add_parser("h2h", help="Head-to-head prediction")
    h2h.add_argument("rikishi_a", help="Name of rikishi A")
    h2h.add_argument("rikishi_b", help="Name of rikishi B")

    day = sub.add_parser("day", help="Day prediction")
    day.add_argument("basho", help="Basho ID (e.g. 202501)")
    day.add_argument("day_num", type=int, help="Day number (1-15)")

    basho = sub.add_parser("basho", help="Basho simulation")
    basho.add_argument("basho_id", help="Basho ID (e.g. 202501)")
    basho.add_argument("--sims", type=int, default=1000, help="Number of simulations")

    args = parser.parse_args()

    if args.command == "h2h":
        predict_h2h(args.rikishi_a, args.rikishi_b)
    elif args.command == "day":
        predict_day(args.basho, args.day_num)
    elif args.command == "basho":
        predict_basho(args.basho_id, args.sims)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
