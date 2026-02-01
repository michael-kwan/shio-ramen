"""Interactive banzuke webapp — select two rikishi, get a win probability prediction.

Usage:
    python -m src.webapp [--port 5000] [--basho 202501]
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template_string, request

from src.data.api_client import SumoAPIClient
from src.features.builder import FeatureBuilder, _parse_basho_date
from src.features.schema import MATCHUP_FEATURES, RIKISHI_FEATURES, SEQ_STEP_DIM
from src.predict import (
    _build_context,
    _build_rich_sequence_single,
    _load_blend_weights,
    _load_logreg,
    _load_rnn,
    _load_xgboost,
    _load_stacking,
    RNN_SEQ_LEN,
)

app = Flask(__name__)

# Global state loaded at startup
_state: dict = {}


def _init_state(basho_id: str | None = None):
    """Load banzuke, models, and build feature context at startup."""
    client = SumoAPIClient()

    # Determine current/latest basho
    if basho_id is None:
        now = datetime.now()
        # Basho months: 1, 3, 5, 7, 9, 11
        basho_months = [1, 3, 5, 7, 9, 11]
        month = max(m for m in basho_months if m <= now.month)
        basho_id = f"{now.year}{month:02d}"

    # Fetch banzuke
    banzuke_data = client.get_basho_banzuke(basho_id, "Makuuchi")
    if not isinstance(banzuke_data, dict) or not banzuke_data.get("east"):
        # Try previous basho
        yr, mo = int(basho_id[:4]), int(basho_id[4:])
        basho_months = [1, 3, 5, 7, 9, 11]
        idx = basho_months.index(mo) if mo in basho_months else 0
        if idx > 0:
            mo = basho_months[idx - 1]
        else:
            yr -= 1
            mo = 11
        basho_id = f"{yr}{mo:02d}"
        banzuke_data = client.get_basho_banzuke(basho_id, "Makuuchi")

    # Parse rikishi from banzuke
    rikishi_list = []
    rikishi_ids = set()
    for side in ("east", "west"):
        for entry in banzuke_data.get(side, []):
            rid = entry.get("rikishiID") or entry.get("rikishi_id")
            if rid and int(rid) not in rikishi_ids:
                rikishi_ids.add(int(rid))
                rikishi_list.append({
                    "id": int(rid),
                    "name": entry.get("shikonaEn", str(rid)),
                    "rank": entry.get("rank", ""),
                    "rankValue": entry.get("rankValue", 999),
                    "side": side.capitalize(),
                    "record": f"{entry.get('wins', '?')}-{entry.get('losses', '?')}",
                })

    rikishi_list.sort(key=lambda r: r["rankValue"])

    # Try precomputed feature store first, fall back to API
    from src.predict import _try_load_feature_store
    builder, _ = _try_load_feature_store()
    if builder is None:
        print(f"Building feature context for {len(rikishi_ids)} rikishi...")
        builder = _build_context(client, list(rikishi_ids))
    else:
        print("Using precomputed feature store")

    # Load models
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

    _state["basho_id"] = basho_id
    _state["rikishi"] = rikishi_list
    _state["builder"] = builder
    _state["lr_model"] = lr_model
    _state["rnn_model"] = rnn_model
    _state["xgb_model"] = xgb_model
    _state["stacking_model"] = stacking_model
    _state["client"] = client

    models_loaded = [name for name, m in [("LR", lr_model), ("RNN", rnn_model),
                                            ("XGB", xgb_model), ("Stack", stacking_model)] if m]
    print(f"Webapp ready: {basho_id} banzuke, {len(rikishi_list)} rikishi, "
          f"models: {', '.join(models_loaded) or 'none'}")


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Shio Ramen — Sumo Predictor</title>
<style>
  :root {
    --bg: #1a1a2e;
    --card: #16213e;
    --accent: #e94560;
    --accent2: #0f3460;
    --text: #eee;
    --muted: #888;
    --gold: #f5c518;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'Segoe UI', system-ui, sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
  }
  header {
    text-align: center;
    padding: 1.5rem 1rem 0.5rem;
  }
  header h1 { font-size: 1.8rem; }
  header h1 span { color: var(--accent); }
  header p { color: var(--muted); font-size: 0.9rem; margin-top: 0.3rem; }

  .arena {
    display: flex;
    justify-content: center;
    align-items: stretch;
    gap: 1rem;
    padding: 1rem;
    max-width: 1100px;
    margin: 0 auto;
  }
  .side {
    flex: 1;
    max-width: 320px;
  }
  .side h2 {
    text-align: center;
    padding: 0.5rem;
    font-size: 1rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 2px;
  }
  .side.east h2 { color: #e94560; }
  .side.west h2 { color: #4ea8de; }

  .rikishi-list {
    background: var(--card);
    border-radius: 8px;
    overflow-y: auto;
    max-height: 65vh;
    padding: 0.25rem;
  }
  .rikishi-btn {
    display: flex;
    align-items: center;
    width: 100%;
    padding: 0.5rem 0.75rem;
    border: 2px solid transparent;
    border-radius: 6px;
    background: transparent;
    color: var(--text);
    cursor: pointer;
    font-size: 0.9rem;
    transition: all 0.15s;
    margin-bottom: 2px;
  }
  .rikishi-btn:hover { background: rgba(255,255,255,0.05); }
  .rikishi-btn.selected-east { border-color: var(--accent); background: rgba(233,69,96,0.1); }
  .rikishi-btn.selected-west { border-color: #4ea8de; background: rgba(78,168,222,0.1); }
  .rikishi-btn .rank {
    width: 110px;
    font-size: 0.75rem;
    color: var(--muted);
    text-align: left;
  }
  .rikishi-btn .name { font-weight: 600; flex: 1; }
  .rikishi-btn .record { font-size: 0.8rem; color: var(--muted); }

  .vs-panel {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    min-width: 250px;
    padding: 1rem;
  }
  .vs-circle {
    width: 80px; height: 80px;
    border-radius: 50%;
    background: var(--card);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.5rem;
    font-weight: bold;
    color: var(--gold);
    margin-bottom: 1rem;
  }
  .vs-names {
    text-align: center;
    margin-bottom: 1rem;
  }
  .vs-names .n { font-size: 1.1rem; font-weight: 600; }
  .vs-names .n.east { color: #e94560; }
  .vs-names .n.west { color: #4ea8de; }
  .vs-names .vs-label { color: var(--muted); margin: 0.3rem 0; }

  #predict-btn {
    padding: 0.7rem 2rem;
    border: none;
    border-radius: 6px;
    background: var(--accent);
    color: white;
    font-size: 1rem;
    font-weight: 600;
    cursor: pointer;
    transition: opacity 0.2s;
  }
  #predict-btn:hover { opacity: 0.85; }
  #predict-btn:disabled { opacity: 0.4; cursor: not-allowed; }

  .result-panel {
    margin-top: 1.5rem;
    text-align: center;
    min-height: 200px;
  }
  .prob-bar-container {
    width: 100%;
    max-width: 240px;
    margin: 0.75rem auto;
  }
  .prob-bar {
    height: 28px;
    border-radius: 14px;
    overflow: hidden;
    display: flex;
    background: var(--card);
  }
  .prob-bar .east-bar {
    background: linear-gradient(90deg, #e94560, #c23152);
    transition: width 0.5s;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.75rem;
    font-weight: 700;
    min-width: 30px;
  }
  .prob-bar .west-bar {
    background: linear-gradient(90deg, #2d6a9f, #4ea8de);
    transition: width 0.5s;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.75rem;
    font-weight: 700;
    min-width: 30px;
  }
  .detail-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.5rem;
    max-width: 240px;
    margin: 0.75rem auto 0;
    text-align: left;
    font-size: 0.8rem;
  }
  .detail-grid .label { color: var(--muted); }
  .detail-grid .val { text-align: right; }
  .loading { color: var(--muted); font-style: italic; }

  .stats-row {
    display: flex;
    gap: 1rem;
    justify-content: center;
    margin-top: 0.5rem;
    font-size: 0.8rem;
  }
  .stats-row .stat { text-align: center; }
  .stats-row .stat .sv { font-size: 1.1rem; font-weight: 700; }
  .stats-row .stat .sl { color: var(--muted); font-size: 0.7rem; }
</style>
</head>
<body>
<header>
  <h1><span>shio-ramen</span> sumo predictor</h1>
  <p>{{ basho_id }} Banzuke &mdash; select two rikishi to predict</p>
</header>

<div class="arena">
  <div class="side east">
    <h2>Select East</h2>
    <div class="rikishi-list" id="east-list">
      {% for r in rikishi %}
      <button class="rikishi-btn" data-id="{{ r.id }}" data-name="{{ r.name }}" data-side="east"
              onclick="selectRikishi(this, 'east')">
        <span class="rank">{{ r.rank }}</span>
        <span class="name">{{ r.name }}</span>
        <span class="record">{{ r.record }}</span>
      </button>
      {% endfor %}
    </div>
  </div>

  <div class="vs-panel">
    <div class="vs-circle">VS</div>
    <div class="vs-names">
      <div class="n east" id="east-name">—</div>
      <div class="vs-label">vs</div>
      <div class="n west" id="west-name">—</div>
    </div>
    <button id="predict-btn" disabled onclick="predict()">Predict</button>
    <div class="result-panel" id="result-panel"></div>
  </div>

  <div class="side west">
    <h2>Select West</h2>
    <div class="rikishi-list" id="west-list">
      {% for r in rikishi %}
      <button class="rikishi-btn" data-id="{{ r.id }}" data-name="{{ r.name }}" data-side="west"
              onclick="selectRikishi(this, 'west')">
        <span class="rank">{{ r.rank }}</span>
        <span class="name">{{ r.name }}</span>
        <span class="record">{{ r.record }}</span>
      </button>
      {% endfor %}
    </div>
  </div>
</div>

<script>
let selected = {east: null, west: null};
let selectedName = {east: '', west: ''};

function selectRikishi(btn, side) {
  // Clear previous selection on this side
  document.querySelectorAll(`#${side}-list .rikishi-btn`).forEach(b => {
    b.classList.remove(`selected-${side}`);
  });
  btn.classList.add(`selected-${side}`);
  selected[side] = btn.dataset.id;
  selectedName[side] = btn.dataset.name;
  document.getElementById(`${side}-name`).textContent = btn.dataset.name;

  document.getElementById('predict-btn').disabled = !(selected.east && selected.west);
  document.getElementById('result-panel').innerHTML = '';
}

async function predict() {
  if (!selected.east || !selected.west) return;
  if (selected.east === selected.west) {
    document.getElementById('result-panel').innerHTML = '<p>Pick two different rikishi.</p>';
    return;
  }

  const btn = document.getElementById('predict-btn');
  btn.disabled = true;
  btn.textContent = 'Predicting...';
  document.getElementById('result-panel').innerHTML = '<p class="loading">Running models...</p>';

  try {
    const resp = await fetch(`/api/predict?east=${selected.east}&west=${selected.west}`);
    const data = await resp.json();

    if (data.error) {
      document.getElementById('result-panel').innerHTML = `<p>${data.error}</p>`;
      return;
    }

    const pE = (data.prob_blend * 100).toFixed(1);
    const pW = ((1 - data.prob_blend) * 100).toFixed(1);

    let html = `
      <div class="prob-bar-container">
        <div class="prob-bar">
          <div class="east-bar" style="width:${pE}%">${pE}%</div>
          <div class="west-bar" style="width:${pW}%">${pW}%</div>
        </div>
      </div>
      <div class="stats-row">`;

    if (data.prob_lr !== undefined) {
      html += `<div class="stat"><div class="sv">${(data.prob_lr*100).toFixed(1)}%</div><div class="sl">LogReg</div></div>`;
    }
    if (data.prob_xgb !== undefined) {
      html += `<div class="stat"><div class="sv">${(data.prob_xgb*100).toFixed(1)}%</div><div class="sl">XGBoost</div></div>`;
    }
    if (data.prob_rnn !== undefined) {
      html += `<div class="stat"><div class="sv">${(data.prob_rnn*100).toFixed(1)}%</div><div class="sl">SeqModel</div></div>`;
    }
    if (data.prob_stacking !== undefined) {
      html += `<div class="stat"><div class="sv">${(data.prob_stacking*100).toFixed(1)}%</div><div class="sl">Stacking</div></div>`;
    }
    html += `</div>`;

    if (data.matchup) {
      const m = data.matchup;
      html += `<div class="detail-grid">
        <span class="label">H2H record</span><span class="val">${m.h2h_wr} (${m.h2h_total} bouts)</span>
        <span class="label">Rank diff</span><span class="val">${m.rank_diff > 0 ? '+' : ''}${m.rank_diff}</span>
        <span class="label">Weight diff</span><span class="val">${m.weight_diff > 0 ? '+' : ''}${m.weight_diff} kg</span>
        <span class="label">ELO diff</span><span class="val">${m.elo_diff > 0 ? '+' : ''}${m.elo_diff}</span>
      </div>`;
    }

    document.getElementById('result-panel').innerHTML = html;
  } catch (err) {
    document.getElementById('result-panel').innerHTML = `<p>Error: ${err.message}</p>`;
  } finally {
    btn.disabled = false;
    btn.textContent = 'Predict';
  }
}
</script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(
        HTML_TEMPLATE,
        basho_id=_state.get("basho_id", ""),
        rikishi=_state.get("rikishi", []),
    )


@app.route("/api/predict")
def api_predict():
    east_id = request.args.get("east", type=int)
    west_id = request.args.get("west", type=int)
    if not east_id or not west_id:
        return jsonify({"error": "Missing east/west IDs"}), 400

    builder: FeatureBuilder = _state["builder"]
    lr_model = _state.get("lr_model")
    rnn_model = _state.get("rnn_model")
    xgb_model = _state.get("xgb_model")
    stacking_model = _state.get("stacking_model")
    basho_id = _state["basho_id"]

    now = datetime.now()
    basho_ids = sorted(set(m.get("bashoId", "") for m in builder.matches))

    from src.predict import _predict_bout
    result = _predict_bout(
        builder, east_id, west_id, now, basho_id, 16,
        builder.matches, basho_ids, lr_model, rnn_model,
        xgb_model, stacking_model,
    )

    resp = {"prob_blend": float(result["prob_blend"])}
    if "prob_lr" in result:
        resp["prob_lr"] = float(result["prob_lr"])
    if "prob_xgb" in result:
        resp["prob_xgb"] = float(result["prob_xgb"])
    if "prob_rnn" in result:
        resp["prob_rnn"] = float(result["prob_rnn"])
    if "prob_stacking" in result:
        resp["prob_stacking"] = float(result["prob_stacking"])
    if "ci_low" in result:
        resp["ci_low"] = float(result["ci_low"])
        resp["ci_high"] = float(result["ci_high"])

    matchup = result.get("matchup")
    if matchup is not None:
        resp["matchup"] = {
            "h2h_wr": f"{matchup[0]:.0%}",
            "h2h_total": int(matchup[1]),
            "rank_diff": int(matchup[2]),
            "weight_diff": int(matchup[3]),
            "elo_diff": int(matchup[8]) if len(matchup) > 8 else 0,
        }

    return jsonify(resp)


def main():
    parser = argparse.ArgumentParser(description="Sumo predictor webapp")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--basho", type=str, default=None, help="Basho ID (e.g. 202501)")
    args = parser.parse_args()

    _init_state(args.basho)
    app.run(host="0.0.0.0", port=args.port, debug=False)


if __name__ == "__main__":
    main()
