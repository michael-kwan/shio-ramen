# shio-ramen

Sumo bout outcome prediction using logistic regression, MLP, GRU, and transformer models.

## Quick Start

```bash
# Install dependencies (using uv)
uv sync

# Or with pip
pip install -e .

# Scrape data (fetches rikishi profiles, match histories, banzuke)
python -m src.data.scraper --start-year 2000 --end-year 2026

# Import scraped data into SQLite
python -c "from src.data.database import import_from_cache; import_from_cache('src/data/cache')"

# Train all models (uses cached features if available)
python -u -m src.train
# Force rebuild features from scratch:
python -u -m src.train --rebuild

# Predict head-to-head
python -m src.predict h2h "Onosato" "Kotozakura"

# Predict all bouts on a given day
python -m src.predict day 202501 8

# Monte Carlo basho simulation
python -m src.predict basho 202501 --sims 1000

# Backtest on historical data
python -m src.backtest --year 2024

# Launch interactive webapp
python -m src.webapp
```

## Project Structure

```
shio-ramen/
├── src/
│   ├── data/
│   │   ├── api_client.py       # sumo-api.com wrapper with caching + rate limiting
│   │   ├── scraper.py          # Bulk data download script
│   │   ├── database.py         # SQLite storage (import, query, upsert)
│   │   └── cache/              # Local JSON cache (gitignored)
│   ├── features/
│   │   ├── builder.py          # Feature engineering (O(n) incremental accumulators)
│   │   ├── schema.py           # Feature definitions, kimarite categories, rank remapping
│   │   └── store.py            # Precomputed feature store (SQLite) for fast inference
│   ├── models/
│   │   ├── logreg.py           # Logistic regression with L1/L2 sweep
│   │   ├── lstm.py             # Siamese GRU + attention + transformer (PyTorch)
│   │   ├── mlp.py              # Feedforward baseline
│   │   └── evaluate.py         # Metrics, calibration, walk-forward CV
│   ├── predict.py              # CLI: h2h, day, basho predictions + MC dropout CI
│   ├── train.py                # Full training pipeline with feature caching
│   ├── backtest.py             # Historical basho backtesting
│   └── webapp.py               # Flask banzuke picker webapp
├── tests/                      # Unit + integration tests
├── ARCHITECTURE.md             # Model architecture documentation
└── TODO.md                     # Improvement roadmap
```

## Models

Four models trained, best two blended for predictions:

1. **Logistic Regression** — 53-dim bout feature vector (differenced rikishi stats + matchup features). L1/L2 sweep with feature importance reporting.

2. **MLP** — Feedforward baseline on the same flat features. 128-dim hidden layers with dropout.

3. **Siamese GRU/Transformer** — Processes each rikishi's last 30 bouts as sequences of 16-dim step vectors. Variants: plain GRU, GRU+attention, transformer encoder. Shared weights (Siamese architecture).

4. **Ensemble** — Weighted blend (linear or log-odds) of LogReg + best RNN, optimized on validation log-loss. Post-hoc Platt/isotonic calibration.

See [ARCHITECTURE.md](ARCHITECTURE.md) for full details.

## Features

- **53 bout features**: 43 per-rikishi (static, rolling, kimarite) differenced + 10 matchup features
- **Rank remapping**: Linear competitive scale (Y1=1, O1=3, S1=5, K1=7, M1=9, J1=26)
- **ELO ratings**: Computed incrementally from match history
- **Kyujo tracking**: Absence rate over last 6 basho as injury proxy
- **East/west side**: Encodes positional advantage

## Prediction Modes

- **Head-to-head** (`h2h`): Win probability with MC dropout 90% confidence intervals
- **Day** (`day`): All bouts for a specific day with predicted vs actual
- **Basho** (`basho`): Monte Carlo tournament simulation
- **Webapp**: Interactive banzuke picker (Flask)

## Data

- ~169K bouts from Makuuchi + Juryo divisions (2000-present)
- ~352 rikishi profiles
- ~157 basho banzuke
- Source: [sumo-api.com](https://sumo-api.com), cached locally with rate limiting
