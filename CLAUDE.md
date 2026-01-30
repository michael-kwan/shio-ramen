# CLAUDE.md

## Project Overview

Sumo wrestling bout outcome prediction system. Predicts P(east rikishi wins) using an ensemble of logistic regression and sequence models (GRU/transformer), trained on ~169K historical bouts from sumo-api.com.

## Quick Commands

```bash
# Run tests
python -m pytest tests/ -v

# Train (uses cached features if available)
python -u -m src.train

# Force rebuild features from scratch
python -u -m src.train --rebuild

# Predict head-to-head
python -m src.predict h2h "Onosato" "Kotozakura"

# Backtest
python -m src.backtest --year 2024

# Launch webapp
python -m src.webapp

# Build feature store for fast inference
python -m src.features.store build

# Scrape new data
python -m src.data.scraper --start-year 2000 --end-year 2026
```

## Architecture

```
src/data/          → API client, scraper, SQLite database
src/features/      → Feature engineering (builder.py), schema (schema.py), feature store (store.py)
src/models/        → LogReg (logreg.py), GRU/Transformer (lstm.py), MLP (mlp.py), metrics (evaluate.py)
src/train.py       → Full training pipeline with feature caching
src/predict.py     → CLI predictions with MC dropout confidence intervals
src/backtest.py    → Historical backtesting
src/webapp.py      → Flask interactive banzuke picker
tests/             → Unit + integration tests (pytest)
```

## Key Design Decisions

- **No data leakage**: All features computed as-of the day before the match via incremental accumulators
- **Temporal train/val/test split**: train <2023, val 2023, test 2024+ (no random splitting)
- **Feature caching**: `data_features.csv`, `cache/sequences.npz`, `cache/builder_state.pkl` avoid rebuilding 169K bout features on every training run. Use `--rebuild` to invalidate.
- **Rank remapping**: API rankValue is non-linear (Y=101, O=201, M1=501). `remap_rank_value()` in schema.py creates a linear scale.
- **Siamese architecture**: Both rikishi sequences processed by shared-weight GRU/transformer
- **Ensemble blending**: Linear or log-odds blending of LogReg + best RNN, weights optimized on validation set

## Feature Schema

53 bout features total:
- 43 differenced rikishi features (east - west): static (9) + rolling (8) + kimarite (26)
- 10 matchup features: h2h record, rank/weight/height/age/elo diffs, style diffs, east_side
- 16-dim per-step sequence features for RNN models

See `src/features/schema.py` for the full list (`BOUT_FEATURE_NAMES`, `SEQUENCE_STEP_FEATURES`).

## Data Flow

1. **Scrape**: `src/data/scraper.py` → JSON files in `src/data/cache/`
2. **Import**: `src/data/database.py` → SQLite DB at `src/data/sumo.db`
3. **Build features**: `src/features/builder.py` → `data_features.csv` + sequence arrays
4. **Train**: `src/train.py` → models saved to `models/`
5. **Predict**: `src/predict.py` or `src/webapp.py` → load models + feature store

## Things to Know

- The `*.pt` model files and `models/` directory are gitignored. Models must be retrained locally.
- `src/data/cache/` contains ~1100 JSON files (~134MB). Also gitignored.
- The feature builder loop (`build_bout_features`) is pure Python and slow on 169K matches. That's why caching exists.
- `builder._accums` stores per-rikishi state (ELO, win rates, streaks, bout history). It's pickled to `cache/builder_state.pkl` for reuse.
- The webapp (`src/webapp.py`) uses the feature store (`models/feature_store.db`) for fast startup.
- Tests are in `tests/` — run with `pytest`. Currently 19 tests covering accumulators, feature builder, and integration.

## Remaining Work

See `TODO.md` for the full roadmap. Key remaining items:
- Cross-validation is implemented but could use more folds
- Future bout prediction (when schedule announced but not yet played)
- Day-by-day record updates during basho simulation
- Comparison against public baselines / betting odds
- Periodic retraining pipeline
