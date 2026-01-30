# Model Architecture

## Overview

Shio-ramen predicts sumo bout outcomes using multiple complementary models blended together:
1. **Logistic Regression** — flat feature baseline with L1/L2 regularization
2. **MLP** — feedforward neural network baseline
3. **GRU / GRU+Attention / Transformer** — sequence models capturing temporal dynamics
4. **Ensemble** — weighted blend with post-hoc calibration

## Data Pipeline

```
sumo-api.com → JSON cache → SQLite DB → FeatureBuilder → {flat features, sequences}
                                                              ↓            ↓
                                                         LogReg/MLP    GRU/Transformer
                                                              ↓            ↓
                                                            blend → calibrate → P(east wins)
```

### Feature Caching (`src/train.py`)

Training uses a 3-tier cache to avoid rebuilding features on every run:
1. `data_features.csv` — cached flat bout features DataFrame
2. `cache/sequences.npz` — cached sequence arrays (seqs_a, seqs_b, matchups, labels)
3. `cache/builder_state.pkl` — pickled builder accumulators for sequence building

Use `--rebuild` to force fresh feature building.

### Feature Engineering (`src/features/builder.py`)

All features are computed **as-of the day before the match** to prevent data leakage. The `FeatureBuilder` uses incremental accumulators (`_RikishiAccum`, `_H2HAccum`) for O(n) feature construction across ~169K matches.

### Rank Remapping (`src/features/schema.py`)

The API's `rankValue` has uneven spacing (Y=101, O=201, M1=501, M2=502). `remap_rank_value()` creates a linear competitive scale: Y1=1, Y2=2, O1=3, O2=4, S1=5, S2=6, K1=7, K2=8, M1=9, ..., M17=25, J1=26, J2=27, etc.

## Model 1: Logistic Regression

**File**: `src/models/logreg.py`

### Input: 53-dimensional bout feature vector

The bout vector is `[diff_features, matchup_features]`:

**Differenced features** (43 dims) — `rikishi_east - rikishi_west`:
- Static (9): height, weight, age, rank_value, rank_change, career_win_rate, division_win_rate, experience_years, elo
- Rolling (8): last_1/3/6_basho_wr, current_basho_wr, win_streak, loss_streak, days_since_match, kyujo_rate_6, day_of_basho
- Kimarite (26): win/loss distributions over top 10 techniques (20), style category proportions push/throw/belt/leg/other (5+1 implicit)

**Matchup features** (10 dims):
- h2h_win_rate, h2h_total_bouts
- rank_diff, weight_diff, height_diff, age_diff
- style_push_diff, style_belt_diff
- elo_diff, east_side

### Training
- Hyperparameter sweep: L1/L2 penalty x C values x interaction features
- Feature importance report (top 15 by |coefficient|)
- Walk-forward cross-validation (4 folds, 2021-2024)

## Model 2: MLP Baseline

**File**: `src/models/mlp.py`

Same 53-dim input as LogReg, standardized with `StandardScaler`.

```
Input(53) → FC(128) → ReLU → Dropout(0.3)
          → FC(64) → ReLU → Dropout(0.3)
          → FC(1) → Sigmoid
```

Early stopping on validation loss, ReduceLROnPlateau scheduler.

## Model 3: Siamese Sequence Models

**File**: `src/models/lstm.py`

### Input: Per-bout sequence features (16 dims per step)

For each rikishi, the last 30 bouts encoded as a sequence:

| Feature | Normalization |
|---------|---------------|
| won (binary) | 0/1 |
| own_rank_value | /50 |
| opp_rank_value | /50 |
| rank_advantage | /50 |
| weight_diff | /50 |
| height_diff | /20 |
| age_diff | /10 |
| day_in_basho | /15 |
| days_since_prev | min(days,180)/180 |
| basho_wr_so_far | raw |
| career_wr_so_far | raw |
| kim_push/throw/belt/leg/other | one-hot (5 dims) |

### Architecture Variants

**GRU** (default):
```
East history (30, 16) → GRU (shared, 2-layer) → h_east
West history (30, 16) → GRU (shared, 2-layer) → h_west
[h_east, h_west, matchup(10)] → FC → ReLU → Dropout → FC → ReLU → Dropout → FC → Sigmoid
```

**GRU + Attention** (`SumoGRUAttention`):
Same as GRU but with learned attention over all time steps instead of using final hidden state.

**Transformer** (`SumoTransformer`):
```
East history (30, 16) → Linear projection → + positional embedding → TransformerEncoder → mean pool → h_east
[h_east, h_west, matchup(10)] → FC head → Sigmoid
```
Uses learnable positional embeddings, 2-layer encoder with 4 attention heads.

### Training sweep
6 configs: {GRU, GRU+attn, Transformer} x {hidden=32, hidden=64}. Best selected by validation log-loss.

## Ensemble

Blends LogReg + best RNN with optimized weights. Tries both linear and log-odds blending:

```
Linear:   P = w_lr * P_lr + w_rnn * P_rnn
Log-odds: logit(P) = w_lr * logit(P_lr) + w_rnn * logit(P_rnn)
```

Weights and method saved to `models/blend_weights.json`.

### Post-hoc Calibration

After blending, Platt scaling (sigmoid) and isotonic regression are evaluated on the validation set using `sklearn.calibration.CalibratedClassifierCV`.

## Inference Features

- **MC Dropout**: 30 forward passes with dropout enabled for 90% confidence intervals
- **Feature Store**: Precomputed SQLite store (`models/feature_store.db`) for fast inference
- **Backtest**: Per-day, per-basho accuracy breakdown on historical data

## Data Coverage

- ~169K bouts (Makuuchi + Juryo, 2000-present)
- ~352 rikishi profiles
- ~157 basho banzuke
- Train: bouts before 2023
- Validation: 2023 bouts
- Test: 2024+ bouts
