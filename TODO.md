# TODO

## Data

- [x] Scrape Juryo division data (currently Makuuchi only) — adds ~30 more rikishi per basho and captures promotion/demotion patterns - high priority - need whole banzuke coverage *(scraper updated, Juryo scrape running)*
- [ ] Fetch match data for all opponents (not just active rikishi) to improve h2h and career stats
- [ ] Add heya (stable) information as a feature — same-stable rikishi don't face each other in regulation
- [ ] Scrape historical data before 2000 for longer career histories
- [x] Cache banzuke for more divisions to track rank trajectory through lower divisions - high priority *(Juryo banzuke scrape running)*
- [x] create sqlite database that can be updated with new data to avoid excessive api calls - high priority *(src/data/database.py — import, query, incremental upsert)*

## Features

- [x] Add debut year / experience feature (years since first match) - high priority *(added experience_years to schema + builder)*
- [ ] Add tachiai (initial charge) style features if available from API
- [x] Encode day-of-basho effects (Day 1 vs Day 15 dynamics differ) *(day_of_basho added to ROLLING_FEATURES, normalized 1-15 → 0-1)*
- [ ] Add "playoff pressure" feature for late basho (win-count relative to yusho contention)
- [x] Compute ELO ratings as an alternative to rank_value - high priority *(added elo to schema + builder + matchup)*
- [x] Add home/away or east/west side advantage feature *(east_side added to MATCHUP_FEATURES in schema.py + builder.py)*
- [x] Injury proxy: track kyujo (absence) history per rikishi *(kyujo_rate_6 added — fraction of last 6 basho with absence)*
- [x] compute rank difference better - is yokozuna vs ozeki 100 difference? *(remap_rank_value in schema.py — linear competitive scale: Y=1-2, O=3-4, S=5-6, K=7-8, M=9-25, J=26+)*

## Models

- [x] Feature selection with L1 regularization to identify which features actually matter *(L1 added to sweep, feature importance report printed after training)*
- [x] Add attention mechanism to GRU — learn which past bouts are most relevant - high priority *(SumoGRUAttention added, training sweep includes it)*
- [x] Try transformer encoder instead of GRU for sequence processing - high priority *(SumoTransformer added to lstm.py, included in training sweep)*
- [x] Experiment with longer sequences (30-45 bouts) now that step features are compact - high priority *(seq_len=30 in training)*
- [x] Add a simple feedforward baseline (MLP on flat features) for comparison *(src/models/mlp.py — SumoMLP with training, integrated into train.py sweep)*
- [x] Cross-validation instead of single train/val/test split - high priority *(walk_forward_cv in evaluate.py — expanding window, 4 folds from 2021-2024, integrated into train.py)*
- [x] Calibrate model outputs with Platt scaling or isotonic regression *(calibrate_predictions in evaluate.py, integrated into train.py evaluation)*
- [x] Try log-blending (blend in log-odds space) instead of linear probability blending *(train.py tries both linear + logodds, picks best on val set; predict.py supports both)*
- [x] XGBoost gradient-boosted trees on flat features *(src/models/xgboost_model.py — hyperparameter sweep, feature importance)*
- [x] Temporal Convolutional Network (TCN) with dilated causal convolutions *(src/models/tcn.py — siamese TCN with attention pooling, 3 configs in sweep)*
- [x] Focal loss for neural models — down-weight easy bouts, focus on close matchups *(src/models/focal_loss.py — alpha=0.25, gamma=2.0, optional label smoothing)*
- [x] Rikishi2Vec embeddings — asymmetric style+matchup embeddings pretrained on bout outcomes *(src/models/rikishi2vec.py — 16-dim embeddings, MLP+R2V variant)*
- [x] Stacking ensemble meta-learner over all base model predictions *(src/models/stacking.py — logistic regression meta-learner on prob + logodds features)*

## Prediction / Inference

- [x] Precompute feature store for faster inference (avoid rebuilding from raw matches) - high priority *(src/features/store.py — SQLite store with 169K matches, auto-used by predict + webapp)*
- [ ] Support predicting future bouts (when schedule is announced but not yet played)
- [x] Add confidence intervals to predictions (bootstrap or MC dropout) - medium priority *(MC dropout in predict.py — 30 forward passes, 90% CI reported)*
- [ ] Day prediction: update running records between days (currently uses pre-basho features)
- [ ] Basho simulation: incorporate day-by-day record updates for more realistic simulation

## Evaluation

- [x] Backtest on known basho — predict each day, compare to actual results - medium priority *(src/backtest.py — per-day, per-basho, and by-day-of-basho accuracy breakdown)*
- [x] Per-rank accuracy breakdown (how well do we predict yokozuna bouts vs maegashira?) - medium priority *(evaluate_by_rank updated for remapped ranks, integrated into train.py)*
- [ ] Track prediction accuracy over time — does model degrade as new rikishi appear?
- [ ] Compare against public prediction baselines (e.g., banzuke rank heuristic, betting odds)
- [ ] Compute ROI if predictions were used for betting (Kelly criterion analysis)

## Infrastructure

- [x] Add unit tests for feature builder (verify no data leakage, correct accumulator logic) *(tests/test_builder.py — 16 tests passing)*
- [x] Add integration test: scrape → train → predict round-trip *(tests/test_integration.py — feature dims, builder small dataset, logreg train+save/load round-trip; 19 tests total passing)*
- [ ] Set up periodic retraining pipeline (monthly after each basho)
- [ ] Export predictions to a web dashboard - medium priority
- [x] Interactive Banzuke webapp - select two rikishi from banzuke, who wins? - high priority *(src/webapp.py — Flask app with visual banzuke picker)*
- [x] reproducible environments using uv instead of whatever pip we're using now *(pyproject.toml updated with hatchling, uv.lock generated, 72 packages resolved)*
