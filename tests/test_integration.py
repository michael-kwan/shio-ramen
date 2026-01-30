"""Integration test: build features from DB → train logreg → predict."""

from __future__ import annotations

import numpy as np
import pytest

from src.features.schema import BOUT_FEATURE_NAMES, RIKISHI_FEATURES, MATCHUP_FEATURES


def test_feature_dimensions_consistent():
    """BOUT_FEATURE_NAMES = diff_rikishi_features + matchup_features."""
    expected = len(RIKISHI_FEATURES) + len(MATCHUP_FEATURES)
    assert len(BOUT_FEATURE_NAMES) == expected


def test_feature_builder_small(tmp_path):
    """Build features from a minimal synthetic dataset."""
    from src.features.builder import FeatureBuilder

    builder = FeatureBuilder()

    # Two rikishi
    profiles = {
        1: {"id": 1, "height": 185, "weight": 150, "birthDate": "1995-01-01"},
        2: {"id": 2, "height": 180, "weight": 140, "birthDate": "1998-06-15"},
    }
    builder.load_rikishi_profiles(profiles)

    # Banzuke for one basho
    banzuke = {
        "202301": {
            1: {"rikishiID": 1, "rankValue": 501, "wins": 0, "losses": 0},
            2: {"rikishiID": 2, "rankValue": 502, "wins": 0, "losses": 0},
        }
    }
    builder.load_banzuke(banzuke)

    # A few matches
    matches = []
    for day in range(1, 4):
        matches.append({
            "bashoId": "202301",
            "day": day,
            "eastId": 1,
            "westId": 2,
            "winnerId": 1 if day % 2 == 1 else 2,
            "kimarite": "yorikiri",
        })
    builder.load_matches(matches)

    df = builder.build_bout_features()
    assert len(df) == 3
    assert set(BOUT_FEATURE_NAMES).issubset(df.columns)
    # No NaN in feature columns
    assert df[BOUT_FEATURE_NAMES].isna().sum().sum() == 0


def test_logreg_train_predict(tmp_path):
    """Train logreg on synthetic data and predict."""
    import pandas as pd
    from src.models.logreg import LogRegModel

    n = 200
    rng = np.random.RandomState(42)
    data = {name: rng.randn(n).astype(np.float32) for name in BOUT_FEATURE_NAMES}
    # Label correlated with first feature
    data["label"] = (data[BOUT_FEATURE_NAMES[0]] > 0).astype(np.float32)
    data["bashoId"] = "202301"
    df = pd.DataFrame(data)

    model = LogRegModel()
    model.train(df, use_interactions=False)

    probs = model.predict_proba(df)
    assert probs.shape == (n,)
    assert np.all((probs >= 0) & (probs <= 1))

    # Save / load round-trip
    path = tmp_path / "lr.pkl"
    model.save(path)
    model2 = LogRegModel()
    model2.load(path)
    probs2 = model2.predict_proba(df)
    np.testing.assert_allclose(probs, probs2, atol=1e-6)
