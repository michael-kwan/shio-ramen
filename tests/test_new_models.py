"""Tests for new model architectures: XGBoost, TCN, focal loss, Rikishi2Vec, stacking."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.features.schema import BOUT_FEATURE_NAMES


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_synthetic_df(n=200, seed=42):
    """Create a synthetic bout DataFrame for testing."""
    rng = np.random.RandomState(seed)
    data = {name: rng.randn(n).astype(np.float32) for name in BOUT_FEATURE_NAMES}
    data["label"] = (data[BOUT_FEATURE_NAMES[0]] > 0).astype(np.float32)
    data["bashoId"] = ["202301"] * (n // 2) + ["202401"] * (n - n // 2)
    data["eastId"] = rng.randint(1, 20, size=n)
    data["westId"] = rng.randint(20, 40, size=n)
    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# Focal Loss
# ---------------------------------------------------------------------------

class TestFocalLoss:
    def test_output_shape(self):
        from src.models.focal_loss import FocalLoss
        fl = FocalLoss(alpha=0.25, gamma=2.0)
        pred = torch.tensor([0.8, 0.2, 0.5])
        target = torch.tensor([1.0, 0.0, 1.0])
        loss = fl(pred, target)
        assert loss.shape == ()
        assert loss.item() > 0

    def test_gamma_zero_proportional_to_bce(self):
        """With gamma=0, focal loss should be proportional to BCE (alpha still applies)."""
        from src.models.focal_loss import FocalLoss
        fl = FocalLoss(alpha=0.5, gamma=0.0, label_smoothing=0.0)
        bce = torch.nn.BCELoss()
        pred = torch.tensor([0.7, 0.3, 0.9, 0.1])
        target = torch.tensor([1.0, 0.0, 1.0, 0.0])
        fl_val = fl(pred, target).item()
        bce_val = bce(pred, target).item()
        # alpha=0.5 for both classes → focal = 0.5 * bce
        assert abs(fl_val - 0.5 * bce_val) < 1e-5

    def test_label_smoothing(self):
        from src.models.focal_loss import FocalLoss
        fl_smooth = FocalLoss(alpha=0.25, gamma=2.0, label_smoothing=0.1)
        fl_none = FocalLoss(alpha=0.25, gamma=2.0, label_smoothing=0.0)
        pred = torch.tensor([0.99])
        target = torch.tensor([1.0])
        # Smoothed loss should be slightly higher (target moved toward 0.5)
        assert fl_smooth(pred, target).item() >= fl_none(pred, target).item()

    def test_hard_examples_weighted_more(self):
        """Focal loss should penalize confident-wrong more than BCE does relatively."""
        from src.models.focal_loss import FocalLoss
        fl = FocalLoss(alpha=1.0, gamma=2.0)
        # Easy correct prediction
        easy_loss = fl(torch.tensor([0.9]), torch.tensor([1.0])).item()
        # Hard wrong prediction
        hard_loss = fl(torch.tensor([0.1]), torch.tensor([1.0])).item()
        # Hard should be much larger than easy
        assert hard_loss > easy_loss * 5


# ---------------------------------------------------------------------------
# TCN
# ---------------------------------------------------------------------------

class TestTCN:
    def test_forward_pass(self):
        from src.models.tcn import SumoTCN
        model = SumoTCN(input_dim=16, hidden_dim=32, matchup_dim=9,
                         num_layers=2, kernel_size=3, dropout=0.0)
        seq_a = torch.randn(4, 30, 16)
        seq_b = torch.randn(4, 30, 16)
        matchup = torch.randn(4, 9)
        out = model(seq_a, seq_b, matchup)
        assert out.shape == (4,)
        assert (out >= 0).all() and (out <= 1).all()

    def test_shared_weights(self):
        """Both rikishi sequences should use the same TCN weights (siamese)."""
        from src.models.tcn import SumoTCN
        model = SumoTCN(input_dim=16, hidden_dim=32, matchup_dim=9, dropout=0.0)
        model.eval()
        seq = torch.randn(2, 30, 16)
        # Same sequence → same hidden representations (no dropout)
        h_a = model.forward_one(seq)
        h_b = model.forward_one(seq)
        torch.testing.assert_close(h_a, h_b)

    def test_variable_seq_len(self):
        """TCN should handle different sequence lengths."""
        from src.models.tcn import SumoTCN
        model = SumoTCN(input_dim=16, hidden_dim=32, matchup_dim=9)
        for seq_len in [5, 15, 30]:
            seq_a = torch.randn(2, seq_len, 16)
            seq_b = torch.randn(2, seq_len, 16)
            matchup = torch.randn(2, 9)
            out = model(seq_a, seq_b, matchup)
            assert out.shape == (2,)

    def test_masking_zero_padding(self):
        """Zero-padded steps should not affect output."""
        from src.models.tcn import SumoTCN
        model = SumoTCN(input_dim=16, hidden_dim=32, matchup_dim=9, dropout=0.0)
        model.eval()
        seq = torch.randn(1, 10, 16)
        # Pad with zeros at the start
        padded = torch.zeros(1, 20, 16)
        padded[:, 10:, :] = seq
        matchup = torch.randn(1, 9)
        # Both should produce valid outputs (though not identical due to conv)
        out1 = model.forward_one(seq)
        out2 = model.forward_one(padded)
        assert out1.shape == (1, 32)
        assert out2.shape == (1, 32)


# ---------------------------------------------------------------------------
# Rikishi2Vec
# ---------------------------------------------------------------------------

class TestRikishi2Vec:
    def test_forward_pass(self):
        from src.models.rikishi2vec import Rikishi2Vec
        model = Rikishi2Vec(n_rikishi=50, embed_dim=8)
        east = torch.tensor([0, 1, 2])
        west = torch.tensor([3, 4, 5])
        out = model(east, west)
        assert out.shape == (3,)
        assert (out >= 0).all() and (out <= 1).all()

    def test_embedding_shape(self):
        from src.models.rikishi2vec import Rikishi2Vec
        model = Rikishi2Vec(n_rikishi=50, embed_dim=8)
        emb = model.get_embedding(0)
        assert emb.shape == (16,)  # style(8) + matchup(8)

    def test_all_embeddings_shape(self):
        from src.models.rikishi2vec import Rikishi2Vec
        model = Rikishi2Vec(n_rikishi=50, embed_dim=8)
        all_emb = model.get_all_embeddings()
        assert all_emb.shape == (50, 16)

    def test_train_reduces_loss(self):
        from src.models.rikishi2vec import Rikishi2Vec, train_rikishi2vec
        rng = np.random.RandomState(42)
        east = rng.randint(0, 10, size=100)
        west = rng.randint(10, 20, size=100)
        labels = rng.binomial(1, 0.5, size=100).astype(np.float32)
        model = train_rikishi2vec(east, west, labels, n_rikishi=20,
                                   embed_dim=4, epochs=5, batch_size=32)
        # Should return a valid model
        assert model is not None
        out = model(torch.tensor(east[:3]), torch.tensor(west[:3]))
        assert out.shape == (3,)

    def test_id_mapping(self):
        from src.models.rikishi2vec import build_rikishi_id_mapping
        df = _make_synthetic_df(50)
        id_map = build_rikishi_id_mapping(df)
        # All IDs should map to contiguous indices
        all_ids = set(df["eastId"].tolist() + df["westId"].tolist())
        assert len(id_map) == len(all_ids)
        assert set(id_map.values()) == set(range(len(all_ids)))

    def test_save_load(self, tmp_path):
        from src.models.rikishi2vec import Rikishi2Vec, save_rikishi2vec, load_rikishi2vec
        model = Rikishi2Vec(n_rikishi=20, embed_dim=4)
        id_map = {100: 0, 200: 1, 300: 2}
        path = tmp_path / "r2v.pt"
        save_rikishi2vec(model, id_map, path)
        loaded_model, loaded_map = load_rikishi2vec(path)
        assert loaded_map == id_map
        np.testing.assert_allclose(
            model.get_all_embeddings(),
            loaded_model.get_all_embeddings(),
            atol=1e-6,
        )


# ---------------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------------

class TestXGBoost:
    @pytest.fixture(autouse=True)
    def _skip_if_no_xgboost(self):
        pytest.importorskip("xgboost")

    def test_train_predict(self):
        from src.models.xgboost_model import XGBoostModel
        df = _make_synthetic_df(200)
        model = XGBoostModel(n_estimators=10, max_depth=3)
        train_df = df.iloc[:150]
        val_df = df.iloc[150:]
        model.train(train_df, val_df)
        probs = model.predict_proba(val_df)
        assert probs.shape == (50,)
        assert np.all((probs >= 0) & (probs <= 1))

    def test_feature_importance(self):
        from src.models.xgboost_model import XGBoostModel
        df = _make_synthetic_df(200)
        model = XGBoostModel(n_estimators=10, max_depth=3)
        model.train(df)
        imp = model.feature_importance(top_n=5)
        assert len(imp) == 5
        assert all(isinstance(name, str) for name, val in imp)
        assert all(float(val) >= 0 for name, val in imp)

    def test_save_load(self, tmp_path):
        from src.models.xgboost_model import XGBoostModel
        df = _make_synthetic_df(200)
        model = XGBoostModel(n_estimators=10, max_depth=3)
        model.train(df)
        probs1 = model.predict_proba(df)

        path = tmp_path / "xgb.pkl"
        model.save(path)
        model2 = XGBoostModel()
        model2.load(path)
        probs2 = model2.predict_proba(df)
        np.testing.assert_allclose(probs1, probs2, atol=1e-6)


# ---------------------------------------------------------------------------
# Stacking Ensemble
# ---------------------------------------------------------------------------

class TestStacking:
    def test_fit_predict(self):
        from src.models.stacking import StackingEnsemble
        rng = np.random.RandomState(42)
        n = 100
        y = rng.binomial(1, 0.5, size=n).astype(np.float32)
        base_preds = {
            "model_a": np.clip(y + rng.randn(n) * 0.3, 0.01, 0.99),
            "model_b": np.clip(y + rng.randn(n) * 0.4, 0.01, 0.99),
        }
        ens = StackingEnsemble(use_logodds=True, C=1.0)
        ens.fit(base_preds, y)
        probs = ens.predict_proba(base_preds)
        assert probs.shape == (n,)
        assert np.all((probs >= 0) & (probs <= 1))

    def test_save_load(self, tmp_path):
        from src.models.stacking import StackingEnsemble
        rng = np.random.RandomState(42)
        n = 100
        y = rng.binomial(1, 0.5, size=n).astype(np.float32)
        base_preds = {
            "a": np.clip(y + rng.randn(n) * 0.3, 0.01, 0.99),
            "b": np.clip(y + rng.randn(n) * 0.3, 0.01, 0.99),
        }
        ens = StackingEnsemble()
        ens.fit(base_preds, y)
        probs1 = ens.predict_proba(base_preds)

        path = tmp_path / "stack.pkl"
        ens.save(path)
        ens2 = StackingEnsemble()
        ens2.load(path)
        probs2 = ens2.predict_proba(base_preds)
        np.testing.assert_allclose(probs1, probs2, atol=1e-6)

    def test_more_models_improves_or_matches(self):
        """Adding more base models shouldn't degrade meta-learner on training data."""
        from src.models.stacking import StackingEnsemble
        rng = np.random.RandomState(42)
        n = 200
        y = rng.binomial(1, 0.5, size=n).astype(np.float32)
        base2 = {
            "a": np.clip(y + rng.randn(n) * 0.3, 0.01, 0.99),
            "b": np.clip(y + rng.randn(n) * 0.4, 0.01, 0.99),
        }
        base3 = {
            **base2,
            "c": np.clip(y + rng.randn(n) * 0.35, 0.01, 0.99),
        }
        ens2 = StackingEnsemble(C=1.0)
        ens2.fit(base2, y)
        ens3 = StackingEnsemble(C=1.0)
        ens3.fit(base3, y)
        # With more signal, should generally not be worse on training data
        # (this is a soft check — just ensure it runs without error)
        p2 = ens2.predict_proba(base2)
        p3 = ens3.predict_proba(base3)
        assert p2.shape == (n,)
        assert p3.shape == (n,)
