"""Rikishi2Vec: learn low-dimensional rikishi embeddings from bout history.

Inspired by Word2Vec skip-gram: given a bout between rikishi A and B,
predict whether A won. The learned embeddings capture latent "style"
beyond explicit kimarite features.

Two modes:
1. Pretrain embeddings on all historical bouts (unsupervised-ish).
2. Use pretrained embeddings as additional features in downstream models.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


class RikishiPairDataset(Dataset):
    """Dataset of (rikishi_a_id, rikishi_b_id, label) for embedding pretraining."""

    def __init__(
        self,
        east_ids: np.ndarray,
        west_ids: np.ndarray,
        labels: np.ndarray,
    ):
        self.east_ids = torch.tensor(east_ids, dtype=torch.long)
        self.west_ids = torch.tensor(west_ids, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.east_ids[idx], self.west_ids[idx], self.labels[idx]


class Rikishi2Vec(nn.Module):
    """Learn rikishi embeddings via bout outcome prediction.

    Each rikishi gets two embeddings:
    - style_embed: their offensive/general style
    - matchup_embed: how they interact with opponents

    Prediction: sigmoid(dot(style_a, matchup_b) - dot(style_b, matchup_a) + bias_a - bias_b)

    This asymmetric formulation captures that A beating B doesn't mean
    B can't also be strong — it's about stylistic matchups.

    Args:
        n_rikishi: total number of unique rikishi.
        embed_dim: embedding dimension per rikishi.
    """

    def __init__(self, n_rikishi: int, embed_dim: int = 16):
        super().__init__()
        self.embed_dim = embed_dim
        self.style_embed = nn.Embedding(n_rikishi, embed_dim)
        self.matchup_embed = nn.Embedding(n_rikishi, embed_dim)
        self.bias = nn.Embedding(n_rikishi, 1)

        # Init small
        nn.init.normal_(self.style_embed.weight, 0, 0.01)
        nn.init.normal_(self.matchup_embed.weight, 0, 0.01)
        nn.init.zeros_(self.bias.weight)

    def forward(
        self,
        east_ids: torch.Tensor,
        west_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Predict P(east wins).

        Args:
            east_ids: (batch,) rikishi indices
            west_ids: (batch,) rikishi indices
        Returns:
            probs: (batch,) probabilities
        """
        s_e = self.style_embed(east_ids)      # (B, D)
        s_w = self.style_embed(west_ids)
        m_e = self.matchup_embed(east_ids)
        m_w = self.matchup_embed(west_ids)
        b_e = self.bias(east_ids).squeeze(-1)  # (B,)
        b_w = self.bias(west_ids).squeeze(-1)

        # Asymmetric interaction
        score = (s_e * m_w).sum(dim=-1) - (s_w * m_e).sum(dim=-1) + b_e - b_w
        return torch.sigmoid(score)

    def get_embedding(self, rikishi_idx: int) -> np.ndarray:
        """Get concatenated [style, matchup] embedding for a rikishi."""
        with torch.no_grad():
            s = self.style_embed.weight[rikishi_idx].numpy()
            m = self.matchup_embed.weight[rikishi_idx].numpy()
        return np.concatenate([s, m])

    def get_all_embeddings(self) -> np.ndarray:
        """Get all embeddings as (n_rikishi, embed_dim*2) array."""
        with torch.no_grad():
            s = self.style_embed.weight.numpy()
            m = self.matchup_embed.weight.numpy()
        return np.concatenate([s, m], axis=1)


def train_rikishi2vec(
    east_ids: np.ndarray,
    west_ids: np.ndarray,
    labels: np.ndarray,
    n_rikishi: int,
    embed_dim: int = 16,
    epochs: int = 20,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> Rikishi2Vec:
    """Pretrain Rikishi2Vec embeddings on historical bouts.

    Args:
        east_ids: integer indices (not raw API IDs) for east rikishi.
        west_ids: integer indices for west rikishi.
        labels: 1 if east won, 0 otherwise.
        n_rikishi: total number of unique rikishi.
        embed_dim: embedding dimension.

    Returns:
        Trained Rikishi2Vec model.
    """
    from src.models.evaluate import evaluate_predictions

    dataset = RikishiPairDataset(east_ids, west_ids, labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = Rikishi2Vec(n_rikishi, embed_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCELoss()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        n = 0
        for e_ids, w_ids, lbl in loader:
            optimizer.zero_grad()
            preds = model(e_ids, w_ids)
            loss = criterion(preds, lbl)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n += 1

        avg_loss = total_loss / max(n, 1)

        # Quick eval on full data
        model.eval()
        with torch.no_grad():
            all_preds = model(dataset.east_ids, dataset.west_ids).numpy()
        metrics = evaluate_predictions(labels, all_preds)
        print(f"  Rikishi2Vec epoch {epoch+1:2d}/{epochs} - "
              f"loss: {avg_loss:.4f} - acc: {metrics['accuracy']:.3f}")

    return model


def build_rikishi_id_mapping(df) -> dict[int, int]:
    """Build a mapping from API rikishi IDs to contiguous 0-indexed integers.

    Args:
        df: DataFrame with 'eastId' and 'westId' columns.

    Returns:
        dict mapping API ID -> index.
    """
    all_ids = sorted(set(df["eastId"].astype(int).tolist() +
                         df["westId"].astype(int).tolist()))
    return {api_id: idx for idx, api_id in enumerate(all_ids)}


def save_rikishi2vec(model: Rikishi2Vec, id_map: dict, path: str | Path):
    """Save model weights and ID mapping."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "embed_dim": model.embed_dim,
        "n_rikishi": model.style_embed.num_embeddings,
        "id_map": id_map,
    }, path)


def load_rikishi2vec(path: str | Path) -> tuple[Rikishi2Vec, dict]:
    """Load model weights and ID mapping."""
    data = torch.load(path, weights_only=False)
    model = Rikishi2Vec(data["n_rikishi"], data["embed_dim"])
    model.load_state_dict(data["state_dict"])
    model.eval()
    return model, data["id_map"]
