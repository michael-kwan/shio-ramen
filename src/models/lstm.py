"""Siamese LSTM/GRU model for sumo bout prediction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from src.features.schema import RIKISHI_FEATURES, MATCHUP_FEATURES


class SumoBoutDataset(Dataset):
    """Dataset of (seq_a, seq_b, matchup_features, label) tuples."""

    def __init__(
        self,
        sequences_a: np.ndarray,  # (N, seq_len, feat_dim)
        sequences_b: np.ndarray,
        matchup_feats: np.ndarray,  # (N, matchup_dim)
        labels: np.ndarray,  # (N,)
    ):
        self.seq_a = torch.tensor(sequences_a, dtype=torch.float32)
        self.seq_b = torch.tensor(sequences_b, dtype=torch.float32)
        self.matchup = torch.tensor(matchup_feats, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.seq_a[idx], self.seq_b[idx], self.matchup[idx], self.labels[idx]


class SumoLSTM(nn.Module):
    """Siamese LSTM/GRU: processes each rikishi's bout sequence, then combines
    hidden states with matchup features for prediction."""

    def __init__(
        self,
        input_dim: int = len(RIKISHI_FEATURES),
        hidden_dim: int = 64,
        matchup_dim: int = len(MATCHUP_FEATURES),
        num_layers: int = 2,
        dropout: float = 0.3,
        rnn_type: str = "lstm",
    ):
        super().__init__()
        self.rnn_type = rnn_type
        rnn_cls = nn.LSTM if rnn_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        fc_input = hidden_dim * 2 + matchup_dim
        self.fc = nn.Sequential(
            nn.Linear(fc_input, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward_one(self, seq: torch.Tensor) -> torch.Tensor:
        """Process one rikishi's sequence. Returns final hidden state."""
        if self.rnn_type == "lstm":
            _, (h_n, _) = self.rnn(seq)
        else:
            _, h_n = self.rnn(seq)
        return h_n[-1]  # last layer's hidden state: (batch, hidden_dim)

    def forward(
        self,
        seq_a: torch.Tensor,
        seq_b: torch.Tensor,
        matchup: torch.Tensor,
    ) -> torch.Tensor:
        h_a = self.forward_one(seq_a)
        h_b = self.forward_one(seq_b)
        combined = torch.cat([h_a, h_b, matchup], dim=1)
        return torch.sigmoid(self.fc(combined)).squeeze(-1)


class SumoGRUAttention(nn.Module):
    """Siamese GRU with self-attention over the sequence outputs.

    Instead of just using the final hidden state, applies attention
    over all GRU outputs to learn which past bouts matter most.
    """

    def __init__(
        self,
        input_dim: int = 16,
        hidden_dim: int = 64,
        matchup_dim: int = 9,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.rnn = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # Attention: score each timestep, then weighted sum
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )
        fc_input = hidden_dim * 2 + matchup_dim
        self.fc = nn.Sequential(
            nn.Linear(fc_input, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward_one(self, seq: torch.Tensor) -> torch.Tensor:
        """Process one rikishi's sequence with attention. Returns context vector."""
        outputs, _ = self.rnn(seq)  # (batch, seq_len, hidden_dim)
        # Create mask for zero-padded timesteps
        mask = (seq.abs().sum(dim=-1) > 0).float()  # (batch, seq_len)
        scores = self.attn(outputs).squeeze(-1)  # (batch, seq_len)
        # Mask out padding with large negative value
        scores = scores.masked_fill(mask == 0, -1e9)
        weights = torch.softmax(scores, dim=1)  # (batch, seq_len)
        context = (outputs * weights.unsqueeze(-1)).sum(dim=1)  # (batch, hidden_dim)
        return context

    def forward(
        self,
        seq_a: torch.Tensor,
        seq_b: torch.Tensor,
        matchup: torch.Tensor,
    ) -> torch.Tensor:
        h_a = self.forward_one(seq_a)
        h_b = self.forward_one(seq_b)
        combined = torch.cat([h_a, h_b, matchup], dim=1)
        return torch.sigmoid(self.fc(combined)).squeeze(-1)


class SumoTransformer(nn.Module):
    """Siamese Transformer encoder for bout sequence processing.

    Uses positional encoding + transformer encoder layers instead of RNN.
    Better at capturing long-range dependencies in bout history.
    """

    def __init__(
        self,
        input_dim: int = 16,
        hidden_dim: int = 64,
        matchup_dim: int = 9,
        num_layers: int = 2,
        nhead: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        # Project input to hidden_dim
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        # Learnable positional encoding
        self.pos_embed = nn.Parameter(torch.randn(1, 128, hidden_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim)
        fc_input = hidden_dim * 2 + matchup_dim
        self.fc = nn.Sequential(
            nn.Linear(fc_input, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward_one(self, seq: torch.Tensor) -> torch.Tensor:
        """Process one rikishi's sequence. Returns pooled representation."""
        B, T, _ = seq.shape
        x = self.input_proj(seq)  # (B, T, hidden_dim)
        x = x + self.pos_embed[:, :T, :]
        # Padding mask: True where padded (all zeros)
        pad_mask = (seq.abs().sum(dim=-1) == 0)  # (B, T)
        x = self.encoder(x, src_key_padding_mask=pad_mask)
        x = self.norm(x)
        # Mean pool over non-padded positions
        mask = (~pad_mask).float().unsqueeze(-1)  # (B, T, 1)
        denom = mask.sum(dim=1).clamp(min=1)  # (B, 1)
        pooled = (x * mask).sum(dim=1) / denom  # (B, hidden_dim)
        return pooled

    def forward(
        self,
        seq_a: torch.Tensor,
        seq_b: torch.Tensor,
        matchup: torch.Tensor,
    ) -> torch.Tensor:
        h_a = self.forward_one(seq_a)
        h_b = self.forward_one(seq_b)
        combined = torch.cat([h_a, h_b, matchup], dim=1)
        return torch.sigmoid(self.fc(combined)).squeeze(-1)


def train_lstm(
    train_dataset: SumoBoutDataset,
    val_dataset: SumoBoutDataset | None = None,
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: str = "cpu",
    rnn_type: str = "lstm",
    hidden_dim: int = 64,
    dropout: float = 0.3,
    input_dim: int | None = None,
    matchup_dim: int | None = None,
    use_attention: bool = False,
    use_transformer: bool = False,
    use_focal_loss: bool = False,
    label_smoothing: float = 0.0,
) -> nn.Module:
    """Train the LSTM/GRU/GRU-Attention/Transformer model. Returns trained model."""
    from src.models.evaluate import evaluate_predictions

    if input_dim is None:
        input_dim = train_dataset.seq_a.shape[-1]
    if matchup_dim is None:
        matchup_dim = train_dataset.matchup.shape[-1]

    if use_transformer:
        model = SumoTransformer(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            matchup_dim=matchup_dim,
            dropout=dropout,
        ).to(device)
    elif use_attention:
        model = SumoGRUAttention(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            matchup_dim=matchup_dim,
            dropout=dropout,
        ).to(device)
    else:
        model = SumoLSTM(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            matchup_dim=matchup_dim,
            dropout=dropout,
            rnn_type=rnn_type,
        ).to(device)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model: {rnn_type.upper()}, hidden={hidden_dim}, dropout={dropout}, "
          f"params={param_count:,}, weight_decay={weight_decay}")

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
    early_stop_patience = 8

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for seq_a, seq_b, matchup, labels in train_loader:
            seq_a, seq_b, matchup, labels = (
                seq_a.to(device), seq_b.to(device),
                matchup.to(device), labels.to(device),
            )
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
                    seq_a, seq_b, matchup, labels = (
                        seq_a.to(device), seq_b.to(device),
                        matchup.to(device), labels.to(device),
                    )
                    preds = model(seq_a, seq_b, matchup)
                    all_preds.append(preds.cpu().numpy())
                    all_labels.append(labels.cpu().numpy())
                all_preds_arr = np.concatenate(all_preds)
                all_labels_arr = np.concatenate(all_labels)
                metrics = evaluate_predictions(all_labels_arr, all_preds_arr)
                val_loss = metrics["log_loss"]
                msg += f" - val_loss: {val_loss:.4f} - val_acc: {metrics['accuracy']:.4f}"

                scheduler.step(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    torch.save(model.state_dict(), "models/lstm_best.pt")
                    msg += " *"
                else:
                    patience_counter += 1

        print(msg)

        if patience_counter >= early_stop_patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    if val_dataset is not None:
        best_path = Path("models/lstm_best.pt")
        if best_path.exists():
            model.load_state_dict(torch.load(best_path, weights_only=True))

    return model
