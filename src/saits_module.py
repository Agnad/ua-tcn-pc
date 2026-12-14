"""PyTorch SAITS (Self-Attention-based Imputation for Time Series).

Implementation of Du et al. (Expert Systems with Applications, 2023):
- Two Diagonally-Masked Self-Attention (DMSA) blocks with sinusoidal positional encoding.
- Attention-weighted combination of Block 1 and Block 2 imputations.
- Joint Masked Imputation Task (MIT) + Observed Reconstruction Task (ORT) MAE loss.
- Strict training-fold fit and inductive zero-leakage validation/test imputation.
"""

from __future__ import annotations

import math
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 64):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class DiagonallyMaskedMultiHeadAttention(nn.Module):
    """Multi-head self-attention with diagonal mask preventing step t attending to itself."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        q = self.w_q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        k = self.w_k(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        diag_mask = torch.eye(T, device=x.device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
        scores = scores.masked_fill(diag_mask, -1e9)
        attn = torch.softmax(scores, dim=-1)
        attn_drop = self.drop(attn)

        out = torch.matmul(attn_drop, v)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.w_o(out), attn.mean(dim=1)


class DMSALayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ffn: int, dropout: float = 0.1):
        super().__init__()
        self.attn = DiagonallyMaskedMultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ffn, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        attn_out, attn_w = self.attn(x)
        x = self.norm1(x + self.drop(attn_out))
        x = self.norm2(x + self.ffn(x))
        return x, attn_w


class SAITSNet(nn.Module):
    """Two-block DMSA SAITS network operating on (B, T, M) time-series tensors."""

    def __init__(
        self,
        n_features: int = 48,
        seq_len: int = 12,
        d_model: int = 128,
        n_heads: int = 4,
        d_ffn: int = 256,
        n_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_features = n_features
        self.seq_len = seq_len

        self.pos_enc = PositionalEncoding(d_model, max_len=max(seq_len + 4, 64))

        self.emb1 = nn.Linear(n_features * 2, d_model)
        self.block1 = nn.ModuleList([DMSALayer(d_model, n_heads, d_ffn, dropout) for _ in range(n_layers)])
        self.out1 = nn.Linear(d_model, n_features)

        self.emb2 = nn.Linear(n_features * 2, d_model)
        self.block2 = nn.ModuleList([DMSALayer(d_model, n_heads, d_ffn, dropout) for _ in range(n_layers)])
        self.out2 = nn.Linear(d_model, n_features)

        self.weight_combine = nn.Linear(seq_len + n_features, n_features)

    def forward(self, x_in: torch.Tensor, w_in: torch.Tensor) -> dict[str, torch.Tensor]:
        h1 = self.pos_enc(self.emb1(torch.cat([x_in, w_in], dim=-1)))
        for layer in self.block1:
            h1, _ = layer(h1)
        x_tilde_1 = self.out1(h1)
        x_c1 = w_in * x_in + (1.0 - w_in) * x_tilde_1

        h2 = self.pos_enc(self.emb2(torch.cat([x_c1, w_in], dim=-1)))
        attn_w = None
        for layer in self.block2:
            h2, attn_w = layer(h2)
        x_tilde_2 = self.out2(h2)

        eta = torch.sigmoid(self.weight_combine(torch.cat([attn_w, w_in], dim=-1)))
        x_tilde_3 = (1.0 - eta) * x_tilde_1 + eta * x_tilde_2
        x_imputed = w_in * x_in + (1.0 - w_in) * x_tilde_3

        return {
            "x_tilde_1": x_tilde_1,
            "x_tilde_2": x_tilde_2,
            "x_tilde_3": x_tilde_3,
            "x_imputed": x_imputed,
        }


class SAITSImputer:
    """Fold-isolated SAITS trainer and inductive imputer for (N, M, T) EHR tensors."""

    def __init__(
        self,
        n_features: int = 48,
        seq_len: int = 12,
        d_model: int = 128,
        n_heads: int = 4,
        d_ffn: int = 256,
        n_layers: int = 2,
        dropout: float = 0.1,
        epochs: int = 60,
        batch_size: int = 128,
        lr: float = 1e-3,
        mit_mask_rate: float = 0.20,
        seed: int = 42,
        device: torch.device | None = None,
    ):
        self.n_features = n_features
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_ffn = d_ffn
        self.n_layers = n_layers
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.mit_mask_rate = mit_mask_rate
        self.seed = seed
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: SAITSNet | None = None
        self.train_stats: dict = {}

    @staticmethod
    def _masked_mae(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return (torch.abs(pred - target) * mask).sum() / mask.sum().clamp(min=1.0)

    def fit(self, X_tr: np.ndarray, W_tr: np.ndarray) -> SAITSImputer:
        """Fit SAITS strictly on training-fold (X_tr, W_tr) of shape (N, M, T)."""
        _set_seed(self.seed)
        X_t = torch.tensor(np.transpose(X_tr, (0, 2, 1)), dtype=torch.float32)
        W_t = torch.tensor(np.transpose(W_tr, (0, 2, 1)), dtype=torch.float32)

        ds = TensorDataset(X_t, W_t)
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        self.model = SAITSNet(
            n_features=self.n_features,
            seq_len=self.seq_len,
            d_model=self.d_model,
            n_heads=self.n_heads,
            d_ffn=self.d_ffn,
            n_layers=self.n_layers,
            dropout=self.dropout,
        ).to(self.device)

        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)

        max_grad_norm = 0.0
        final_loss = 0.0
        for ep in range(1, self.epochs + 1):
            self.model.train()
            ep_loss = 0.0
            n_b = 0
            for xb, wb in loader:
                xb, wb = xb.to(self.device), wb.to(self.device)
                rand_u = torch.rand_like(wb)
                m_art = ((wb > 0.5) & (rand_u < self.mit_mask_rate)).float()
                w_in = wb * (1.0 - m_art)
                x_in = xb * w_in

                opt.zero_grad()
                out = self.model(x_in, w_in)
                ort_loss = (
                    self._masked_mae(out["x_tilde_1"], xb, w_in)
                    + self._masked_mae(out["x_tilde_2"], xb, w_in)
                    + self._masked_mae(out["x_tilde_3"], xb, w_in)
                ) / 3.0
                mit_loss = self._masked_mae(out["x_tilde_3"], xb, m_art)
                loss = mit_loss + ort_loss
                if not torch.isfinite(loss):
                    raise RuntimeError(f"SAITS non-finite loss at epoch {ep}: {loss.item()}")
                loss.backward()
                gnorm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0))
                if not np.isfinite(gnorm):
                    raise RuntimeError(f"SAITS non-finite grad norm at epoch {ep}: {gnorm}")
                max_grad_norm = max(max_grad_norm, gnorm)
                opt.step()
                ep_loss += float(loss.item())
                n_b += 1
            sched.step()
            final_loss = ep_loss / max(n_b, 1)

        self.train_stats = {
            "final_loss": round(final_loss, 6),
            "max_grad_norm": round(max_grad_norm, 4),
        }
        return self

    @torch.no_grad()
    def transform(self, X_np: np.ndarray, W_np: np.ndarray, return_raw: bool = False) -> np.ndarray:
        """Inductively impute (N, M, T) tensor using frozen training-fold SAITS model."""
        assert self.model is not None, "SAITSImputer must be fitted before transform()."
        self.model.eval()
        X_t = torch.tensor(np.transpose(X_np, (0, 2, 1)), dtype=torch.float32)
        W_t = torch.tensor(np.transpose(W_np, (0, 2, 1)), dtype=torch.float32)
        loader = DataLoader(TensorDataset(X_t, W_t), batch_size=256, shuffle=False)

        outs = []
        for xb, wb in loader:
            xb, wb = xb.to(self.device), wb.to(self.device)
            res = self.model(xb * wb, wb)
            key = "x_tilde_3" if return_raw else "x_imputed"
            outs.append(res[key].cpu().numpy())

        pred_ntm = np.concatenate(outs, axis=0)
        pred_nmt = np.transpose(pred_ntm, (0, 2, 1)).astype(np.float32)
        assert np.isfinite(pred_nmt).all(), "SAITS produced non-finite imputations!"
        return pred_nmt
