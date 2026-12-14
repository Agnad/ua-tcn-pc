"""Standard L2-regularized deterministic CP completion baseline (Wang et al., 2024)."""

from __future__ import annotations

import numpy as np
import torch


class WeightedCPCompletion:
    """Regularized weighted CP tensor completion via alternating least squares (ALS)."""

    def __init__(self, rank: int = 16, reg: float = 1e-1, n_iter: int = 25, seed: int = 42):
        self.rank = rank
        self.reg = reg
        self.n_iter = n_iter
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.B: torch.Tensor | None = None
        self.C: torch.Tensor | None = None

    def _solve_mode(
        self, X_mat: torch.Tensor, W_mat: torch.Tensor, KR: torch.Tensor, n_rows: int
    ) -> torch.Tensor:
        """Solve (KR^T diag(w_i) KR + reg * I) f_i = KR^T (w_i * x_i) for all rows."""
        R = self.rank
        eye = self.reg * torch.eye(R, device=self.device, dtype=torch.float32)
        weighted_KR = W_mat.unsqueeze(-1) * KR.unsqueeze(0)
        G = torch.bmm(weighted_KR.transpose(1, 2), KR.unsqueeze(0).expand(n_rows, -1, -1))
        G = G + eye.unsqueeze(0)
        rhs = torch.bmm(weighted_KR.transpose(1, 2), X_mat.unsqueeze(-1))
        return torch.linalg.solve(G, rhs).squeeze(-1)

    def fit_transform(self, X_np: np.ndarray, W_np: np.ndarray) -> np.ndarray:
        N, M, T = X_np.shape
        R = self.rank
        gen = torch.Generator(device=self.device).manual_seed(self.seed)
        X = torch.tensor(X_np, device=self.device, dtype=torch.float32)
        W = torch.tensor(W_np, device=self.device, dtype=torch.float32)

        A = 0.1 * torch.randn((N, R), generator=gen, device=self.device, dtype=torch.float32)
        B = 0.1 * torch.randn((M, R), generator=gen, device=self.device, dtype=torch.float32)
        C = 0.1 * torch.randn((T, R), generator=gen, device=self.device, dtype=torch.float32)

        X_0, W_0 = X.reshape(N, M * T), W.reshape(N, M * T)
        X_1, W_1 = X.permute(1, 0, 2).reshape(M, N * T), W.permute(1, 0, 2).reshape(M, N * T)
        X_2, W_2 = X.permute(2, 0, 1).reshape(T, N * M), W.permute(2, 0, 1).reshape(T, N * M)

        for _ in range(self.n_iter):
            KR_BC = (B[:, None, :] * C[None, :, :]).reshape(M * T, R)
            A = self._solve_mode(X_0, W_0, KR_BC, N)

            KR_AC = (A[:, None, :] * C[None, :, :]).reshape(N * T, R)
            B = self._solve_mode(X_1, W_1, KR_AC, M)

            KR_AB = (A[:, None, :] * B[None, :, :]).reshape(N * M, R)
            C = self._solve_mode(X_2, W_2, KR_AB, T)

        self.B = B.detach()
        self.C = C.detach()
        X_hat = torch.einsum("nr,mr,tr->nmt", A, B, C)
        return X_hat.detach().cpu().numpy()

    def transform(self, X_np: np.ndarray, W_np: np.ndarray) -> np.ndarray:
        """Inductive completion for held-out patients using frozen (B, C)."""
        assert self.B is not None and self.C is not None, "Model must be fitted first."
        N, M, T = X_np.shape
        R = self.rank
        X_0 = torch.tensor(X_np, device=self.device, dtype=torch.float32).reshape(N, M * T)
        W_0 = torch.tensor(W_np, device=self.device, dtype=torch.float32).reshape(N, M * T)
        KR_BC = (self.B[:, None, :] * self.C[None, :, :]).reshape(M * T, R)
        A_val = self._solve_mode(X_0, W_0, KR_BC, N)
        X_hat = torch.einsum("nr,mr,tr->nmt", A_val, self.B, self.C)
        return X_hat.detach().cpu().numpy()
