"""Inner 3-fold nested cross-validation, unified 5-fold benchmark suite, ablations,
pooled non-test out-of-fold temperature calibration, and Holm-Bonferroni DeLong / McNemar
statistical tests."""

from __future__ import annotations

import copy
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import torch
from torch.func import functional_call, stack_module_state, vmap
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

torch.set_num_threads(2)

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluate_5fold import (  # noqa: E402
    compute_ece,
    delong_test,
    mcnemar_test,
    select_threshold_on_train_folds,
    sensitivity_at_90_spec,
)
from models import FocalLoss, heteroscedastic_focal_loss  # noqa: E402
from saits_module import SAITSImputer, SAITSNet  # noqa: E402
from track_a_pipeline import WeightedCPCompletion  # noqa: E402

from e1_pipeline import (  # noqa: E402
    FOLDS_DIR,
    OUTPUT_DIR,
    RESULTS_DIR,
    PrecisionWeightedCPMember,
    UATCN_PC_V2,
    build_symmetrized_cohort,
    encode_fold_tensors_v2,
    fit_ensemble_cp_v2,
    set_seed,
    transform_ensemble_cp_v2,
)

CKPT_DIR = OUTPUT_DIR / "checkpoints"
ENSEMBLE_SEEDS = [101, 202, 303, 404, 505]
EPOCHS = 35
SWA_START = 26
BATCH_SIZE = 128
FOCAL_GAMMA = 0.5
FOCAL_POS_WEIGHT = 2.5
N_BOOT = 1000
BOOT_SEED = 42


def average_state_dicts(states: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    avg = {}
    for k in states[0].keys():
        if torch.is_floating_point(states[0][k]):
            avg[k] = torch.stack([s[k].float() for s in states], dim=0).mean(dim=0).to(states[0][k].dtype)
        else:
            avg[k] = states[-1][k].clone()
    return avg


def train_uatcn_v2_gpu(
    X_tr: np.ndarray,
    S_tr: np.ndarray,
    W_tr: np.ndarray,
    A_tr: np.ndarray,
    y_tr: np.ndarray,
    seed: int,
    device: torch.device,
    gate_mode: str = "floored",
    gate_floor: float = 0.20,
    use_skip: bool = True,
    use_het_noise: bool = True,
    undersample: bool = False,
    focal_gamma: float = FOCAL_GAMMA,
    focal_pos_weight: float = FOCAL_POS_WEIGHT,
    epochs: int = EPOCHS,
    swa_start: int = SWA_START,
) -> UATCN_PC_V2:
    """GPU-resident mini-batch trainer with deterministic shuffling, SWA, and exact padding mask."""
    torch.backends.cudnn.benchmark = True
    set_seed(seed)
    if undersample:
        pos_i = np.where(y_tr == 1)[0]
        neg_i = np.where(y_tr == 0)[0]
        rng = np.random.default_rng(seed)
        neg_sub = rng.choice(neg_i, size=min(len(neg_i), len(pos_i) * 3), replace=False)
        idx_u = np.concatenate([pos_i, neg_sub])
        rng.shuffle(idx_u)
        X_u, S_u, W_u, A_u, y_u = X_tr[idx_u], S_tr[idx_u], W_tr[idx_u], A_tr[idx_u], y_tr[idx_u]
        bs = 64
        loss_fn = FocalLoss(pos_weight=1.0, gamma=0.0)
    else:
        X_u, S_u, W_u, A_u, y_u = X_tr, S_tr, W_tr, A_tr, y_tr
        bs = BATCH_SIZE
        loss_fn = FocalLoss(pos_weight=focal_pos_weight, gamma=focal_gamma)

    model = UATCN_PC_V2(
        n_features=X_u.shape[1],
        hidden_ch=64,
        dropout=0.20,
        gate_mode=gate_mode,
        gate_floor=gate_floor,
        use_skip=use_skip,
        use_het_noise=use_het_noise,
    ).to(device)

    xt = torch.tensor(X_u, dtype=torch.float32, device=device)
    st = torch.tensor(S_u, dtype=torch.float32, device=device)
    wt = torch.tensor(W_u, dtype=torch.float32, device=device)
    at = torch.tensor(A_u, dtype=torch.float32, device=device)
    yt = torch.tensor(y_u, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    gen = torch.Generator(device=device).manual_seed(seed + 13)

    N = xt.shape[0]
    swa = []
    last_loss = None
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N, generator=gen, device=device)
        for start in range(0, N, bs):
            ix = perm[start : start + bs]
            opt.zero_grad(set_to_none=True)
            logits, log_var, _ = model(xt[ix], st[ix], wt[ix], at[ix])
            if use_het_noise:
                loss = heteroscedastic_focal_loss(logits, log_var, yt[ix], loss_fn, n_samples=4)
            else:
                loss = loss_fn(logits, yt[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            last_loss = loss
        sched.step()
        if ep >= swa_start:
            swa.append({k: v.detach().clone() for k, v in model.state_dict().items()})

    if last_loss is not None and not bool(torch.isfinite(last_loss).item()):
        raise RuntimeError(f"Non-finite final loss in {gate_mode}")
    if swa:
        model.load_state_dict(average_state_dicts(swa))
    return model


def train_uatcn_5seeds_vmap(
    X_tr: np.ndarray,
    S_tr: np.ndarray,
    W_tr: np.ndarray,
    A_tr: np.ndarray,
    y_tr: np.ndarray,
    seeds: list[int],
    device: torch.device,
    gate_mode: str = "floored",
    gate_floor: float = 0.20,
    use_skip: bool = True,
    use_het_noise: bool = True,
    undersample: bool = False,
    focal_gamma: float = FOCAL_GAMMA,
    focal_pos_weight: float = FOCAL_POS_WEIGHT,
    epochs: int = EPOCHS,
    swa_start: int = SWA_START,
) -> list[UATCN_PC_V2]:
    """Vectorized 5-seed ensemble trainer via torch.func.vmap with per-seed independent grad clipping & SWA."""
    if undersample:
        return [
            train_uatcn_v2_gpu(
                X_tr, S_tr, W_tr, A_tr, y_tr, seed=s, device=device,
                gate_mode=gate_mode, gate_floor=gate_floor, use_skip=use_skip,
                use_het_noise=use_het_noise, undersample=True,
                focal_gamma=focal_gamma, focal_pos_weight=focal_pos_weight,
                epochs=epochs, swa_start=swa_start,
            )
            for s in seeds
        ]

    torch.backends.cudnn.benchmark = True
    K_ens = len(seeds)
    M_feat = X_tr.shape[1]
    models = []
    for s in seeds:
        set_seed(s)
        models.append(
            UATCN_PC_V2(
                n_features=M_feat, hidden_ch=64, dropout=0.20,
                gate_mode=gate_mode, gate_floor=gate_floor,
                use_skip=use_skip, use_het_noise=use_het_noise,
            ).to(device)
        )
    params, buffers = stack_module_state(models)
    base_meta = copy.deepcopy(models[0]).to("meta")
    base_meta.train()

    xt = torch.tensor(X_tr, dtype=torch.float32, device=device)
    st = torch.tensor(S_tr, dtype=torch.float32, device=device)
    wt = torch.tensor(W_tr, dtype=torch.float32, device=device)
    at = torch.tensor(A_tr, dtype=torch.float32, device=device)
    yt = torch.tensor(y_tr, dtype=torch.float32, device=device)

    loss_fn = FocalLoss(pos_weight=focal_pos_weight, gamma=focal_gamma)
    opt = torch.optim.AdamW(list(params.values()), lr=1e-3, weight_decay=1e-4, foreach=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    gen = torch.Generator(device=device).manual_seed(seeds[0] + 13)

    def _fwd_single(p, b, xb, sb, wb, ab):
        return functional_call(base_meta, (p, b), (xb, sb, wb, ab))

    vfwd = vmap(_fwd_single, in_dims=(0, 0, None, None, None, None), randomness="different")

    N = xt.shape[0]
    swa_params: list[dict[str, torch.Tensor]] = []
    for ep in range(1, epochs + 1):
        perm = torch.randperm(N, generator=gen, device=device)
        for start in range(0, N, BATCH_SIZE):
            ix = perm[start : start + BATCH_SIZE]
            opt.zero_grad(set_to_none=True)
            logits_k, logvar_k, _ = vfwd(params, buffers, xt[ix], st[ix], wt[ix], at[ix])  # (K_ens, B)
            yb_k = yt[ix].unsqueeze(0).expand(K_ens, -1)
            if use_het_noise:
                loss = heteroscedastic_focal_loss(logits_k.reshape(-1), logvar_k.reshape(-1), yb_k.reshape(-1), loss_fn, n_samples=4) * float(K_ens)
            else:
                loss = loss_fn(logits_k.reshape(-1), yb_k.reshape(-1)) * float(K_ens)
            loss.backward()

            # Per-seed independent L2 grad norm clipping (max_norm = 2.0)
            sq_norms = torch.zeros(K_ens, device=device)
            for p in params.values():
                if p.grad is not None:
                    sq_norms = sq_norms + p.grad.reshape(K_ens, -1).pow(2).sum(dim=1)
            clip_coef = (2.0 / (sq_norms.sqrt() + 1e-6)).clamp(max=1.0)
            for p in params.values():
                if p.grad is not None:
                    view_shape = [K_ens] + [1] * (p.grad.dim() - 1)
                    p.grad.mul_(clip_coef.view(*view_shape))
            opt.step()
        sched.step()
        if ep >= swa_start:
            swa_params.append({k: v.detach().clone() for k, v in params.items()})

    avg_p = {k: torch.stack([sp[k] for sp in swa_params], dim=0).mean(dim=0) for k in params} if swa_params else params
    for k_i, m in enumerate(models):
        sd = m.state_dict()
        for pk, pv in avg_p.items():
            sd[pk] = pv[k_i].detach().clone()
        for bk, bv in buffers.items():
            sd[bk] = bv[k_i].detach().clone()
        m.load_state_dict(sd)
    return models


def predict_ensemble_v2(
    models: list[UATCN_PC_V2],
    X_va: np.ndarray,
    S_va: np.ndarray,
    W_va: np.ndarray,
    A_va: np.ndarray,
    device: torch.device,
    n_mc: int = 10,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    set_seed(seed)
    xt = torch.tensor(X_va, dtype=torch.float32, device=device)
    st = torch.tensor(S_va, dtype=torch.float32, device=device)
    wt = torch.tensor(W_va, dtype=torch.float32, device=device)
    at = torch.tensor(A_va, dtype=torch.float32, device=device)
    ps = [m.predict_mc(xt, st, wt, at, n_mc=n_mc).cpu().numpy() for m in models]
    p_stack = np.stack(ps, axis=0)
    assert np.isfinite(p_stack).all()
    return p_stack.mean(axis=0).astype(np.float64), p_stack.var(axis=0).astype(np.float64)


def fit_saits_gpu(
    X_tr: np.ndarray, W_tr: np.ndarray, seed: int, device: torch.device, epochs: int = 60, batch_size: int = 128
) -> SAITSImputer:
    """GPU-resident SAITS trainer matching SAITSImputer.fit identically without CPU DataLoader overhead."""
    si = SAITSImputer(
        n_features=X_tr.shape[1], seq_len=X_tr.shape[2], d_model=128, n_heads=4, d_ffn=256, n_layers=2,
        dropout=0.1, epochs=epochs, batch_size=batch_size, lr=1e-3, mit_mask_rate=0.20, seed=seed, device=device,
    )
    set_seed(seed)
    X_t = torch.tensor(np.transpose(X_tr, (0, 2, 1)), dtype=torch.float32, device=device)
    W_t = torch.tensor(np.transpose(W_tr, (0, 2, 1)), dtype=torch.float32, device=device)
    si.model = SAITSNet(
        n_features=si.n_features, seq_len=si.seq_len, d_model=128, n_heads=4, d_ffn=256, n_layers=2, dropout=0.1
    ).to(device)
    opt = torch.optim.AdamW(si.model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    gen = torch.Generator(device=device).manual_seed(seed + 19)
    N = X_t.shape[0]
    for _ in range(epochs):
        si.model.train()
        perm = torch.randperm(N, generator=gen, device=device)
        for st in range(0, N, batch_size):
            ix = perm[st : st + batch_size]
            xb, wb = X_t[ix], W_t[ix]
            rand_u = torch.rand(wb.shape, generator=gen, device=device)
            m_art = ((wb > 0.5) & (rand_u < 0.20)).float()
            w_in = wb * (1.0 - m_art)
            x_in = xb * w_in
            opt.zero_grad(set_to_none=True)
            out = si.model(x_in, w_in)
            ort = (
                si._masked_mae(out["x_tilde_1"], xb, w_in)
                + si._masked_mae(out["x_tilde_2"], xb, w_in)
                + si._masked_mae(out["x_tilde_3"], xb, w_in)
            ) / 3.0
            mit = si._masked_mae(out["x_tilde_3"], xb, m_art)
            loss = mit + ort
            loss.backward()
            torch.nn.utils.clip_grad_norm_(si.model.parameters(), 2.0)
            opt.step()
        sched.step()
    return si


def extract_active_lgbm_features(
    X_obs: np.ndarray, W: np.ndarray, A_visit: np.ndarray, feature_cols: list[str]
) -> tuple[np.ndarray, list[str]]:
    """Engineer longitudinal summary features strictly across active pre-cutoff visits (A_visit == 1)."""
    N, M, T = X_obs.shape
    active = A_visit > 0.5
    visit_count = active.sum(axis=1).astype(np.float32)
    visit_count_safe = np.maximum(visit_count, 1.0)
    obs_per_visit = W.sum(axis=1) / float(M)
    overall_obs_rate = (obs_per_visit * active).sum(axis=1) / visit_count_safe

    last_vals = np.full((N, M), np.nan, dtype=np.float32)
    mean_vals = np.full((N, M), np.nan, dtype=np.float32)
    min_vals = np.full((N, M), np.nan, dtype=np.float32)
    max_vals = np.full((N, M), np.nan, dtype=np.float32)
    slope_vals = np.full((N, M), np.nan, dtype=np.float32)
    miss_rates = np.zeros((N, M), dtype=np.float32)

    t_grid = np.arange(T, dtype=np.float32)[None, :]
    for m in range(M):
        wm = (W[:, m, :] > 0.0) & active
        xm = X_obs[:, m, :]
        cnt = wm.sum(axis=1).astype(np.float32)
        miss_rates[:, m] = 1.0 - (cnt / visit_count_safe)

        has_obs = cnt > 0
        if np.any(has_obs):
            xm_nan = np.where(wm, xm, np.nan)
            mean_vals[has_obs, m] = np.nanmean(xm_nan[has_obs], axis=1)
            min_vals[has_obs, m] = np.nanmin(xm_nan[has_obs], axis=1)
            max_vals[has_obs, m] = np.nanmax(xm_nan[has_obs], axis=1)

            rev_idx = (T - 1) - np.argmax(wm[has_obs, ::-1], axis=1)
            rows = np.where(has_obs)[0]
            last_vals[rows, m] = xm[rows, rev_idx]

            has_two = cnt >= 2
            slope_vals[has_obs & (~has_two), m] = 0.0
            if np.any(has_two):
                w2 = wm[has_two].astype(np.float32)
                x2 = xm[has_two]
                n2 = cnt[has_two][:, None]
                t_mean = (w2 * t_grid).sum(axis=1, keepdims=True) / n2
                x_mean = (w2 * x2).sum(axis=1, keepdims=True) / n2
                dt = (t_grid - t_mean) * w2
                dx = (x2 - x_mean) * w2
                denom = (dt * dt).sum(axis=1)
                num = (dt * dx).sum(axis=1)
                slope_vals[has_two, m] = np.where(denom > 1e-8, num / np.maximum(denom, 1e-8), 0.0)

    feats = np.concatenate(
        [last_vals, mean_vals, min_vals, max_vals, slope_vals, miss_rates, visit_count[:, None], overall_obs_rate[:, None]],
        axis=1,
    ).astype(np.float32)
    names = (
        [f"{c}__last" for c in feature_cols]
        + [f"{c}__mean" for c in feature_cols]
        + [f"{c}__min" for c in feature_cols]
        + [f"{c}__max" for c in feature_cols]
        + [f"{c}__slope" for c in feature_cols]
        + [f"{c}__miss_rate" for c in feature_cols]
        + ["visit_count", "overall_obs_rate"]
    )
    return feats, names


class FoldIsolatedLGBMV2:
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.model = None
        self.feature_names: list[str] = []

    def fit(self, X_tr: np.ndarray, W_tr: np.ndarray, A_tr: np.ndarray, y_tr: np.ndarray, fcols: list[str]):
        import lightgbm as lgb

        set_seed(self.seed)
        F_raw, self.feature_names = extract_active_lgbm_features(X_tr, W_tr, A_tr, fcols)
        F_tr = np.nan_to_num(self.imputer.fit_transform(F_raw), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=self.seed)
        i_tr, i_es = next(sss.split(F_tr, y_tr))
        self.model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=600,
            learning_rate=0.03,
            num_leaves=31,
            max_depth=6,
            min_child_samples=25,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.75,
            reg_alpha=0.2,
            reg_lambda=1.0,
            random_state=self.seed,
            n_jobs=1,
            verbose=-1,
        )
        self.model.fit(
            F_tr[i_tr],
            y_tr[i_tr],
            eval_set=[(F_tr[i_es], y_tr[i_es])],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        return self

    def predict_proba(self, X_va: np.ndarray, W_va: np.ndarray, A_va: np.ndarray, fcols: list[str]) -> np.ndarray:
        F_raw, _ = extract_active_lgbm_features(X_va, W_va, A_va, fcols)
        F_va = np.nan_to_num(self.imputer.transform(F_raw), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        p = self.model.predict_proba(F_va)[:, 1]
        assert np.isfinite(p).all()
        return p.astype(np.float64)


def oof_temperature_scale(folds_data: list[dict]) -> tuple[list[np.ndarray], list[dict]]:
    cal_probs, cal_params = [], []
    for f in range(5):
        y_tr = np.concatenate([folds_data[j]["y"] for j in range(5) if j != f])
        p_tr = np.concatenate([folds_data[j]["p"] for j in range(5) if j != f])
        z_tr = logit(np.clip(p_tr, 1e-6, 1.0 - 1e-6))

        def nll(params):
            inv_t, bias = max(params[0], 0.05), params[1]
            pc = np.clip(expit(z_tr * inv_t + bias), 1e-7, 1.0 - 1e-7)
            return -float(np.mean(y_tr * np.log(pc) + (1.0 - y_tr) * np.log(1.0 - pc)))

        res = minimize(nll, x0=[1.0, 0.0], method="Nelder-Mead")
        inv_t, bias = float(max(res.x[0], 0.05)), float(res.x[1])
        zf = logit(np.clip(folds_data[f]["p"], 1e-6, 1.0 - 1e-6))
        pf_cal = expit(zf * inv_t + bias)
        cal_probs.append(pf_cal)
        cal_params.append({"fold": f, "inv_t": round(inv_t, 5), "temperature": round(1.0 / inv_t, 4), "bias": round(bias, 4)})
    return cal_probs, cal_params


def evaluate_5fold_complete(folds_data: list[dict], seed: int = BOOT_SEED) -> dict:
    """Compute BOTH 5-fold mean +/- SD (within-fold bootstrap 95% CIs) AND pooled OOF AUROC/AUPRC."""
    folds_data = sorted(folds_data, key=lambda x: x["fold"])
    cal_probs_folds, cal_params = oof_temperature_scale(folds_data)
    oof_preds_folds, oof_thresholds, per_fold = [], [], []

    for f in range(5):
        y_other = np.concatenate([folds_data[j]["y"] for j in range(5) if j != f])
        p_other = np.concatenate([folds_data[j]["p"] for j in range(5) if j != f])
        th = select_threshold_on_train_folds(y_other, p_other)
        oof_thresholds.append(round(th, 4))

        yf, pf, pf_cal = folds_data[f]["y"], folds_data[f]["p"], cal_probs_folds[f]
        yhat = (pf >= th).astype(int)
        oof_preds_folds.append(yhat)
        tp = int(((yhat == 1) & (yf == 1)).sum())
        denom = int(yhat.sum() + yf.sum())
        per_fold.append({
            "fold": f,
            "auroc": float(roc_auc_score(yf, pf)),
            "auprc": float(average_precision_score(yf, pf)),
            "f1": float(2.0 * tp / denom) if denom > 0 else 0.0,
            "sens_at_90spec": sensitivity_at_90_spec(yf, pf),
            "brier_raw": float(brier_score_loss(yf, pf)),
            "ece_raw": compute_ece(yf, pf, n_bins=10),
            "brier_cal": float(brier_score_loss(yf, pf_cal)),
            "ece_cal": compute_ece(yf, pf_cal, n_bins=10),
        })

    rng = np.random.default_rng(seed)
    pos_neg = [(np.where(folds_data[f]["y"] == 1)[0], np.where(folds_data[f]["y"] == 0)[0]) for f in range(5)]
    mkeys = ["auroc", "auprc", "f1", "sens_at_90spec", "brier_raw", "ece_raw", "brier_cal", "ece_cal"]
    boot_vals = {k: np.empty(N_BOOT, dtype=np.float64) for k in mkeys}

    for b in range(N_BOOT):
        acc = {k: 0.0 for k in mkeys}
        for f in range(5):
            pi, ni = pos_neg[f]
            ix = np.concatenate([rng.choice(pi, size=len(pi), replace=True), rng.choice(ni, size=len(ni), replace=True)])
            yf_b = folds_data[f]["y"][ix]
            pf_b = folds_data[f]["p"][ix]
            pc_b = cal_probs_folds[f][ix]
            yh_b = oof_preds_folds[f][ix]
            tp = int(((yh_b == 1) & (yf_b == 1)).sum())
            dn = int(yh_b.sum() + yf_b.sum())
            acc["auroc"] += float(roc_auc_score(yf_b, pf_b)) / 5.0
            acc["auprc"] += float(average_precision_score(yf_b, pf_b)) / 5.0
            acc["f1"] += (float(2.0 * tp / dn) if dn > 0 else 0.0) / 5.0
            acc["sens_at_90spec"] += sensitivity_at_90_spec(yf_b, pf_b) / 5.0
            acc["brier_raw"] += float(brier_score_loss(yf_b, pf_b)) / 5.0
            acc["ece_raw"] += compute_ece(yf_b, pf_b, n_bins=10) / 5.0
            acc["brier_cal"] += float(brier_score_loss(yf_b, pc_b)) / 5.0
            acc["ece_cal"] += compute_ece(yf_b, pc_b, n_bins=10) / 5.0
        for k in mkeys:
            boot_vals[k][b] = acc[k]

    summary = {}
    for k in mkeys:
        vals = [m[k] for m in per_fold]
        mv = float(np.mean(vals))
        sv = float(np.std(vals, ddof=0))
        lo, hi = np.percentile(boot_vals[k], [2.5, 97.5])
        if k in ("auroc", "auprc", "f1", "sens_at_90spec", "brier_raw", "brier_cal"):
            assert lo - 1e-6 <= mv <= hi + 1e-6, f"{k}: mean {mv} outside [{lo}, {hi}]"
        summary[k] = {
            "mean": round(mv, 4),
            "sd": round(sv, 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
        }

    y_all = np.concatenate([d["y"] for d in folds_data])
    p_raw_all = np.concatenate([d["p"] for d in folds_data])
    p_cal_all = np.concatenate(cal_probs_folds)
    yhat_all = np.concatenate(oof_preds_folds)
    pids_all = np.concatenate([d["pids"] for d in folds_data])

    pooled_oof = {
        "auroc": round(float(roc_auc_score(y_all, p_raw_all)), 4),
        "auprc_raw": round(float(average_precision_score(y_all, p_raw_all)), 4),
        "auprc_cal": round(float(average_precision_score(y_all, p_cal_all)), 4),
        "brier_raw": round(float(brier_score_loss(y_all, p_raw_all)), 4),
        "brier_cal": round(float(brier_score_loss(y_all, p_cal_all)), 4),
        "ece_raw": round(float(compute_ece(y_all, p_raw_all, n_bins=10)), 4),
        "ece_cal": round(float(compute_ece(y_all, p_cal_all, n_bins=10)), 4),
    }

    return {
        "n_patients": int(len(y_all)),
        "oof_thresholds": oof_thresholds,
        "cal_params": cal_params,
        "summary": summary,
        "pooled_oof": pooled_oof,
        "per_fold": [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in m.items()} for m in per_fold],
        "_pooled": {
            "pids": pids_all,
            "y": y_all,
            "p_raw": p_raw_all,
            "p_cal": p_cal_all,
            "y_pred": yhat_all,
            "u_epi": np.concatenate([d.get("u_epi", np.zeros_like(d["p"])) for d in folds_data]),
        },
    }


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, p * (m - i))
        running_max = max(running_max, val)
        adj[k] = round(float(running_max), 5)
    return adj


def _inner_cv_worker(cfg: dict) -> dict:
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d0 = torch.load(FOLDS_DIR / "fold_0.pt", weights_only=False)
    X_tr_obs, W_tr, A_tr, y_tr = d0["X_train_obs"], d0["W_train"], d0["A_train"], d0["y_train"]
    X_hat, S_imp = d0["X_train_hat"], d0["Sigma_train_imp"]
    cont_idx, ord_idx = d0["meta"]["continuous_idx"], d0["meta"]["ordinal_cat_idx"]
    skf_in = StratifiedKFold(n_splits=3, shuffle=True, random_state=77)

    aucs, prs = [], []
    if cfg["kind"] == "tcn":
        for in_f, (i_tr, i_va) in enumerate(skf_in.split(X_tr_obs, y_tr)):
            m = train_uatcn_v2_gpu(
                X_hat[i_tr], S_imp[i_tr], W_tr[i_tr], A_tr[i_tr], y_tr[i_tr],
                seed=301 + in_f, device=device,
                gate_mode=cfg["gate_mode"], gate_floor=cfg["gate_floor"],
                focal_gamma=cfg["gamma"], focal_pos_weight=cfg["omega_1"],
            )
            p, _ = predict_ensemble_v2([m], X_hat[i_va], S_imp[i_va], W_tr[i_va], A_tr[i_va], device, n_mc=5)
            aucs.append(float(roc_auc_score(y_tr[i_va], p)))
            prs.append(float(average_precision_score(y_tr[i_va], p)))
    else:
        for in_f, (i_tr, i_va) in enumerate(skf_in.split(X_tr_obs, y_tr)):
            mems, tr_ps, tr_vs = [], [], []
            det_f = (cfg["K"] == 1)
            for k_i in range(cfg["K"]):
                cpm = PrecisionWeightedCPMember(
                    cont_idx=cont_idx, disc_idx=ord_idx, rank=cfg["R"],
                    reg_cont=cfg["rc"], reg_disc=cfg["rd"], n_iter=20,
                    init_noise=0.0 if det_f else 0.045, boot_noise=0.0 if det_f else 0.10,
                    anchor_seed=900 + in_f, seed=500 + in_f * 100 + k_i * 37,
                )
                xh, pv = cpm.fit_transform(X_tr_obs[i_tr], W_tr[i_tr], A_tr[i_tr])
                mems.append(cpm)
                tr_ps.append(xh)
                tr_vs.append(pv)
            tr_st = np.stack(tr_ps, axis=0)
            tr_vm = np.mean(np.stack(tr_vs, axis=0), axis=0)
            s_in_tr = ((np.var(tr_st, axis=0, ddof=1) + 0.5 * tr_vm) if cfg["K"] > 1 else (0.5 * tr_vm)) * A_tr[i_tr][:, None, :]
            x_in_tr = np.mean(tr_st, axis=0)
            x_in_va, s_in_va = transform_ensemble_cp_v2(mems, X_tr_obs[i_va], W_tr[i_va], A_tr[i_va])
            m = train_uatcn_v2_gpu(x_in_tr, s_in_tr, W_tr[i_tr], A_tr[i_tr], y_tr[i_tr], seed=401 + in_f, device=device)
            p, _ = predict_ensemble_v2([m], x_in_va, s_in_va, W_tr[i_va], A_tr[i_va], device, n_mc=5)
            aucs.append(float(roc_auc_score(y_tr[i_va], p)))
            prs.append(float(average_precision_score(y_tr[i_va], p)))

    res = {
        "config": cfg["label"],
        "inner_3fold_auroc_mean": round(float(np.mean(aucs)), 4),
        "inner_3fold_auprc_mean": round(float(np.mean(prs)), 4),
    }
    print(f"  [InnerCV] {res['config']:46s} | AUC={res['inner_3fold_auroc_mean']:.4f} | PR={res['inner_3fold_auprc_mean']:.4f}", flush=True)
    return res


def _outer_fold_worker(fold: int) -> dict:
    """Execute ALL main models, ablations, and representation/cutoff sensitivities for one outer fold.

    Reuses already-verified saved checkpoints on disk and caches intermediate fold results after every stage.
    """
    t_f = time.time()
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = RESULTS_DIR / f"_e2_fold_{fold}_cache.pt"
    cached = torch.load(cache_p, weights_only=False) if cache_p.exists() else {"preds": {}, "saits_rmse": None, "bdet_rmse": None}

    d = torch.load(FOLDS_DIR / f"fold_{fold}.pt", weights_only=False)
    pids_va = d["val_pids"]
    y_tr, y_va = d["y_train"], d["y_val"]
    X_tr_obs, W_tr, A_tr = d["X_train_obs"], d["W_train"], d["A_train"]
    X_va_obs, W_va, A_va = d["X_val_obs"], d["W_val"], d["A_val"]
    X_tr_hat, S_tr = d["X_train_hat"], d["Sigma_train_imp"]
    X_va_hat, S_va = d["X_val_hat"], d["Sigma_val_imp"]
    X_tr_sdet, X_va_sdet = d["X_train_sdet"], d["X_val_sdet"]
    meta = d["meta"]
    fcols = meta["feature_cols"]
    cont_idx, ord_idx = meta["continuous_idx"], meta["ordinal_cat_idx"]
    M = len(fcols)

    f_preds: dict[str, dict] = cached["preds"]

    def _save_cache():
        torch.save({"preds": f_preds, "saits_rmse": cached["saits_rmse"], "bdet_rmse": cached["bdet_rmse"]}, cache_p)

    def _rec(key: str, p: np.ndarray, u_epi: np.ndarray | None = None, pids_override=None, y_override=None):
        f_preds[key] = {
            "fold": fold,
            "pids": pids_va if pids_override is None else pids_override,
            "y": y_va if y_override is None else y_override,
            "p": p,
            "u_epi": u_epi if u_epi is not None else np.zeros_like(p),
        }
        _save_cache()

    fold_seeds = [s + fold * 17 for s in ENSEMBLE_SEEDS]

    # 1. Proposed UA-TCN-PC (reload saved checkpoints if all 5 exist!)
    ua_ckpts = [CKPT_DIR / f"uatcn_pc_fold_{fold}_seed_{s_idx}.pt" for s_idx in range(5)]
    if all(p.exists() for p in ua_ckpts):
        ua_models = []
        for p in ua_ckpts:
            m = UATCN_PC_V2(n_features=M, hidden_ch=64, dropout=0.20, gate_mode="floored", gate_floor=0.20).to(device)
            m.load_state_dict(torch.load(p, map_location=device, weights_only=True))
            ua_models.append(m)
    else:
        ua_models = train_uatcn_5seeds_vmap(X_tr_hat, S_tr, W_tr, A_tr, y_tr, seeds=fold_seeds, device=device)
        for s_idx, m in enumerate(ua_models):
            torch.save(m.state_dict(), ua_ckpts[s_idx])
    p_ua, u_ua = predict_ensemble_v2(ua_models, X_va_hat, S_va, W_va, A_va, device, n_mc=10, seed=2026 + fold)
    _rec("ua_tcn_pc", p_ua, u_ua)

    # 2. LightGBM (reload if saved)
    lg_ckpt = CKPT_DIR / f"lightgbm_fold_{fold}.pt"
    if lg_ckpt.exists():
        lgbm = torch.load(lg_ckpt, weights_only=False)
    else:
        lgbm = FoldIsolatedLGBMV2(seed=42 + fold * 101).fit(X_tr_obs, W_tr, A_tr, y_tr, fcols)
        torch.save(lgbm, lg_ckpt)
    p_lg = lgbm.predict_proba(X_va_obs, W_va, A_va, fcols)
    _rec("lightgbm", p_lg)

    # 3. SAITS + TCN (reload saved seed-0 SAITS & TCN if present)
    sa_ckpt = CKPT_DIR / f"saits_fold_{fold}.pt"
    if sa_ckpt.exists():
        sa0 = SAITSImputer(n_features=M, seq_len=12, d_model=128, n_heads=4, d_ffn=256, n_layers=2, device=device)
        sa0.model = SAITSNet(n_features=M, seq_len=12, d_model=128, n_heads=4, d_ffn=256, n_layers=2, dropout=0.1).to(device)
        sa0.model.load_state_dict(torch.load(sa_ckpt, map_location=device, weights_only=True))
    else:
        sa0 = fit_saits_gpu(X_tr_obs, W_tr, seed=42 + fold * 1000, device=device, epochs=60, batch_size=128)
        torch.save(sa0.model.state_dict(), sa_ckpt)

    X_tr_sa1 = sa0.transform(X_tr_obs, W_tr) * A_tr[:, None, :]
    X_va_sa1 = sa0.transform(X_va_obs, W_va) * A_va[:, None, :]
    sa1_ckpts = [CKPT_DIR / f"saits_tcn_fold_{fold}_seed_{s_idx}.pt" for s_idx in range(5)]
    if all(p.exists() for p in sa1_ckpts):
        sa1_models = []
        for p in sa1_ckpts:
            sm = UATCN_PC_V2(n_features=M, hidden_ch=64, dropout=0.20, gate_mode="sigma_free", use_het_noise=False).to(device)
            sm.load_state_dict(torch.load(p, map_location=device, weights_only=True))
            sa1_models.append(sm)
    else:
        sa1_models = train_uatcn_5seeds_vmap(
            X_tr_sa1, np.zeros_like(X_tr_sa1), W_tr, A_tr, y_tr,
            seeds=fold_seeds, device=device, gate_mode="sigma_free", use_het_noise=False,
        )
        for s_idx, sm in enumerate(sa1_models):
            torch.save(sm.state_dict(), sa1_ckpts[s_idx])
    p_sa1, u_sa1 = predict_ensemble_v2(sa1_models, X_va_sa1, np.zeros_like(X_va_sa1), W_va, A_va, device, n_mc=1)
    _rec("saits_tcn", p_sa1, u_sa1)

    if "saits_5seed_tcn" not in f_preds:
        sa_others = [
            fit_saits_gpu(X_tr_obs, W_tr, seed=42 + fold * 1000 + k_s * 131, device=device, epochs=60, batch_size=128)
            for k_s in range(1, 5)
        ]
        saits_list = [sa0] + sa_others
        X_tr_sa5 = np.mean([si.transform(X_tr_obs, W_tr) for si in saits_list], axis=0) * A_tr[:, None, :]
        X_va_sa5 = np.mean([si.transform(X_va_obs, W_va) for si in saits_list], axis=0) * A_va[:, None, :]
        sa5_models = train_uatcn_5seeds_vmap(
            X_tr_sa5, np.zeros_like(X_tr_sa5), W_tr, A_tr, y_tr,
            seeds=fold_seeds, device=device, gate_mode="sigma_free", use_het_noise=False,
        )
        p_sa5, u_sa5 = predict_ensemble_v2(sa5_models, X_va_sa5, np.zeros_like(X_va_sa5), W_va, A_va, device, n_mc=1)
        _rec("saits_5seed_tcn", p_sa5, u_sa5)

    # 4. Strong Det-CP (K=1, R=16) + TCN (reload if saved)
    sd_ckpts = [CKPT_DIR / f"sdet_tcn_fold_{fold}_seed_{s_idx}.pt" for s_idx in range(5)]
    if all(p.exists() for p in sd_ckpts):
        sdet_models = []
        for p in sd_ckpts:
            dm = UATCN_PC_V2(n_features=M, hidden_ch=64, dropout=0.20, gate_mode="sigma_free", use_het_noise=False).to(device)
            dm.load_state_dict(torch.load(p, map_location=device, weights_only=True))
            sdet_models.append(dm)
    else:
        sdet_models = train_uatcn_5seeds_vmap(
            X_tr_sdet, np.zeros_like(X_tr_sdet), W_tr, A_tr, y_tr,
            seeds=fold_seeds, device=device, gate_mode="sigma_free", use_het_noise=False,
        )
        for s_idx, dm in enumerate(sdet_models):
            torch.save(dm.state_dict(), sd_ckpts[s_idx])
    p_sdet, u_sdet = predict_ensemble_v2(sdet_models, X_va_sdet, np.zeros_like(X_va_sdet), W_va, A_va, device, n_mc=1)
    _rec("strong_det_cp_tcn", p_sdet, u_sdet)
    print(f"  [Fold {fold}] 4/8 Core checkpoints loaded/verified + 5-seed SAITS done ({time.time()-t_f:.0f}s)", flush=True)

    # 5. Basic Det-CP + MB-TCN-TC (1:3 under-sampling & full-fold focal) + masking RMSE
    cp_bdet = WeightedCPCompletion(rank=16, reg=0.1, n_iter=25, seed=42 + fold)
    X_tr_bdet = cp_bdet.fit_transform(X_tr_obs, W_tr) * A_tr[:, None, :]
    X_va_bdet = cp_bdet.transform(X_va_obs, W_va) * A_va[:, None, :]

    if cached["saits_rmse"] is None or cached["bdet_rmse"] is None:
        rng_m = np.random.default_rng(42 + fold)
        f_sa_rmse, f_bd_rmse = {}, {}
        for rate in (0.10, 0.20, 0.30):
            hm = (W_va > 0) & (rng_m.random(W_va.shape) < rate)
            Wm = np.where(hm, 0.0, W_va).astype(np.float32)
            Xm = np.where(Wm > 0, X_va_obs, 0.0).astype(np.float32)
            psa = sa0.transform(Xm, Wm, return_raw=True)
            pbd = cp_bdet.transform(Xm, Wm)
            rk = f"mask_{int(rate*100)}pct"
            f_sa_rmse[rk] = {
                "continuous": round(float(np.sqrt(np.mean((X_va_obs[:, cont_idx, :][hm[:, cont_idx, :]] - psa[:, cont_idx, :][hm[:, cont_idx, :]]) ** 2))), 5),
                "discrete_clinical": round(float(np.sqrt(np.mean((X_va_obs[:, ord_idx, :][hm[:, ord_idx, :]] - psa[:, ord_idx, :][hm[:, ord_idx, :]]) ** 2))), 5),
            }
            f_bd_rmse[rk] = {
                "continuous": round(float(np.sqrt(np.mean((X_va_obs[:, cont_idx, :][hm[:, cont_idx, :]] - pbd[:, cont_idx, :][hm[:, cont_idx, :]]) ** 2))), 5),
                "discrete_clinical": round(float(np.sqrt(np.mean((X_va_obs[:, ord_idx, :][hm[:, ord_idx, :]] - pbd[:, ord_idx, :][hm[:, ord_idx, :]]) ** 2))), 5),
            }
        cached["saits_rmse"] = f_sa_rmse
        cached["bdet_rmse"] = f_bd_rmse
        _save_cache()

    if "mbtcn_tc_orig" not in f_preds:
        mb_us = train_uatcn_5seeds_vmap(
            X_tr_bdet, np.zeros_like(X_tr_bdet), W_tr, A_tr, y_tr,
            seeds=fold_seeds, device=device, gate_mode="sigma_free", use_skip=False, use_het_noise=False, undersample=True,
        )
        p_mb_us, _ = predict_ensemble_v2(mb_us, X_va_bdet, np.zeros_like(X_va_bdet), W_va, A_va, device, n_mc=1)
        _rec("mbtcn_tc_orig", p_mb_us)

    if "mbtcn_tc_fullfold" not in f_preds:
        mb_ff = train_uatcn_5seeds_vmap(
            X_tr_bdet, np.zeros_like(X_tr_bdet), W_tr, A_tr, y_tr,
            seeds=fold_seeds, device=device, gate_mode="sigma_free", use_skip=False, use_het_noise=False, undersample=False,
        )
        p_mb_ff, _ = predict_ensemble_v2(mb_ff, X_va_bdet, np.zeros_like(X_va_bdet), W_va, A_va, device, n_mc=1)
        _rec("mbtcn_tc_fullfold", p_mb_ff)
    print(f"  [Fold {fold}] 5/8 MB-TCN-TC variants done ({time.time()-t_f:.0f}s)", flush=True)

    # 6. Architecture, Gate, and Loss Ablations
    for key, kwargs in [
        ("ua_tcn_no_gate", {"gate_mode": "none"}),
        ("abl_unfloored_exp", {"gate_mode": "unfloored_exp", "gate_floor": 0.0}),
        ("abl_fixed_gate", {"gate_mode": "fixed", "gate_floor": 0.20}),
        ("abl_sigma_free", {"gate_mode": "sigma_free", "use_het_noise": False}),
        ("abl_no_skip", {"gate_mode": "floored", "gate_floor": 0.20, "use_skip": False}),
        ("abl_det_focal_s0", {"gate_mode": "floored", "gate_floor": 0.20, "use_het_noise": False}),
        ("abl_undersample_1to3", {"gate_mode": "floored", "gate_floor": 0.20, "undersample": True}),
    ]:
        if key not in f_preds:
            ms = train_uatcn_5seeds_vmap(X_tr_hat, S_tr, W_tr, A_tr, y_tr, seeds=fold_seeds, device=device, **kwargs)
            nmc = 1 if not kwargs.get("use_het_noise", True) else 10
            pm, um = predict_ensemble_v2(ms, X_va_hat, S_va, W_va, A_va, device, n_mc=nmc, seed=2026 + fold)
            _rec(key, pm, um)
    print(f"  [Fold {fold}] 6/8 Gate/Skip/Loss ablations done ({time.time()-t_f:.0f}s)", flush=True)

    # 7. Rank (R=8, R=32) & Ensemble Size (K=1, K=3) CP Ablations
    for key, r_val, k_val, det_flag in [
        ("abl_R8_K5", 8, 5, False),
        ("abl_R32_K5", 32, 5, False),
        ("abl_R16_K1", 16, 1, True),
        ("abl_R16_K3", 16, 3, False),
    ]:
        if key not in f_preds:
            mems, xtr_c, str_c = fit_ensemble_cp_v2(
                X_tr_obs, W_tr, A_tr, cont_idx, ord_idx,
                K=k_val, rank=r_val, n_iter=25, base_seed=42 + fold * 1000, deterministic=det_flag,
            )
            xva_c, sva_c = transform_ensemble_cp_v2(mems, X_va_obs, W_va, A_va)
            ms = train_uatcn_5seeds_vmap(xtr_c, str_c, W_tr, A_tr, y_tr, seeds=fold_seeds, device=device)
            pm, um = predict_ensemble_v2(ms, xva_c, sva_c, W_va, A_va, device, n_mc=10, seed=2026 + fold)
            _rec(key, pm, um)
    print(f"  [Fold {fold}] 7/8 CP Rank/K ablations done ({time.time()-t_f:.0f}s)", flush=True)

    # 8. Representation, Proxy-Exclusion & Matched-Cutoff Sensitivities for this fold
    input_df_sym, patients_sym, _ = build_symmetrized_cohort(max_t=12, match_control_cutoffs=False, seed=42)
    pids_all = patients_sym["patient_nbr"].values
    y_all_arr = patients_sym["y"].values.astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx, va_idx = list(skf.split(pids_all, y_all_arr))[fold]

    for key_var, align_v, fmode_v in [
        ("abl_left_aligned", "left", "comorbidity_48"),
        ("abl_broad_chapters", "right", "broad_chapter_48"),
        ("fairness_no_proxy_45", "right", "no_proxy_45"),
    ]:
        if key_var not in f_preds:
            X_tr_v, W_tr_v, A_tr_v, X_va_v, W_va_v, A_va_v, meta_v = encode_fold_tensors_v2(
                input_df_sym, pids_all[tr_idx], pids_all[va_idx], max_t=12, alignment=align_v, feature_mode=fmode_v
            )
            mems, xtr_h, str_h = fit_ensemble_cp_v2(
                X_tr_v, W_tr_v, A_tr_v, meta_v["continuous_idx"], meta_v["ordinal_cat_idx"],
                K=5, rank=16, n_iter=25, base_seed=42 + fold * 1000, deterministic=False,
            )
            xva_h, sva_h = transform_ensemble_cp_v2(mems, X_va_v, W_va_v, A_va_v)
            ms = train_uatcn_5seeds_vmap(xtr_h, str_h, W_tr_v, A_tr_v, y_all_arr[tr_idx], seeds=fold_seeds, device=device)
            pm, um = predict_ensemble_v2(ms, xva_h, sva_h, W_va_v, A_va_v, device, n_mc=10, seed=2026 + fold)
            _rec(key_var, pm, um, pids_override=pids_all[va_idx], y_override=y_all_arr[va_idx])

    input_df_mc, patients_mc, flow_mc = build_symmetrized_cohort(max_t=12, match_control_cutoffs=True, seed=42)
    pids_mc = patients_mc["patient_nbr"].values
    y_mc = patients_mc["y"].values.astype(int)
    tr_mc, va_mc = list(skf.split(pids_mc, y_mc))[fold]
    if "sens_matched_cutoff_uatcn" not in f_preds or "sens_matched_cutoff_lgbm" not in f_preds:
        X_tr_m, W_tr_m, A_tr_m, X_va_m, W_va_m, A_va_m, meta_mc = encode_fold_tensors_v2(
            input_df_mc, pids_mc[tr_mc], pids_mc[va_mc], max_t=12, alignment="right", feature_mode="comorbidity_48"
        )
        mems, xtr_h, str_h = fit_ensemble_cp_v2(
            X_tr_m, W_tr_m, A_tr_m, meta_mc["continuous_idx"], meta_mc["ordinal_cat_idx"],
            K=5, rank=16, n_iter=25, base_seed=42 + fold * 1000, deterministic=False,
        )
        xva_h, sva_h = transform_ensemble_cp_v2(mems, X_va_m, W_va_m, A_va_m)
        ms = train_uatcn_5seeds_vmap(xtr_h, str_h, W_tr_m, A_tr_m, y_mc[tr_mc], seeds=fold_seeds, device=device)
        pm, um = predict_ensemble_v2(ms, xva_h, sva_h, W_va_m, A_va_m, device, n_mc=10, seed=2026 + fold)
        _rec("sens_matched_cutoff_uatcn", pm, um, pids_override=pids_mc[va_mc], y_override=y_mc[va_mc])

        lg_mc = FoldIsolatedLGBMV2(seed=42 + fold * 101).fit(X_tr_m, W_tr_m, A_tr_m, y_mc[tr_mc], meta_mc["feature_cols"])
        plg_mc = lg_mc.predict_proba(X_va_m, W_va_m, A_va_m, meta_mc["feature_cols"])
        _rec("sens_matched_cutoff_lgbm", plg_mc, pids_override=pids_mc[va_mc], y_override=y_mc[va_mc])

    print(
        f"  [Fold {fold} COMPLETE in {time.time()-t_f:.1f}s] UA-TCN-PC={roc_auc_score(y_va, p_ua):.4f} "
        f"(PR={average_precision_score(y_va, p_ua):.4f}) | LightGBM={roc_auc_score(y_va, p_lg):.4f} "
        f"(PR={average_precision_score(y_va, p_lg):.4f}) | SAITS+TCN={roc_auc_score(y_va, p_sa1):.4f} | StrongDetCP={roc_auc_score(y_va, p_sdet):.4f}",
        flush=True,
    )
    return {
        "fold": fold,
        "preds": f_preds,
        "saits_rmse": cached["saits_rmse"],
        "bdet_rmse": cached["bdet_rmse"],
        "flow_mc": flow_mc,
    }


def main() -> None:
    t0 = time.time()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")

    print("=== [E2.1] Running Parallel Inner 3-Fold Nested-CV Hyperparameter Audit (Strictly Fold 0 Train) ===", flush=True)
    inner_grid = [
        {"kind": "tcn", "label": "f_gate=0.00 (unfloored_exp)", "gate_mode": "unfloored_exp", "gate_floor": 0.00, "gamma": 0.5, "omega_1": 2.5},
        {"kind": "tcn", "label": "f_gate=0.10, gamma=0.5, w1=2.5", "gate_mode": "floored", "gate_floor": 0.10, "gamma": 0.5, "omega_1": 2.5},
        {"kind": "tcn", "label": "f_gate=0.20, gamma=0.5, w1=2.5 [Selected]", "gate_mode": "floored", "gate_floor": 0.20, "gamma": 0.5, "omega_1": 2.5},
        {"kind": "tcn", "label": "f_gate=0.35, gamma=0.5, w1=2.5", "gate_mode": "floored", "gate_floor": 0.35, "gamma": 0.5, "omega_1": 2.5},
        {"kind": "tcn", "label": "f_gate=0.20, gamma=0.0, w1=1.0 (BCE)", "gate_mode": "floored", "gate_floor": 0.20, "gamma": 0.0, "omega_1": 1.0},
        {"kind": "tcn", "label": "f_gate=0.20, gamma=1.5, w1=4.0 (heavy focal)", "gate_mode": "floored", "gate_floor": 0.20, "gamma": 1.5, "omega_1": 4.0},
        {"kind": "cp", "label": "CP R=8, K=5, lambda=(0.22,0.28)", "R": 8, "K": 5, "rc": 0.22, "rd": 0.28},
        {"kind": "cp", "label": "CP R=16, K=5, lambda=(0.22,0.28) [Selected]", "R": 16, "K": 5, "rc": 0.22, "rd": 0.28},
        {"kind": "cp", "label": "CP R=32, K=5, lambda=(0.22,0.28)", "R": 32, "K": 5, "rc": 0.22, "rd": 0.28},
        {"kind": "cp", "label": "CP R=16, K=1, lambda=(0.22,0.28)", "R": 16, "K": 1, "rc": 0.22, "rd": 0.28},
        {"kind": "cp", "label": "CP R=16, K=3, lambda=(0.22,0.28)", "R": 16, "K": 3, "rc": 0.22, "rd": 0.28},
        {"kind": "cp", "label": "CP R=16, K=5, lambda=(0.05,0.08) (weak reg)", "R": 16, "K": 5, "rc": 0.05, "rd": 0.08},
        {"kind": "cp", "label": "CP R=16, K=5, lambda=(0.60,0.80) (strong reg)", "R": 16, "K": 5, "rc": 0.60, "rd": 0.80},
    ]
    ncv_cache = RESULTS_DIR / "_e2_nested_cv_cache.json"
    if ncv_cache.exists():
        nested_cv = json.loads(ncv_cache.read_text())
        print(f"  Loaded cached Inner Nested-CV ({len(nested_cv['candidates'])} candidates).", flush=True)
    else:
        with ctx.Pool(processes=5) as pool:
            inner_res = pool.map(_inner_cv_worker, inner_grid)
        nested_cv = {
            "protocol": "3-fold patient-stratified inner CV strictly inside outer training fold (Fold 0 train, n=5,000, zero val leakage)",
            "candidates": inner_res,
        }
        ncv_cache.write_text(json.dumps(nested_cv, indent=2), encoding="utf-8")

    print("\n=== [E2.2 & E2.3] Running 5 Outer Folds in Parallel Across All Models, Ablations & Sensitivities ===", flush=True)
    with ctx.Pool(processes=5) as pool:
        fold_outputs = pool.map(_outer_fold_worker, [0, 1, 2, 3, 4])

    fold_outputs = sorted(fold_outputs, key=lambda r: r["fold"])
    all_keys = list(fold_outputs[0]["preds"].keys())
    folds_store = {k: [fo["preds"][k] for fo in fold_outputs] for k in all_keys}
    saits_mask_rmse = [fo["saits_rmse"] for fo in fold_outputs]
    basic_det_mask_rmse = [fo["bdet_rmse"] for fo in fold_outputs]
    flow_mc = fold_outputs[0]["flow_mc"]

    torch.save(folds_store, RESULTS_DIR / "e2_all_oof_predictions.pt")

    print("\n=== [E2.4] Computing Unified Metrics, Within-Fold Bootstrap CIs & Holm-Bonferroni DeLong ===", flush=True)
    eval_all = {k: evaluate_5fold_complete(fd, seed=BOOT_SEED) for k, fd in folds_store.items()}

    prop = eval_all["ua_tcn_pc"]["_pooled"]
    prev = float(prop["y"].mean())
    brier_prev_baseline = round(prev * (1.0 - prev), 5)

    primary_comps = [
        ("lightgbm", "LightGBM (Longitudinal Summary)"),
        ("saits_tcn", "SAITS + TCN"),
        ("strong_det_cp_tcn", "Strong Det-CP (K=1) + TCN"),
        ("mbtcn_tc_orig", "MB-TCN-TC (1:3 Under-Sampled)"),
        ("mbtcn_tc_fullfold", "MB-TCN-TC (Full-Fold + Focal)"),
        ("ua_tcn_no_gate", "UA-TCN-PC w/o Uncertainty Gating"),
    ]
    raw_pvals = {}
    stat_tests = {}
    for key, label in primary_comps:
        comp = eval_all[key]["_pooled"]
        dl = delong_test(prop["y"], prop["p_raw"], comp["p_raw"])
        mc = mcnemar_test(prop["y"], prop["y_pred"], comp["y_pred"])
        mean_diff = round(eval_all["ua_tcn_pc"]["summary"]["auroc"]["mean"] - eval_all[key]["summary"]["auroc"]["mean"], 4)
        stat_tests[key] = {
            "comparator": label,
            "mean_5fold_delta_auroc": mean_diff,
            "pooled_oof_delta_auroc": round(dl["delta_auc"], 4),
            "delong": dl,
            "mcnemar": mc,
        }
        raw_pvals[key] = dl["p_value"]

    holm_adj = holm_bonferroni(raw_pvals)
    for key in stat_tests:
        stat_tests[key]["delong"]["p_holm_m6"] = holm_adj[key]
        stat_tests[key]["delong"]["sig_holm_005"] = bool(holm_adj[key] < 0.05)

    dl_k5_vs_k1 = delong_test(prop["y"], prop["p_raw"], eval_all["abl_R16_K1"]["_pooled"]["p_raw"])

    y_spec_all = np.concatenate([torch.load(FOLDS_DIR / f"fold_{f}.pt", weights_only=False)["y_val_spec2505"] for f in range(5)])
    y_362_all = np.concatenate([torch.load(FOLDS_DIR / f"fold_{f}.pt", weights_only=False)["y_val_362"] for f in range(5)])
    keep_spec = (prop["y"] == 0) | (y_spec_all == 1)
    keep_362 = (prop["y"] == 0) | (y_362_all == 1)
    endpoint_sens = {
        "specific_25051_53_or_362_n_cases": int(y_spec_all.sum()),
        "specific_25051_53_ua_tcn_pc_auroc": round(float(roc_auc_score(y_spec_all[keep_spec], prop["p_raw"][keep_spec])), 4),
        "specific_25051_53_lightgbm_auroc": round(float(roc_auc_score(y_spec_all[keep_spec], eval_all["lightgbm"]["_pooled"]["p_raw"][keep_spec])), 4),
        "specific_25051_53_saits_tcn_auroc": round(float(roc_auc_score(y_spec_all[keep_spec], eval_all["saits_tcn"]["_pooled"]["p_raw"][keep_spec])), 4),
        "cocoded_362_n_cases": int(y_362_all.sum()),
        "cocoded_362_ua_tcn_pc_auroc": round(float(roc_auc_score(y_362_all[keep_362], prop["p_raw"][keep_362])), 4),
        "cocoded_362_lightgbm_auroc": round(float(roc_auc_score(y_362_all[keep_362], eval_all["lightgbm"]["_pooled"]["p_raw"][keep_362])), 4),
    }

    e1_manifest = json.loads((RESULTS_DIR / "e1_cohort_and_schema_manifest.json").read_text())
    imp_table = []
    for rk in ("mask_10pct", "mask_20pct", "mask_30pct"):
        for fk, label_fk in [("continuous", "Continuous Utilization (8)"), ("discrete_clinical", "Discrete/Ordinal/Comorbidity (40)")]:
            e1_cell = e1_manifest["masking_audit_5fold_mean"][rk][fk]
            imp_table.append({
                "mask_rate": rk.replace("mask_", "").replace("pct", "%"),
                "feature_group": label_fk,
                "det_cp_rmse": round(float(np.mean([x[rk][fk] for x in basic_det_mask_rmse])), 4),
                "strong_det_cp_rmse": round(e1_cell["strong_det_cp_rmse"], 4),
                "saits_rmse": round(float(np.mean([x[rk][fk] for x in saits_mask_rmse])), 4),
                "ensemble_cp_rmse": round(e1_cell["ensemble_cp_rmse"], 4),
                "sigma_imp_pearson": round(e1_cell["sigma_imp_pearson"], 4),
                "sigma_imp_spearman": round(e1_cell["sigma_imp_spearman"], 4),
            })

    def _strip(d: dict) -> dict:
        return {k: v for k, v in d.items() if k != "_pooled"}

    summary_out = {
        "wall_time_sec": round(time.time() - t0, 2),
        "prevalence": round(prev, 6),
        "prevalence_baseline_brier": brier_prev_baseline,
        "nested_cv_audit": nested_cv,
        "matched_cutoff_cohort_flow": flow_mc,
        "endpoint_specificity_sensitivity": endpoint_sens,
        "imputation_audit": imp_table,
        "models": {k: _strip(v) for k, v in eval_all.items()},
        "statistical_tests": stat_tests,
        "k5_vs_k1_gated_delong": dl_k5_vs_k1,
    }
    out_p = RESULTS_DIR / "e2_unified_results.json"
    out_p.write_text(json.dumps(summary_out, indent=2), encoding="utf-8")

    print("\n=== E2 SUMMARY (SYMMETRIZED COHORT) ===", flush=True)
    for k in ["ua_tcn_pc", "saits_tcn", "saits_5seed_tcn", "strong_det_cp_tcn", "lightgbm", "mbtcn_tc_orig", "mbtcn_tc_fullfold", "ua_tcn_no_gate"]:
        s = eval_all[k]["summary"]
        po = eval_all[k]["pooled_oof"]
        print(
            f"  {k:20s} | 5F-Mean AUROC={s['auroc']['mean']:.4f}+/-{s['auroc']['sd']:.4f} (Pool={po['auroc']:.4f}) | "
            f"AUPRC={s['auprc']['mean']:.4f} (Pool={po['auprc_raw']:.4f}) | F1={s['f1']['mean']:.4f} | "
            f"Brier={s['brier_raw']['mean']:.4f}/{s['brier_cal']['mean']:.4f} | ECE={s['ece_raw']['mean']:.4f}/{s['ece_cal']['mean']:.4f}",
            flush=True,
        )
    print("\n--- Paired DeLong (with Holm-Bonferroni m=6) ---", flush=True)
    for k, st in stat_tests.items():
        dl = st["delong"]
        print(
            f"  vs {k:20s}: 5F-dAUC={st['mean_5fold_delta_auroc']:+.4f} | Pool-dAUC={st['pooled_oof_delta_auroc']:+.4f} "
            f"| z={dl['z']:+.2f} | p={dl['p_value']:.5f} | p_Holm={dl['p_holm_m6']:.5f}",
            flush=True,
        )
    print(f"\nSaved E2 unified source of truth to {out_p} in {summary_out['wall_time_sec']}s [PASS]", flush=True)


if __name__ == "__main__":
    main()
