"""Generate publication Figures 1-5 (300 DPI PDF & PNG, Okabe-Ito colorblind-safe palette)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_ua_tcn_pc")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import torch
from sklearn.metrics import precision_recall_curve, roc_curve

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from e1_pipeline import FOLDS_DIR, OUTPUT_DIR, RESULTS_DIR, fit_ensemble_cp_v2, transform_ensemble_cp_v2  # noqa: E402
from e2_benchmarks import oof_temperature_scale  # noqa: E402

FIG_DIR = OUTPUT_DIR / "figures"

OI = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "purple": "#CC79A7",
    "skyblue": "#56B4E9",
    "black": "#222222",
    "gray": "#777777",
    "light_blue": "#E6F2FA",
    "light_green": "#E6F5F0",
    "light_orange": "#FDF3E1",
    "light_purple": "#F9ECF3",
    "light_gray": "#F4F5F7",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "legend.fontsize": 7.8,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def save_and_copy(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    JBI_LATEX_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out_p = FIG_DIR / f"{stem}.{ext}"
        fig.savefig(out_p, dpi=300, bbox_inches="tight")
        shutil.copy2(out_p, JBI_LATEX_DIR / f"{stem}.{ext}")
    plt.close(fig)
    print(f"  Saved & synced {stem}.{{pdf,png}} -> {JBI_LATEX_DIR}")


def make_fig1_architecture(e1_data: dict) -> None:
    n_pat = e1_data["cohort_flow"]["final_symmetrized_patients"]
    fig, ax = plt.subplots(figsize=(13.8, 5.0))
    ax.set_xlim(0, 114)
    ax.set_ylim(0, 44.5)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color="#111111"):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.5,rounding_size=1.3",
            facecolor=fc, edgecolor=ec, linewidth=1.6,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 1.7, title, ha="center", va="top",
                fontsize=7.9, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + (h - 3.0) / 2, body, ha="center", va="center",
                fontsize=6.55, color="#222222", linespacing=1.32)

    def arrow(x1, y1, x2, y2, color="#333333", style="-|>", rad=0.0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle=style, mutation_scale=12,
            linewidth=1.5, color=color,
            connectionstyle=f"arc3,rad={rad}",
        )
        ax.add_patch(arr)

    ax.text(
        57, 42.3,
        "UA-TCN-PC: Uncertainty-Aware Probabilistic CP Completion & Masked Dilated TCN for Inpatient DR Ascertainment Triage",
        ha="center", va="center", fontsize=10.4, fontweight="bold", color=OI["black"],
    )

    box(0.8, 12.8, 19.0, 19.8,
        "1. Symmetrized 3-Way EHR",
        f"UCI 130-US (N = {n_pat:,}; T_in >= 2)\nRight-aligned pre-cutoff visits\nZero DR / readmitted leakage\nX_obs, W in R^(48 x 12), A_visit\n(8 cont + 6 comorb + 34 ord/cat)",
        OI["light_gray"], OI["black"])

    box(22.2, 12.8, 19.4, 19.8,
        "2. Ensemble CP (K=5, R=16)",
        "Precision-Weighted Ridge ALS\nWeights: w_tilde^2 / sigma_m^2\nEB ultra-sparse variance floor\nMasked padding: A_visit = 0 -> 0\nOut: X_hat, Sigma_imp",
        OI["light_blue"], OI["blue"], OI["blue"])

    box(44.2, 23.0, 25.0, 15.2,
        "3a. Positive-Floor Gate",
        "S_tilde = (1 - W)*clamp(Sigma_imp, 0, 25)\nG_imp = f_gate + (1-f_gate)*sig(w_g*S_tilde+b_g)\nf_gate = 0.20; G = (W + (1-W)*G_imp)*A_visit\nIn: [X_hat*G || G || log(1+S_tilde) || o || r]",
        OI["light_orange"], OI["vermillion"], OI["vermillion"])

    box(44.2, 5.8, 25.0, 12.4,
        "3b. Masked Tensor Skip",
        "1x1 Conv + GroupNorm(4)\nIn: [X_hat || W || o || r] * A_visit\nPost-GroupNorm A_visit masking\non padded slots (t <= T_max - T_i)",
        OI["light_green"], OI["green"], OI["green"])

    box(71.8, 12.8, 18.8, 19.8,
        "4. Masked Dilated TCN",
        "2x Multi-Branch Blocks (C_h=64)\nDilations d in {1, 2, 4} (pad=d)\nPost-op & GroupNorm A_visit mask\nH = (TCN(x) + H_skip)*A_visit\nMasked Softmax Attn (-inf pad)",
        OI["light_blue"], OI["blue"], OI["blue"])

    box(93.0, 12.8, 19.8, 19.8,
        "5. Calibrated Risk & u_epi",
        "Logit + Reg. Log-Var Head\nFocal Loss (g=0.5, w1=2.5)\nCosine + SWA (M_ens=5 Seeds)\nNon-test OOF Scaling -> p_cal\nTCN-Seed Disagreement u_epi",
        OI["light_purple"], OI["purple"], OI["purple"])

    arrow(20.2, 22.7, 21.8, 22.7, OI["black"])
    arrow(42.0, 25.8, 43.8, 30.4, OI["vermillion"], rad=-0.08)
    arrow(42.0, 19.6, 43.8, 12.0, OI["green"], rad=0.08)
    arrow(69.6, 30.4, 71.4, 25.8, OI["vermillion"], rad=-0.08)
    arrow(69.6, 12.0, 71.4, 19.6, OI["green"], rad=0.08)
    arrow(91.0, 22.7, 92.6, 22.7, OI["purple"])

    ax.text(
        57, 1.9,
        "5-fold isolation: scalers, CP factors (B, C), EB floors, and TCN weights fit on training folds; post-hoc logit calibration fit on pooled non-test OOF predictions {j != f}.",
        ha="center", va="center", fontsize=7.8, style="italic", color=OI["gray"],
    )
    save_and_copy(fig, "fig1_architecture")


def make_fig2_roc_pr(oof_store: dict, e2_data: dict) -> None:
    specs = [
        ("ua_tcn_pc", "UA-TCN-PC (Proposed)", OI["blue"], "-", 2.3),
        ("lightgbm", "LightGBM (Longitudinal)", OI["orange"], "-.", 1.85),
        ("strong_det_cp_tcn", "Strong Det-CP (K=1) + TCN", OI["green"], "--", 1.75),
        ("saits_tcn", "SAITS + TCN", OI["vermillion"], "-", 1.75),
        ("mbtcn_tc_fullfold", "MB-TCN-TC (Full-Fold + Focal)", OI["skyblue"], "--", 1.45),
        ("mbtcn_tc_orig", "MB-TCN-TC (Wang et al., 2024)", OI["purple"], ":", 1.65),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.4))
    n_pat = e2_data["models"]["ua_tcn_pc"]["n_patients"]
    prev = e2_data["prevalence"]

    for key, label, color, ls, lw in specs:
        fd = oof_store[key]
        y_all = np.concatenate([d["y"] for d in fd])
        p_raw = np.concatenate([d["p"] for d in fd])
        s = e2_data["models"][key]["summary"]
        fpr, tpr, _ = roc_curve(y_all, p_raw)
        prec, rec, _ = precision_recall_curve(y_all, p_raw)

        ax1.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw,
                 label=f"{label} ({s['auroc']['mean']:.4f} ± {s['auroc']['sd']:.4f})")
        ax2.plot(rec, prec, color=color, linestyle=ls, linewidth=lw,
                 label=f"{label} ({s['auprc']['mean']:.4f} ± {s['auprc']['sd']:.4f})")

    ax1.plot([0, 1], [0, 1], color=OI["gray"], linestyle=":", linewidth=1.0)
    ax1.set_xlabel("False Positive Rate (1 - Specificity)")
    ax1.set_ylabel("True Positive Rate (Sensitivity)")
    ax1.set_title(f"(A) 5-Fold Out-of-Fold ROC Curves (N = {n_pat:,}, T_in >= 2)")
    ax1.set_xlim(-0.01, 1.01)
    ax1.set_ylim(-0.01, 1.01)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.3)

    ax2.axhline(prev, color=OI["gray"], linestyle=":", linewidth=1.0, label=f"Prevalence ({prev:.4f})")
    ax2.set_xlabel("Recall (Sensitivity)")
    ax2.set_ylabel("Precision (PPV)")
    ax2.set_title("(B) 5-Fold Out-of-Fold Precision-Recall Curves")
    ax2.set_xlim(-0.01, 1.01)
    ax2.set_ylim(-0.003, 0.25)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.2)

    fig.tight_layout()
    save_and_copy(fig, "fig2_roc_pr_curves")


def _quantile_reliability(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 8):
    edges = np.unique(np.quantile(y_prob, np.linspace(0.0, 1.0, n_bins + 1)))
    xs, ys, ses = [], [], []
    for i in range(len(edges) - 1):
        m = (y_prob >= edges[i]) & (y_prob < edges[i + 1] if i < len(edges) - 2 else y_prob <= edges[i + 1])
        cnt = int(m.sum())
        if cnt >= 10:
            p_mean = float(y_prob[m].mean())
            y_mean = float(y_true[m].mean())
            se = float(np.sqrt(max(y_mean * (1.0 - y_mean), 1e-6) / cnt))
            xs.append(p_mean)
            ys.append(y_mean)
            ses.append(se)
    return np.asarray(xs), np.asarray(ys), np.asarray(ses)


def make_fig3_calibration_and_sigma(oof_store: dict, e1_data: dict, e2_data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.35))

    y_ua = np.concatenate([d["y"] for d in oof_store["ua_tcn_pc"]])
    p_ua_raw = np.concatenate([d["p"] for d in oof_store["ua_tcn_pc"]])
    p_ua_cal = np.concatenate(oof_temperature_scale(oof_store["ua_tcn_pc"])[0])
    p_sa_cal = np.concatenate(oof_temperature_scale(oof_store["saits_tcn"])[0])
    p_lg_cal = np.concatenate(oof_temperature_scale(oof_store["lightgbm"])[0])

    s_ua = e2_data["models"]["ua_tcn_pc"]["summary"]
    s_sa = e2_data["models"]["saits_tcn"]["summary"]
    s_lg = e2_data["models"]["lightgbm"]["summary"]

    for p_t, lbl, col, mk, ls in [
        (p_ua_raw, f"UA-TCN-PC Raw (10-bin ECE={s_ua['ece_raw']['mean']:.4f})", OI["skyblue"], "s", "--"),
        (p_ua_cal, f"UA-TCN-PC OOF Cal. (10-bin ECE={s_ua['ece_cal']['mean']:.4f})", OI["blue"], "o", "-"),
        (p_sa_cal, f"SAITS+TCN OOF Cal. (10-bin ECE={s_sa['ece_cal']['mean']:.4f})", OI["vermillion"], "^", "-"),
        (p_lg_cal, f"LightGBM OOF Cal. (10-bin ECE={s_lg['ece_cal']['mean']:.4f})", OI["orange"], "d", "-."),
    ]:
        xs, ys, ses = _quantile_reliability(y_ua, p_t, n_bins=8)
        ax1.errorbar(xs, ys, yerr=ses, marker=mk, linestyle=ls, color=col, linewidth=1.7,
                     markersize=5, capsize=2.5, label=lbl)

    max_v = max(0.18, float(np.quantile(p_ua_raw, 0.96)) * 1.15)
    max_v = min(max_v, 0.28)
    ax1.plot([0, max_v], [0, max_v], color=OI["black"], linestyle=":", linewidth=1.1, label="Perfect Calibration")
    ax1.set_xlim(-0.005, max_v)
    ax1.set_ylim(-0.005, max_v)
    ax1.set_xlabel("Mean Predicted Inpatient DR Probability")
    ax1.set_ylabel("Observed Inpatient DR Frequency")
    ax1.set_title("(A) Quantile Reliability Diagram (Raw vs. OOF Scaled)")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.2)

    # Pool 20%-mask holdout predictions & Sigma_imp across all 5 folds for clean error-calibration curve
    sigs_c, sqes_c, sigs_d, sqes_d = [], [], [], []
    for fold in range(5):
        d = torch.load(FOLDS_DIR / f"fold_{fold}.pt", weights_only=False)
        X_tr, W_tr, A_tr = d["X_train_obs"], d["W_train"], d["A_train"]
        X_va, W_va, A_va = d["X_val_obs"], d["W_val"], d["A_val"]
        c_idx, o_idx = d["meta"]["continuous_idx"], d["meta"]["ordinal_cat_idx"]
        mems, _, _ = fit_ensemble_cp_v2(
            X_tr, W_tr, A_tr, c_idx, o_idx, K=5, rank=16, n_iter=25, base_seed=42 + fold * 1000, deterministic=False
        )
        rng = np.random.default_rng(42 + fold)
        hm = (W_va > 0) & (rng.random(W_va.shape) < 0.20)
        Wm = np.where(hm, 0.0, W_va).astype(np.float32)
        Xm = np.where(Wm > 0, X_va, 0.0).astype(np.float32)
        pe, se = transform_ensemble_cp_v2(mems, Xm, Wm, A_va)

        mc = hm[:, c_idx, :]
        sigs_c.append(se[:, c_idx, :][mc])
        sqes_c.append((X_va[:, c_idx, :][mc] - pe[:, c_idx, :][mc]) ** 2)

        md = hm[:, o_idx, :]
        sigs_d.append(se[:, o_idx, :][md])
        sqes_d.append((X_va[:, o_idx, :][md] - pe[:, o_idx, :][md]) ** 2)

    ma20 = e1_data["masking_audit_5fold_mean"]["mask_20pct"]
    for fkey, sig_arr, sqe_arr, col, mk, lbl_base in [
        ("continuous", np.concatenate(sigs_c), np.concatenate(sqes_c), OI["blue"], "o", "Continuous (8)"),
        ("discrete_clinical", np.concatenate(sigs_d), np.concatenate(sqes_d), OI["green"], "s", "Discrete/Comorb. (40)"),
    ]:
        qs = np.unique(np.quantile(sig_arr, np.linspace(0.0, 1.0, 11)))
        bx, by, bse = [], [], []
        for i in range(len(qs) - 1):
            bm = (sig_arr >= qs[i]) & (sig_arr < qs[i + 1] if i < len(qs) - 2 else sig_arr <= qs[i + 1])
            if bm.sum() >= 25:
                bx.append(float(np.mean(sig_arr[bm])))
                by.append(float(np.mean(sqe_arr[bm])))
                bse.append(float(np.std(sqe_arr[bm]) / np.sqrt(bm.sum())))
        r_p = ma20[fkey]["sigma_imp_pearson"]
        r_s = ma20[fkey]["sigma_imp_spearman"]
        # use explicit mathtext $\rho$ so PDF font renders Greek rho cleanly!
        ax2.errorbar(
            bx, by, yerr=bse, marker=mk, color=col, linewidth=1.8, markersize=5, capsize=2.5,
            label=rf"{lbl_base}: $r={r_p:.4f},\ \rho={r_s:.4f}$",
        )

    ax2.set_xscale("log")
    ax2.set_xlabel(r"Predicted Imputation Variance $\Sigma_{\mathrm{imp}}$ (log scale)")
    ax2.set_ylabel("Empirical Squared Imputation Error")
    ax2.set_title("(B) Ensemble-CP Uncertainty Calibration (20% Mask)")
    ax2.grid(alpha=0.25, which="both")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.8)

    fig.tight_layout()
    save_and_copy(fig, "fig3_calibration_and_sigma_imp")


def make_fig4_missingness_and_ablations(e2_data: dict, e3_data: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.6))
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    rates = [0, 10, 20, 30]
    rkeys = [f"extra_mask_{r}pct" for r in rates]
    neg = e3_data["shift_audits"]["negative_masking_shift"]

    m_specs = [
        ("ua_tcn_pc", "UA-TCN-PC", OI["blue"], "o", "-"),
        ("lightgbm", "LightGBM", OI["orange"], "d", "-."),
        ("strong_det_cp_tcn", "Strong Det-CP + TCN", OI["green"], "s", "--"),
        ("saits_tcn", "SAITS + TCN", OI["vermillion"], "^", "-"),
    ]
    for mn, lbl, col, mk, ls in m_specs:
        aucs = [neg[mn][rk]["auroc_mean"] for rk in rkeys]
        aucs_sd = [neg[mn][rk]["auroc_sd"] for rk in rkeys]
        prs = [neg[mn][rk]["auprc_mean"] for rk in rkeys]
        prs_sd = [neg[mn][rk]["auprc_sd"] for rk in rkeys]
        ax_a.errorbar(rates, aucs, yerr=aucs_sd, marker=mk, linestyle=ls, color=col,
                      linewidth=1.8, markersize=5.5, capsize=3, label=lbl)
        ax_b.errorbar(rates, prs, yerr=prs_sd, marker=mk, linestyle=ls, color=col,
                      linewidth=1.8, markersize=5.5, capsize=3, label=lbl)

    ax_a.set_xticks(rates)
    ax_a.set_xticklabels([f"{r}%" for r in rates])
    ax_a.set_xlabel("Additional Active-Entry Holdout Missingness")
    ax_a.set_ylabel("5-Fold Mean AUROC (± SD)")
    ax_a.set_title("(A) Downstream AUROC Under Extra Missingness")
    ax_a.grid(alpha=0.25)
    ax_a.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.7)

    ax_b.set_xticks(rates)
    ax_b.set_xticklabels([f"{r}%" for r in rates])
    ax_b.set_xlabel("Additional Active-Entry Holdout Missingness")
    ax_b.set_ylabel("5-Fold Mean AUPRC (± SD)")
    ax_b.set_title("(B) Downstream AUPRC Under Extra Missingness")
    ax_b.grid(alpha=0.25)
    ax_b.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.7)

    mods = e2_data["models"]
    ranks = [8, 16, 32]
    r_keys = ["abl_R8_K5", "ua_tcn_pc", "abl_R32_K5"]
    r_auc = [mods[k]["summary"]["auroc"]["mean"] for k in r_keys]
    r_auc_sd = [mods[k]["summary"]["auroc"]["sd"] for k in r_keys]
    r_pr = [mods[k]["summary"]["auprc"]["mean"] for k in r_keys]
    r_pr_sd = [mods[k]["summary"]["auprc"]["sd"] for k in r_keys]

    x_r = np.arange(len(ranks))
    ax_c2 = ax_c.twinx()
    ax_c2.spines["top"].set_visible(False)
    l1 = ax_c.errorbar(x_r - 0.06, r_auc, yerr=r_auc_sd, marker="o", color=OI["blue"], linewidth=1.9, markersize=6, capsize=3)
    l2 = ax_c2.errorbar(x_r + 0.06, r_pr, yerr=r_pr_sd, marker="s", linestyle="--", color=OI["vermillion"], linewidth=1.9, markersize=6, capsize=3)
    ax_c.set_xticks(x_r)
    ax_c.set_xticklabels([f"R = {r}" for r in ranks])
    ax_c.set_xlabel("CP Tensor Rank (K=5, f_gate=0.20)")
    ax_c.set_ylabel("5-Fold AUROC (± SD)", color=OI["blue"])
    ax_c2.set_ylabel("5-Fold AUPRC (± SD)", color=OI["vermillion"])
    ax_c.set_title("(C) Ablation: CP Tensor Rank R")
    ax_c.grid(alpha=0.25)
    ax_c.legend([l1, l2], ["AUROC (left)", "AUPRC (right)"], loc="lower left", frameon=True, fontsize=7.8)

    ks = [1, 3, 5]
    k_keys = ["abl_R16_K1", "abl_R16_K3", "ua_tcn_pc"]
    k_auc = [mods[k]["summary"]["auroc"]["mean"] for k in k_keys]
    k_auc_sd = [mods[k]["summary"]["auroc"]["sd"] for k in k_keys]
    k_pr = [mods[k]["summary"]["auprc"]["mean"] for k in k_keys]
    k_pr_sd = [mods[k]["summary"]["auprc"]["sd"] for k in k_keys]

    x_k = np.arange(len(ks))
    ax_d2 = ax_d.twinx()
    ax_d2.spines["top"].set_visible(False)
    l3 = ax_d.errorbar(x_k - 0.06, k_auc, yerr=k_auc_sd, marker="o", color=OI["blue"], linewidth=1.9, markersize=6, capsize=3)
    l4 = ax_d2.errorbar(x_k + 0.06, k_pr, yerr=k_pr_sd, marker="s", linestyle="--", color=OI["green"], linewidth=1.9, markersize=6, capsize=3)
    ng_auc = mods["ua_tcn_no_gate"]["summary"]["auroc"]["mean"]
    uf_auc = mods["abl_unfloored_exp"]["summary"]["auroc"]["mean"]
    s_ng = ax_d.scatter([2.0], [ng_auc], marker="x", s=55, color=OI["purple"], zorder=5)
    s_uf = ax_d.scatter([2.0], [uf_auc], marker="^", s=45, color=OI["orange"], zorder=5)

    ax_d.set_xticks(x_k)
    ax_d.set_xticklabels([f"K = {k}" for k in ks])
    ax_d.set_xlabel("CP Ensemble Size (R=16, f_gate=0.20)")
    ax_d.set_ylabel("5-Fold AUROC (± SD)", color=OI["blue"])
    ax_d2.set_ylabel("5-Fold AUPRC (± SD)", color=OI["green"])
    ax_d.set_title("(D) Ablation: Ensemble Size K & Gate Variants")
    ax_d.grid(alpha=0.25)
    ax_d.legend(
        [l3, l4, s_ng, s_uf],
        ["AUROC (left)", "AUPRC (right)", f"No-Gate G=1 ({ng_auc:.4f})", f"Unfloored Exp ({uf_auc:.4f})"],
        loc="lower left", frameon=True, fontsize=7.3,
    )

    fig.tight_layout()
    save_and_copy(fig, "fig4_missingness_and_ablations")


def make_fig5_dca_and_gate(e2_data: dict, e3_data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.45))

    dca_rows = e3_data["dca_table"]
    pts = np.asarray([r["threshold_pct"] for r in dca_rows])
    ua_nb = np.asarray([r["models"]["ua_tcn_pc"]["nb_per_1000"] for r in dca_rows])
    ua_lo = np.asarray([r["models"]["ua_tcn_pc"]["nb_ci95"][0] for r in dca_rows])
    ua_hi = np.asarray([r["models"]["ua_tcn_pc"]["nb_ci95"][1] for r in dca_rows])
    lg_nb = np.asarray([r["models"]["lightgbm"]["nb_per_1000"] for r in dca_rows])
    sd_nb = np.asarray([r["models"]["strong_det_cp_tcn"]["nb_per_1000"] for r in dca_rows])
    sa_nb = np.asarray([r["models"]["saits_tcn"]["nb_per_1000"] for r in dca_rows])
    all_nb = np.asarray([r["refer_all_nb_per_1000"] for r in dca_rows])

    ax1.fill_between(pts, ua_lo, ua_hi, color=OI["blue"], alpha=0.14, label="UA-TCN-PC 95% Bootstrap CI")
    ax1.plot(pts, ua_nb, color=OI["blue"], marker="o", markersize=4, linestyle="-", linewidth=2.1, label="UA-TCN-PC (Proposed)")
    ax1.plot(pts, lg_nb, color=OI["orange"], marker="d", markersize=4, linestyle="-.", linewidth=1.85, label="LightGBM (Longitudinal)")
    ax1.plot(pts, sd_nb, color=OI["green"], marker="s", markersize=3.8, linestyle="--", linewidth=1.7, label="Strong Det-CP + TCN")
    ax1.plot(pts, sa_nb, color=OI["vermillion"], marker="^", markersize=4, linestyle="-", linewidth=1.7, label="SAITS + TCN")
    ax1.plot(pts, all_nb, color=OI["purple"], linestyle=":", linewidth=1.5, label="Refer All Discharges")
    ax1.axhline(0.0, color=OI["black"], linestyle="--", linewidth=1.0, label="Refer None (NB = 0)")

    prev_pct = e2_data["prevalence"] * 100.0
    ax1.axvline(prev_pct, color=OI["gray"], linestyle=":", linewidth=1.0, alpha=0.85)
    y_max = max(float(ua_hi.max()) + 1.0, 8.0)
    ax1.set_xlim(0.9, 10.1)
    ax1.set_ylim(-3.5, y_max)
    ax1.set_xlabel(r"Post-Discharge Triage Threshold Probability $p_t$ (%)")
    ax1.set_ylabel("Net Benefit (per 1,000 Discharges)")
    ax1.set_title("(A) Decision Curve Analysis (with 95% Bootstrap CI)")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.1)

    # Panel B: Active-visit imputed-entry Variance Gate G_imp across ultra-sparse, sparse, and 20%-masked dense features
    rows = e3_data["gate_interpretability"]["highlighted_features"]
    rows_sorted = sorted(rows, key=lambda r: r["mask20_imputed_g_imp"])
    labels = [f"{r['feature']} ({r['active_missing_pct']:.1f}%)" for r in rows_sorted]
    nat_g = [r["nat_imputed_g_imp"] if r["nat_imputed_g_imp"] is not None else 1.0 for r in rows_sorted]
    m20_g = [r["mask20_imputed_g_imp"] for r in rows_sorted]
    y_pos = np.arange(len(rows_sorted))

    bar_h = 0.36
    ax2.barh(y_pos + bar_h / 2, nat_g, height=bar_h, color=OI["blue"], alpha=0.88,
             label=r"Natural Missing $G_{\mathrm{imp}}$ (or $1.0$ if 0% miss)")
    ax2.barh(y_pos - bar_h / 2, m20_g, height=bar_h, color=OI["orange"], alpha=0.88,
             label=r"20%-Holdout Imputed $G_{\mathrm{imp}}$ (Active Visits)")
    ax2.axvline(0.20, color=OI["vermillion"], linestyle="--", linewidth=1.4, label=r"Positive Floor ($f_{\mathrm{gate}}=0.20$)")
    ax2.axvline(1.00, color=OI["gray"], linestyle=":", linewidth=1.0)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=7.5)
    ax2.set_xlim(0.0, 1.06)
    ax2.set_ylim(-1.2, len(rows_sorted) - 0.2)
    ax2.set_xlabel(r"Active-Visit Imputed Gate Activation $G_{\mathrm{imp}} \in [0.20, 1.00]$")
    ax2.set_title("(B) Variance Gate Selectivity Across Feature Sparsity")
    ax2.grid(alpha=0.25, axis="x")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.0)

    fig.tight_layout()
    save_and_copy(fig, "fig5_dca_and_gate_interpretability")


def main() -> None:
    e1_data = json.loads((RESULTS_DIR / "e1_cohort_and_schema_manifest.json").read_text())
    e2_data = json.loads((RESULTS_DIR / "e2_unified_results.json").read_text())
    e3_data = json.loads((RESULTS_DIR / "e3_clinical_fairness_shift_audits.json").read_text())
    oof_store = torch.load(RESULTS_DIR / "e2_all_oof_predictions.pt", weights_only=False)

    print("=== Generating Publication Figures 1-5 ===")
    make_fig1_architecture(e1_data)
    make_fig2_roc_pr(oof_store, e2_data)
    make_fig3_calibration_and_sigma(oof_store, e1_data, e2_data)
    make_fig4_missingness_and_ablations(e2_data, e3_data)
    make_fig5_dca_and_gate(e2_data, e3_data)
    print("=== All 5 Figures Generated [PASS] ===")


if __name__ == "__main__":
    main()
