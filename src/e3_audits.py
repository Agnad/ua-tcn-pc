"""TRIPOD+AI baseline cohort characteristics, Integrated Gradients & LightGBM predictor
attribution, variance gate interpretability, demographic/payer fairness audits, epistemic
uncertainty benchmarking, Decision Curve Analysis, and missingness shift evaluations."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(4)
from scipy import stats
from scipy.special import expit, logit
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluate_5fold import compute_ece, sensitivity_at_90_spec  # noqa: E402
from saits_module import SAITSImputer  # noqa: E402

from e1_pipeline import (  # noqa: E402
    COMORBIDITY_COLS,
    CONTINUOUS_COLS,
    FOLDS_DIR,
    MED_COLS,
    ORDINAL_MAPS,
    RESULTS_DIR,
    UATCN_PC_V2,
    build_symmetrized_cohort,
    fit_ensemble_cp_v2,
    set_seed,
    transform_ensemble_cp_v2,
)
from e2_benchmarks import (  # noqa: E402
    CKPT_DIR,
    ENSEMBLE_SEEDS,
    FoldIsolatedLGBMV2,
    oof_temperature_scale,
    predict_ensemble_v2,
)


def compute_quantile_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """10-bin equal-mass (quantile/adaptive) ECE complementing standard equal-width 10-bin ECE."""
    order = np.argsort(y_prob)
    y_s, p_s = y_true[order], y_prob[order]
    chunks = np.array_split(np.arange(len(y_s)), n_bins)
    ece = 0.0
    n = float(len(y_s))
    for ch in chunks:
        if len(ch) == 0:
            continue
        ece += (len(ch) / n) * abs(float(y_s[ch].mean()) - float(p_s[ch].mean()))
    return float(ece)


def build_tripod_baseline_table() -> tuple[list[dict], pd.DataFrame]:
    """Compute patient-level pre-cutoff clinical baseline characteristics (n=60 cases vs n=6,191 controls)."""
    input_df, patients, _ = build_symmetrized_cohort(max_t=12, match_control_cutoffs=False, seed=42)
    # Sort chronologically within patient so .last() is the index pre-cutoff discharge encounter
    input_df = input_df.sort_values(["patient_nbr", "_t"]).reset_index(drop=True)
    g = input_df.groupby("patient_nbr", sort=True)

    pat = patients.set_index("patient_nbr").copy()
    pat["T_in"] = g["_t"].count()
    last_df = g.last()
    for col in ["age", "gender", "race", "payer_code", "medical_specialty", "diabetesMed", "change", "insulin", "metformin"]:
        pat[col] = last_df[col].astype(str).str.strip()

    # Glycemic & weight availability across pre-cutoff active visits
    input_df["_a1c_obs"] = ~input_df["A1Cresult"].astype(str).str.strip().isin(["?", "None", "nan", ""])
    input_df["_a1c_high"] = input_df["A1Cresult"].astype(str).str.strip().isin([">7", ">8"])
    input_df["_glu_obs"] = ~input_df["max_glu_serum"].astype(str).str.strip().isin(["?", "None", "nan", ""])
    input_df["_wt_obs"] = ~input_df["weight"].astype(str).str.strip().isin(["?", "None", "nan", ""])
    g2 = input_df.groupby("patient_nbr", sort=True)

    pat["any_a1c_obs"] = (g2["_a1c_obs"].sum() > 0).astype(int)
    pat["any_a1c_elevated"] = (g2["_a1c_high"].sum() > 0).astype(int)
    pat["any_glu_obs"] = (g2["_glu_obs"].sum() > 0).astype(int)
    pat["any_wt_obs"] = (g2["_wt_obs"].sum() > 0).astype(int)

    for c in CONTINUOUS_COLS:
        pat[f"mean_{c}"] = g2[c].mean()
    for c in COMORBIDITY_COLS:
        pat[f"ever_{c}"] = (g2[c].max() > 0).astype(int)

    pat["insulin_any"] = (~pat["insulin"].isin(["No", "?", "nan"])).astype(int)
    pat["metformin_any"] = (~pat["metformin"].isin(["No", "?", "nan"])).astype(int)
    pat["age_num"] = pat["age"].map(ORDINAL_MAPS["age"]).fillna(6.0)
    pat["age_ge_60"] = (pat["age_num"] >= 6.0).astype(int)
    pat["female"] = (pat["gender"] == "Female").astype(int)
    pat["race_clean"] = np.where(
        pat["race"] == "Caucasian", "Caucasian",
        np.where(pat["race"] == "AfricanAmerican", "AfricanAmerican",
                 np.where(pat["race"].isin(["?", "nan", "None", ""]), "Missing (?)", "Other/Hispanic/Asian"))
    )
    pat["payer_clean"] = np.where(
        pat["payer_code"] == "MC", "Medicare (MC)",
        np.where(pat["payer_code"].isin(["?", "nan", "None", ""]), "Missing (?)",
                 np.where(pat["payer_code"].isin(["HM", "BC", "CP", "PO", "CH", "SI", "CM"]), "Commercial (HM/BC/Other)", "Medicaid/Self-Pay/Gov"))
    )

    cases = pat[pat["y"] == 1]
    ctrls = pat[pat["y"] == 0]
    rows = []

    def _add_bin(label: str, s_case: pd.Series, s_ctrl: pd.Series):
        c1, n1 = int(s_case.sum()), len(s_case)
        c0, n0 = int(s_ctrl.sum()), len(s_ctrl)
        _, pval = stats.fisher_exact([[c1, n1 - c1], [c0, n0 - c0]])
        rows.append({
            "characteristic": label,
            "type": "binary_n_pct",
            "cases_n60": f"{c1} ({100.0 * c1 / n1:.1f}%)",
            "controls_n6191": f"{c0} ({100.0 * c0 / n0:.1f}%)",
            "p_value": round(float(pval), 4),
        })

    def _add_cont(label: str, s_case: pd.Series, s_ctrl: pd.Series):
        v1, v0 = s_case.values.astype(float), s_ctrl.values.astype(float)
        _, pval = stats.mannwhitneyu(v1, v0, alternative="two-sided")
        q1 = np.percentile(v1, [25, 50, 75])
        q0 = np.percentile(v0, [25, 50, 75])
        rows.append({
            "characteristic": label,
            "type": "median_iqr",
            "cases_n60": f"{q1[1]:.1f} ({q1[0]:.1f}-{q1[2]:.1f})",
            "controls_n6191": f"{q0[1]:.1f} ({q0[0]:.1f}-{q0[2]:.1f})",
            "mean_sd_cases": f"{v1.mean():.2f} +/- {v1.std():.2f}",
            "mean_sd_controls": f"{v0.mean():.2f} +/- {v0.std():.2f}",
            "p_value": round(float(pval), 4),
        })

    _add_cont("Pre-cutoff active encounters (T_in)", cases["T_in"], ctrls["T_in"])
    _add_bin("Age >= 60 years", cases["age_ge_60"], ctrls["age_ge_60"])
    _add_bin("Female sex", cases["female"], ctrls["female"])
    for rcat in ["Caucasian", "AfricanAmerican", "Other/Hispanic/Asian", "Missing (?)"]:
        _add_bin(f"Race: {rcat}", (cases["race_clean"] == rcat).astype(int), (ctrls["race_clean"] == rcat).astype(int))
    for pcat in ["Medicare (MC)", "Commercial (HM/BC/Other)", "Medicaid/Self-Pay/Gov", "Missing (?)"]:
        _add_bin(f"Payer: {pcat}", (cases["payer_clean"] == pcat).astype(int), (ctrls["payer_clean"] == pcat).astype(int))

    _add_bin("Any HbA1c recorded pre-cutoff", cases["any_a1c_obs"], ctrls["any_a1c_obs"])
    _add_bin("Elevated HbA1c (>7% or >8%) recorded", cases["any_a1c_elevated"], ctrls["any_a1c_elevated"])
    _add_bin("Any max serum glucose recorded", cases["any_glu_obs"], ctrls["any_glu_obs"])
    _add_bin("Any body weight recorded", cases["any_wt_obs"], ctrls["any_wt_obs"])
    _add_bin("Active insulin therapy at index visit", cases["insulin_any"], ctrls["insulin_any"])
    _add_bin("Active metformin therapy at index visit", cases["metformin_any"], ctrls["metformin_any"])

    _add_cont("Mean length of stay (days)", cases["mean_time_in_hospital"], ctrls["mean_time_in_hospital"])
    _add_cont("Mean lab procedures per encounter", cases["mean_num_lab_procedures"], ctrls["mean_num_lab_procedures"])
    _add_cont("Mean distinct medications per encounter", cases["mean_num_medications"], ctrls["mean_num_medications"])
    _add_cont("Mean prior inpatient visits", cases["mean_number_inpatient"], ctrls["mean_number_inpatient"])
    _add_cont("Mean coded diagnoses per encounter", cases["mean_number_diagnoses"], ctrls["mean_number_diagnoses"])

    comorb_labels = {
        "comorb_nephropathy": "Diabetic nephropathy / CKD (250.4x, 585)",
        "comorb_neuropathy": "Diabetic neuropathy (250.6x, 357.2)",
        "comorb_dm_vascular_acute": "Diabetic PVD / acute metabolic (250.1x-3x, 250.7x)",
        "comorb_hypertension": "Hypertension (401-405)",
        "comorb_dyslipidemia": "Dyslipidemia (272.x)",
        "comorb_cvd": "Cardiovascular / cerebrovascular disease (410-438)",
    }
    for c, clab in comorb_labels.items():
        _add_bin(clab, cases[f"ever_{c}"], ctrls[f"ever_{c}"])

    return rows, pat.reset_index()


def compute_predictor_attribution(device: torch.device) -> dict:
    """Compute Integrated Gradients attribution for UA-TCN-PC and split-gain importance for LightGBM."""
    d0 = torch.load(FOLDS_DIR / "fold_0.pt", weights_only=False)
    fcols = d0["meta"]["feature_cols"]
    M = len(fcols)

    def _domain(col: str) -> str:
        if col in CONTINUOUS_COLS:
            return "Continuous Utilization (8)"
        if col in COMORBIDITY_COLS:
            return "Micro/Macrovascular Comorbidities (6)"
        if col in MED_COLS:
            return "Diabetes Medications (21)"
        if col in ORDINAL_MAPS:
            return "Glycemic & Clinical Ordinals (6)"
        return "Administrative & Demographic (7)"

    ig_accum = np.zeros(M, dtype=np.float64)
    lgbm_gain_accum = np.zeros(M, dtype=np.float64)

    for fold in range(5):
        d = torch.load(FOLDS_DIR / f"fold_{fold}.pt", weights_only=False)
        X_va = torch.tensor(d["X_val_hat"], dtype=torch.float32, device=device)
        S_va = torch.tensor(d["Sigma_val_imp"], dtype=torch.float32, device=device)
        W_va = torch.tensor(d["W_val"], dtype=torch.float32, device=device)
        A_va = torch.tensor(d["A_val"], dtype=torch.float32, device=device)
        act_3d = A_va.unsqueeze(1)

        # Integrated Gradients across 5 ensemble members on validation fold (20 Riemann steps from 0 baseline)
        fold_ig = np.zeros(M, dtype=np.float64)
        for s_idx in range(len(ENSEMBLE_SEEDS)):
            m = UATCN_PC_V2(n_features=M, hidden_ch=64, dropout=0.20, gate_mode="floored", gate_floor=0.20).to(device)
            m.load_state_dict(torch.load(CKPT_DIR / f"uatcn_pc_fold_{fold}_seed_{s_idx}.pt", map_location=device, weights_only=True))
            m.eval()

            grad_sum = torch.zeros_like(X_va)
            n_steps = 16
            for step in range(1, n_steps + 1):
                alpha = float(step) / float(n_steps)
                x_step = (X_va * alpha).detach().requires_grad_(True)
                logits, _, _ = m(x_step, S_va, W_va, A_va)
                logits.sum().backward()
                grad_sum += x_step.grad.detach()
            ig_tensor = ((X_va * (grad_sum / float(n_steps))).abs() * act_3d).detach()
            # Mean absolute attribution per active patient-visit
            denom_act = float(A_va.sum().item())
            fold_ig += (ig_tensor.sum(dim=(0, 2)).cpu().numpy() / max(denom_act, 1.0)) / float(len(ENSEMBLE_SEEDS))
        ig_accum += fold_ig / 5.0

        # LightGBM split-gain aggregated back to the 48 base clinical predictors
        lgbm: FoldIsolatedLGBMV2 = torch.load(CKPT_DIR / f"lightgbm_fold_{fold}.pt", weights_only=False)
        gains = lgbm.model.booster_.feature_importance(importance_type="gain")
        fnames = lgbm.feature_names
        fg = np.zeros(M, dtype=np.float64)
        col_to_m = {c: idx for idx, c in enumerate(fcols)}
        for fn, gval in zip(fnames, gains):
            if "__" in fn:
                base_c = fn.split("__")[0]
                if base_c in col_to_m:
                    fg[col_to_m[base_c]] += float(gval)
        if fg.sum() > 0:
            fg = fg / fg.sum()
        lgbm_gain_accum += fg / 5.0

    ig_norm = ig_accum / max(ig_accum.sum(), 1e-12)
    lg_norm = lgbm_gain_accum / max(lgbm_gain_accum.sum(), 1e-12)

    per_feature = []
    domain_totals = {}
    for m_idx, col in enumerate(fcols):
        dom = _domain(col)
        per_feature.append({
            "feature": col,
            "domain": dom,
            "uatcn_ig_share_pct": round(100.0 * float(ig_norm[m_idx]), 3),
            "lightgbm_gain_share_pct": round(100.0 * float(lg_norm[m_idx]), 3),
        })
        if dom not in domain_totals:
            domain_totals[dom] = {"uatcn_ig_share_pct": 0.0, "lightgbm_gain_share_pct": 0.0}
        domain_totals[dom]["uatcn_ig_share_pct"] += 100.0 * float(ig_norm[m_idx])
        domain_totals[dom]["lightgbm_gain_share_pct"] += 100.0 * float(lg_norm[m_idx])

    top_uatcn = sorted(per_feature, key=lambda r: r["uatcn_ig_share_pct"], reverse=True)[:15]
    top_lgbm = sorted(per_feature, key=lambda r: r["lightgbm_gain_share_pct"], reverse=True)[:15]
    dom_list = [
        {"domain": k, "uatcn_ig_share_pct": round(v["uatcn_ig_share_pct"], 2), "lightgbm_gain_share_pct": round(v["lightgbm_gain_share_pct"], 2)}
        for k, v in domain_totals.items()
    ]
    return {"domain_summary": dom_list, "top15_uatcn_ig": top_uatcn, "top15_lightgbm_gain": top_lgbm, "all_48_features": per_feature}


def compute_gate_interpretability_v2(device: torch.device) -> dict:
    """Extract consistent active-visit-only imputed-entry Sigma_imp & G_imp (natural + 20% holdout mask)."""
    d0 = torch.load(FOLDS_DIR / "fold_0.pt", weights_only=False)
    fcols = d0["meta"]["feature_cols"]
    M = len(fcols)

    wg_list, bg_list = [], []
    nat_miss_num = np.zeros(M, dtype=np.float64)
    nat_act_den = 0.0
    nat_sig_sum = np.zeros(M, dtype=np.float64)
    nat_gimp_sum = np.zeros(M, dtype=np.float64)
    nat_imp_cnt = np.zeros(M, dtype=np.float64)

    m20_sig_sum = np.zeros(M, dtype=np.float64)
    m20_gimp_sum = np.zeros(M, dtype=np.float64)
    m20_imp_cnt = np.zeros(M, dtype=np.float64)

    for fold in range(5):
        d = torch.load(FOLDS_DIR / f"fold_{fold}.pt", weights_only=False)
        X_tr, W_tr, A_tr = d["X_train_obs"], d["W_train"], d["A_train"]
        X_va, W_va, A_va = d["X_val_obs"], d["W_val"], d["A_val"]
        S_va = d["Sigma_val_imp"]
        act = A_va > 0.5  # (N, T)
        nat_act_den += float(act.sum())

        # Fit fold CP members once to get exact 20%-masked Sigma_imp on active held-out entries
        mems, _, _ = fit_ensemble_cp_v2(
            X_tr, W_tr, A_tr, d["meta"]["continuous_idx"], d["meta"]["ordinal_cat_idx"],
            K=5, rank=16, n_iter=25, base_seed=42 + fold * 1000, deterministic=False,
        )
        rng = np.random.default_rng(42 + fold)
        hm20 = (W_va > 0) & act[:, None, :] & (rng.random(W_va.shape) < 0.20)
        Wm20 = np.where(hm20, 0.0, W_va).astype(np.float32)
        Xm20 = np.where(Wm20 > 0, X_va, 0.0).astype(np.float32)
        _, S_m20 = transform_ensemble_cp_v2(mems, Xm20, Wm20, A_va)

        fold_wg, fold_bg = [], []
        for s_idx in range(len(ENSEMBLE_SEEDS)):
            m = UATCN_PC_V2(n_features=M, hidden_ch=64, dropout=0.20, gate_mode="floored", gate_floor=0.20).to(device)
            sd = torch.load(CKPT_DIR / f"uatcn_pc_fold_{fold}_seed_{s_idx}.pt", map_location=device, weights_only=True)
            m.load_state_dict(sd)
            wg = m.W_g.detach().cpu().numpy().reshape(-1)
            bg = m.b_g.detach().cpu().numpy().reshape(-1)
            wg_list.append(wg)
            bg_list.append(bg)
            fold_wg.append(wg)
            fold_bg.append(bg)

        wg_f = np.mean(fold_wg, axis=0)
        bg_f = np.mean(fold_bg, axis=0)

        for j in range(M):
            imp_nat = (W_va[:, j, :] == 0) & act
            nat_miss_num[j] += float(imp_nat.sum())
            if np.any(imp_nat):
                s_cl = np.clip(S_va[:, j, :][imp_nat], 0.0, 25.0)
                g_cl = 0.20 + 0.80 * expit(wg_f[j] * s_cl + bg_f[j])
                nat_sig_sum[j] += float(s_cl.sum())
                nat_gimp_sum[j] += float(g_cl.sum())
                nat_imp_cnt[j] += float(imp_nat.sum())

            imp_20 = (Wm20[:, j, :] == 0) & act
            if np.any(imp_20):
                s20_cl = np.clip(S_m20[:, j, :][imp_20], 0.0, 25.0)
                g20_cl = 0.20 + 0.80 * expit(wg_f[j] * s20_cl + bg_f[j])
                m20_sig_sum[j] += float(s20_cl.sum())
                m20_gimp_sum[j] += float(g20_cl.sum())
                m20_imp_cnt[j] += float(imp_20.sum())

    wg_arr = np.stack(wg_list, axis=0)
    bg_arr = np.stack(bg_list, axis=0)

    table_rows = []
    for j, col in enumerate(fcols):
        miss_pct = 100.0 * nat_miss_num[j] / max(nat_act_den, 1.0)
        has_nat = nat_imp_cnt[j] > 0
        table_rows.append({
            "feature": col,
            "active_missing_pct": round(float(miss_pct), 2),
            "w_g_mean": round(float(wg_arr[:, j].mean()), 4),
            "w_g_sd": round(float(wg_arr[:, j].std()), 4),
            "b_g_mean": round(float(bg_arr[:, j].mean()), 4),
            "b_g_sd": round(float(bg_arr[:, j].std()), 4),
            "nat_imputed_sigma_imp": round(float(nat_sig_sum[j] / nat_imp_cnt[j]), 4) if has_nat else None,
            "nat_imputed_g_imp": round(float(nat_gimp_sum[j] / nat_imp_cnt[j]), 4) if has_nat else None,
            "mask20_imputed_sigma_imp": round(float(m20_sig_sum[j] / max(m20_imp_cnt[j], 1.0)), 4),
            "mask20_imputed_g_imp": round(float(m20_gimp_sum[j] / max(m20_imp_cnt[j], 1.0)), 4),
        })

    key_feats = [
        "weight",
        "max_glu_serum",
        "A1Cresult",
        "medical_specialty",
        "payer_code",
        "race",
        "num_lab_procedures",
        "time_in_hospital",
        "num_medications",
        "number_inpatient",
        "comorb_nephropathy",
        "insulin",
    ]
    row_map = {r["feature"]: r for r in table_rows}
    return {
        "averaging_definition": "Strictly active pre-cutoff visits (A_{i,t}=1) and unobserved/imputed entries (W_{i,m,t}=0), clamping Sigma_imp to [0, 25] per Eq.(5).",
        "highlighted_features": [row_map[k] for k in key_feats if k in row_map],
        "all_48_features": table_rows,
    }


def compute_subgroup_fairness_audit(pat_df: pd.DataFrame, oof_store: dict) -> dict:
    """Stratify discrimination, calibration, Sigma_imp, and u_epi across race, payer_code, age, and sex."""
    ua_folds = oof_store["ua_tcn_pc"]
    cal_ua, _ = oof_temperature_scale(ua_folds)

    pids = np.concatenate([d["pids"] for d in ua_folds])
    y = np.concatenate([d["y"] for d in ua_folds])
    p_raw = np.concatenate([d["p"] for d in ua_folds])
    p_cal = np.concatenate(cal_ua)
    u_epi = np.concatenate([d["u_epi"] for d in ua_folds])

    # Active-visit mean Sigma_imp per validation patient
    sig_pat = []
    for f in range(5):
        d = torch.load(FOLDS_DIR / f"fold_{f}.pt", weights_only=False)
        S_va, W_va, A_va = d["Sigma_val_imp"], d["W_val"], d["A_val"]
        act3 = A_va[:, None, :] > 0.5
        imp3 = (W_va == 0) & act3
        num = (S_va * imp3).sum(axis=(1, 2))
        den = np.maximum(imp3.sum(axis=(1, 2)), 1.0)
        sig_pat.append(num / den)
    sig_pat_all = np.concatenate(sig_pat)

    meta_df = pat_df.set_index("patient_nbr").loc[pids].reset_index()
    meta_df["y_oof"] = y
    meta_df["p_raw"] = p_raw
    meta_df["p_cal"] = p_cal
    meta_df["u_epi"] = u_epi
    meta_df["mean_sigma_imp"] = sig_pat_all
    meta_df["age_group"] = np.where(meta_df["age_ge_60"] == 1, "Age >= 60 yr", "Age < 60 yr")
    meta_df["sex_group"] = np.where(meta_df["female"] == 1, "Female", "Male")

    out = {}
    for axis_name, col in [
        ("race", "race_clean"),
        ("payer_code", "payer_clean"),
        ("age", "age_group"),
        ("sex", "sex_group"),
    ]:
        rows = []
        for grp, sub in meta_df.groupby(col):
            yg = sub["y_oof"].values
            pg = sub["p_raw"].values
            pc = sub["p_cal"].values
            npos = int(yg.sum())
            has_both = (npos >= 2) and (npos < len(yg))
            rows.append({
                "subgroup": str(grp),
                "n_patients": int(len(yg)),
                "n_cases": npos,
                "prevalence_pct": round(100.0 * npos / max(len(yg), 1), 3),
                "auroc": round(float(roc_auc_score(yg, pg)), 4) if has_both else None,
                "auprc": round(float(average_precision_score(yg, pg)), 4) if has_both else None,
                "sens_at_90spec": round(float(sensitivity_at_90_spec(yg, pg)), 4) if has_both else None,
                "ece_cal": round(float(compute_ece(yg, pc, n_bins=10)), 4),
                "mean_sigma_imp": round(float(sub["mean_sigma_imp"].mean()), 4),
                "mean_u_epi_x1e3": round(1000.0 * float(sub["u_epi"].mean()), 4),
            })
        rows.sort(key=lambda r: r["n_patients"], reverse=True)
        out[axis_name] = rows
    return out


def compute_uncertainty_and_dca_benchmarks(oof_store: dict, e2_json: dict) -> dict:
    """Benchmark u_epi vs single-model entropy H(p_hat) & SAITS ensemble variance, plus DCA with 95% CIs."""
    ua_folds = oof_store["ua_tcn_pc"]
    sa_folds = oof_store["saits_tcn"]
    sd_folds = oof_store["strong_det_cp_tcn"]
    lg_folds = oof_store["lightgbm"]

    cal_ua, _ = oof_temperature_scale(ua_folds)
    cal_sa, _ = oof_temperature_scale(sa_folds)
    cal_sd, _ = oof_temperature_scale(sd_folds)
    cal_lg, _ = oof_temperature_scale(lg_folds)

    y = np.concatenate([d["y"] for d in ua_folds])
    p_ua_raw = np.concatenate([d["p"] for d in ua_folds])
    p_ua_cal = np.concatenate(cal_ua)
    u_ua = np.concatenate([d["u_epi"] for d in ua_folds])
    u_sa = np.concatenate([d["u_epi"] for d in sa_folds])
    u_sd = np.concatenate([d["u_epi"] for d in sd_folds])

    # Reconstruct OOF binary predictions using E2's exact OOF thresholds
    ths = e2_json["models"]["ua_tcn_pc"]["oof_thresholds"]
    yhat = np.concatenate([(ua_folds[f]["p"] >= ths[f]).astype(int) for f in range(5)])
    is_err = (yhat != y).astype(int)

    p_clip = np.clip(p_ua_cal, 1e-7, 1.0 - 1e-7)
    entropy_cal = -(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip))
    p_raw_clip = np.clip(p_ua_raw, 1e-7, 1.0 - 1e-7)
    entropy_raw = -(p_raw_clip * np.log(p_raw_clip) + (1.0 - p_raw_clip) * np.log(1.0 - p_raw_clip))
    margin_cal = np.minimum(p_ua_cal, 1.0 - p_ua_cal)

    rng = np.random.default_rng(42)
    err_i = np.where(is_err == 1)[0]
    ok_i = np.where(is_err == 0)[0]

    def _eval_unc_score(label: str, score: np.ndarray) -> dict:
        auc = float(roc_auc_score(is_err, score))
        pr = float(average_precision_score(is_err, score))
        boots = []
        for _ in range(1000):
            ix = np.concatenate([rng.choice(err_i, size=len(err_i), replace=True), rng.choice(ok_i, size=len(ok_i), replace=True)])
            boots.append(float(roc_auc_score(is_err[ix], score[ix])))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        s_err, s_ok = score[err_i], score[ok_i]
        _, mw_p = stats.mannwhitneyu(s_err, s_ok, alternative="two-sided")
        q_err = np.percentile(s_err, [25, 50, 75])
        q_ok = np.percentile(s_ok, [25, 50, 75])
        return {
            "score_name": label,
            "error_detection_auroc": round(auc, 4),
            "auroc_ci95": [round(float(lo), 4), round(float(hi), 4)],
            "error_detection_auprc": round(pr, 4),
            "misclassified_median_iqr": [round(float(q_err[1]), 6), round(float(q_err[0]), 6), round(float(q_err[2]), 6)],
            "correct_median_iqr": [round(float(q_ok[1]), 6), round(float(q_ok[0]), 6), round(float(q_ok[2]), 6)],
            "misclassified_mean": round(float(s_err.mean()), 6),
            "correct_mean": round(float(s_ok.mean()), 6),
            "mann_whitney_p": float(f"{mw_p:.4e}"),
        }

    unc_bench = {
        "n_patients": int(len(y)),
        "n_misclassified": int(is_err.sum()),
        "n_correct": int((1 - is_err).sum()),
        "definition_note": "u_epi is across-seed predictive probability variance across the M_ens=5 independently initialized dilated TCN ensemble members (each evaluated with 10 MC-dropout passes), conditional on the completed CP tensor and variance gate.",
        "benchmarks": [
            _eval_unc_score("UA-TCN-PC TCN-Seed Epistemic Variance (u_epi)", u_ua),
            _eval_unc_score("UA-TCN-PC Single-Output Calibrated Entropy H(p_cal)", entropy_cal),
            _eval_unc_score("UA-TCN-PC Single-Output Raw Entropy H(p_raw)", entropy_raw),
            _eval_unc_score("UA-TCN-PC Confidence Margin min(p_cal, 1-p_cal)", margin_cal),
            _eval_unc_score("Strong Det-CP + TCN 5-Seed Ensemble Variance", u_sd),
            _eval_unc_score("SAITS + TCN 5-Seed Ensemble Variance", u_sa),
        ],
    }

    # Decision Curve Analysis (DCA) with 1,000-replicate stratified bootstrap 95% CIs & referral volumes per 1,000 discharges
    p_models = {
        "ua_tcn_pc": p_ua_cal,
        "lightgbm": np.concatenate(cal_lg),
        "strong_det_cp_tcn": np.concatenate(cal_sd),
        "saits_tcn": np.concatenate(cal_sa),
    }
    thresholds = [0.010, 0.015, 0.020, 0.030, 0.050, 0.075, 0.100]
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    N_tot = float(len(y))
    prev = float(y.mean())

    boot_ix = [
        np.concatenate([rng.choice(pos_idx, size=len(pos_idx), replace=True), rng.choice(neg_idx, size=len(neg_idx), replace=True)])
        for _ in range(1000)
    ]

    dca_rows = []
    for pt in thresholds:
        w_odds = pt / (1.0 - pt)
        nb_all = (prev - (1.0 - prev) * w_odds) * 1000.0
        row = {
            "threshold_pct": round(pt * 100.0, 2),
            "refer_all_nb_per_1000": round(nb_all, 3),
            "refer_none_nb_per_1000": 0.0,
            "models": {},
        }
        boot_nbs = {}
        for mk, pv in p_models.items():
            pred = pv >= pt
            tp = float(((pred) & (y == 1)).sum())
            fp = float(((pred) & (y == 0)).sum())
            flagged = float(pred.sum())
            nb = ((tp / N_tot) - (fp / N_tot) * w_odds) * 1000.0

            b_arr = np.empty(1000, dtype=np.float64)
            for b_i, ix in enumerate(boot_ix):
                yb, pb = y[ix], pv[ix] >= pt
                tp_b = float(((pb) & (yb == 1)).sum())
                fp_b = float(((pb) & (yb == 0)).sum())
                b_arr[b_i] = ((tp_b / N_tot) - (fp_b / N_tot) * w_odds) * 1000.0
            boot_nbs[mk] = b_arr
            lo, hi = np.percentile(b_arr, [2.5, 97.5])
            row["models"][mk] = {
                "nb_per_1000": round(nb, 3),
                "nb_ci95": [round(float(lo), 3), round(float(hi), 3)],
                "referrals_per_1000": round(1000.0 * flagged / N_tot, 1),
                "tp_per_1000": round(1000.0 * tp / N_tot, 2),
                "ppv_pct": round(100.0 * tp / max(flagged, 1.0), 2),
            }

        diff_lg = boot_nbs["ua_tcn_pc"] - boot_nbs["lightgbm"]
        diff_sa = boot_nbs["ua_tcn_pc"] - boot_nbs["saits_tcn"]
        row["delta_nb_ua_minus_lgbm"] = {
            "mean": round(row["models"]["ua_tcn_pc"]["nb_per_1000"] - row["models"]["lightgbm"]["nb_per_1000"], 3),
            "ci95": [round(float(np.percentile(diff_lg, 2.5)), 3), round(float(np.percentile(diff_lg, 97.5)), 3)],
        }
        row["delta_nb_ua_minus_saits"] = {
            "mean": round(row["models"]["ua_tcn_pc"]["nb_per_1000"] - row["models"]["saits_tcn"]["nb_per_1000"], 3),
            "ci95": [round(float(np.percentile(diff_sa, 2.5)), 3), round(float(np.percentile(diff_sa, 97.5)), 3)],
        }
        dca_rows.append(row)

    return {"uncertainty_benchmark": unc_bench, "dca_table": dca_rows}


def compute_shift_audits(device: torch.device, oof_store: dict, e2_json: dict) -> dict:
    """Negative (10/20/30% extra masking: frozen vs refitted OOF scaling) & Positive (80% glycemic capture) shift audits."""
    # Extract frozen 0%-mask OOF temperature scaling parameters per model & fold
    frozen_cal = {}
    for mk in ["ua_tcn_pc", "saits_tcn", "strong_det_cp_tcn", "lightgbm"]:
        _, cparams = oof_temperature_scale(oof_store[mk])
        frozen_cal[mk] = cparams

    # Pre-load saved models & fit per-fold CP imputers
    neg_shift = {mk: {r: [] for r in (0, 10, 20, 30)} for mk in ["ua_tcn_pc", "saits_tcn", "strong_det_cp_tcn", "lightgbm"]}
    pos_shift_folds = {mk: [] for mk in ["ua_tcn_pc", "saits_tcn", "strong_det_cp_tcn", "lightgbm"]}

    # Record 0% directly from E2 OOF predictions (100% single source of truth!)
    for mk in neg_shift:
        neg_shift[mk][0] = oof_store[mk]

    for fold in range(5):
        d = torch.load(FOLDS_DIR / f"fold_{fold}.pt", weights_only=False)
        X_tr, W_tr, A_tr, y_tr = d["X_train_obs"], d["W_train"], d["A_train"], d["y_train"]
        X_va, W_va, A_va, y_va = d["X_val_obs"], d["W_val"], d["A_val"], d["y_val"]
        pids_va = d["val_pids"]
        fcols = d["meta"]["feature_cols"]
        cont_idx, ord_idx = d["meta"]["continuous_idx"], d["meta"]["ordinal_cat_idx"]
        M = len(fcols)

        ens_mems, _, _ = fit_ensemble_cp_v2(
            X_tr, W_tr, A_tr, cont_idx, ord_idx, K=5, rank=16, n_iter=25, base_seed=42 + fold * 1000, deterministic=False
        )
        det_mems, _, _ = fit_ensemble_cp_v2(
            X_tr, W_tr, A_tr, cont_idx, ord_idx, K=1, rank=16, n_iter=25, base_seed=42 + fold * 1000, deterministic=True
        )

        # Reload saved SAITS imputer, LightGBM, and 5-seed TCN checkpoints
        saits = SAITSImputer(n_features=M, seq_len=12, d_model=128, n_heads=4, d_ffn=256, n_layers=2, device=device)
        from saits_module import SAITSNet
        saits.model = SAITSNet(n_features=M, seq_len=12, d_model=128, n_heads=4, d_ffn=256, n_layers=2, dropout=0.1).to(device)
        saits.model.load_state_dict(torch.load(CKPT_DIR / f"saits_fold_{fold}.pt", map_location=device, weights_only=True))
        saits.model.eval()

        lgbm: FoldIsolatedLGBMV2 = torch.load(CKPT_DIR / f"lightgbm_fold_{fold}.pt", weights_only=False)

        ua_ms, sa_ms, sd_ms = [], [], []
        for s_idx in range(len(ENSEMBLE_SEEDS)):
            m_u = UATCN_PC_V2(n_features=M, hidden_ch=64, dropout=0.20, gate_mode="floored", gate_floor=0.20).to(device)
            m_u.load_state_dict(torch.load(CKPT_DIR / f"uatcn_pc_fold_{fold}_seed_{s_idx}.pt", map_location=device, weights_only=True))
            ua_ms.append(m_u)

            m_s = UATCN_PC_V2(n_features=M, hidden_ch=64, dropout=0.20, gate_mode="sigma_free", use_het_noise=False).to(device)
            m_s.load_state_dict(torch.load(CKPT_DIR / f"saits_tcn_fold_{fold}_seed_{s_idx}.pt", map_location=device, weights_only=True))
            sa_ms.append(m_s)

            m_d = UATCN_PC_V2(n_features=M, hidden_ch=64, dropout=0.20, gate_mode="sigma_free", use_het_noise=False).to(device)
            m_d.load_state_dict(torch.load(CKPT_DIR / f"sdet_tcn_fold_{fold}_seed_{s_idx}.pt", map_location=device, weights_only=True))
            sd_ms.append(m_d)

        # (A) Negative shifts: 10%, 20%, 30% extra masking on active observed validation entries
        for r_pct in (10, 20, 30):
            rng = np.random.default_rng(42 + fold * 100 + r_pct)
            hm = (W_va > 0) & (A_va[:, None, :] > 0.5) & (rng.random(W_va.shape) < (r_pct / 100.0))
            Wm = np.where(hm, 0.0, W_va).astype(np.float32)
            Xm = np.where(Wm > 0, X_va, 0.0).astype(np.float32)

            xh_ua, sv_ua = transform_ensemble_cp_v2(ens_mems, Xm, Wm, A_va)
            p_u, _ = predict_ensemble_v2(ua_ms, xh_ua, sv_ua, Wm, A_va, device, n_mc=10, seed=2026 + fold)
            neg_shift["ua_tcn_pc"][r_pct].append({"fold": fold, "pids": pids_va, "y": y_va, "p": p_u})

            xh_sa = saits.transform(Xm, Wm) * A_va[:, None, :]
            p_s, _ = predict_ensemble_v2(sa_ms, xh_sa, np.zeros_like(xh_sa), Wm, A_va, device, n_mc=1)
            neg_shift["saits_tcn"][r_pct].append({"fold": fold, "pids": pids_va, "y": y_va, "p": p_s})

            xh_sd, _ = transform_ensemble_cp_v2(det_mems, Xm, Wm, A_va)
            p_d, _ = predict_ensemble_v2(sd_ms, xh_sd, np.zeros_like(xh_sd), Wm, A_va, device, n_mc=1)
            neg_shift["strong_det_cp_tcn"][r_pct].append({"fold": fold, "pids": pids_va, "y": y_va, "p": p_d})

            p_l = lgbm.predict_proba(Xm, Wm, A_va, fcols)
            neg_shift["lightgbm"][r_pct].append({"fold": fold, "pids": pids_va, "y": y_va, "p": p_l})

        # (B) Positive shift: increase active-visit A1Cresult & max_glu_serum capture to ~80%
        # For active validation visits lacking A1Cresult/max_glu_serum, sample realistic lab measurements
        # from the training fold's label-blind empirical observed distribution (zero outcome leakage!)
        rng_p = np.random.default_rng(777 + fold)
        Xp, Wp = X_va.copy(), W_va.copy()
        a1c_m = fcols.index("A1Cresult")
        glu_m = fcols.index("max_glu_serum")
        for j_lab in (a1c_m, glu_m):
            tr_obs_vals = X_tr[:, j_lab, :][W_tr[:, j_lab, :] > 0]
            act_va = A_va > 0.5
            cur_obs_rate = float(((Wp[:, j_lab, :] > 0) & act_va).sum()) / max(float(act_va.sum()), 1.0)
            target_add_prob = max(0.0, (0.80 - cur_obs_rate) / max(1.0 - cur_obs_rate, 1e-6))
            unobs_act = (Wp[:, j_lab, :] == 0) & act_va
            reveal = unobs_act & (rng_p.random(A_va.shape) < target_add_prob)
            n_rev = int(reveal.sum())
            if n_rev > 0 and len(tr_obs_vals) > 0:
                Xp[:, j_lab, :][reveal] = rng_p.choice(tr_obs_vals, size=n_rev, replace=True)
                Wp[:, j_lab, :][reveal] = 1.0

        xh_ua_p, sv_ua_p = transform_ensemble_cp_v2(ens_mems, Xp, Wp, A_va)
        pu_p, _ = predict_ensemble_v2(ua_ms, xh_ua_p, sv_ua_p, Wp, A_va, device, n_mc=10, seed=2026 + fold)
        pos_shift_folds["ua_tcn_pc"].append({"fold": fold, "pids": pids_va, "y": y_va, "p": pu_p})

        xh_sa_p = saits.transform(Xp, Wp) * A_va[:, None, :]
        ps_p, _ = predict_ensemble_v2(sa_ms, xh_sa_p, np.zeros_like(xh_sa_p), Wp, A_va, device, n_mc=1)
        pos_shift_folds["saits_tcn"].append({"fold": fold, "pids": pids_va, "y": y_va, "p": ps_p})

        xh_sd_p, _ = transform_ensemble_cp_v2(det_mems, Xp, Wp, A_va)
        pd_p, _ = predict_ensemble_v2(sd_ms, xh_sd_p, np.zeros_like(xh_sd_p), Wp, A_va, device, n_mc=1)
        pos_shift_folds["strong_det_cp_tcn"].append({"fold": fold, "pids": pids_va, "y": y_va, "p": pd_p})

        pl_p = lgbm.predict_proba(Xp, Wp, A_va, fcols)
        pos_shift_folds["lightgbm"].append({"fold": fold, "pids": pids_va, "y": y_va, "p": pl_p})

    def _summarize_shift(mk: str, fdata: list[dict]) -> dict:
        refit_cal, _ = oof_temperature_scale(fdata)
        aucs, prs, br_raw, ece_raw, br_frz, ece_frz, br_ref, ece_ref, qece_frz = [], [], [], [], [], [], [], [], []
        for f in range(5):
            yf, pf = fdata[f]["y"], fdata[f]["p"]
            cp = frozen_cal[mk][f]
            pf_frz = expit(logit(np.clip(pf, 1e-6, 1.0 - 1e-6)) * cp["inv_t"] + cp["bias"])
            pf_ref = refit_cal[f]
            aucs.append(float(roc_auc_score(yf, pf)))
            prs.append(float(average_precision_score(yf, pf)))
            br_raw.append(float(brier_score_loss(yf, pf)))
            ece_raw.append(compute_ece(yf, pf, n_bins=10))
            br_frz.append(float(brier_score_loss(yf, pf_frz)))
            ece_frz.append(compute_ece(yf, pf_frz, n_bins=10))
            qece_frz.append(compute_quantile_ece(yf, pf_frz, n_bins=10))
            br_ref.append(float(brier_score_loss(yf, pf_ref)))
            ece_ref.append(compute_ece(yf, pf_ref, n_bins=10))
        return {
            "auroc_mean": round(float(np.mean(aucs)), 4),
            "auroc_sd": round(float(np.std(aucs)), 4),
            "auprc_mean": round(float(np.mean(prs)), 4),
            "auprc_sd": round(float(np.std(prs)), 4),
            "brier_raw_mean": round(float(np.mean(br_raw)), 4),
            "ece_raw_equal_width_mean": round(float(np.mean(ece_raw)), 4),
            "brier_frozen_0pct_cal_mean": round(float(np.mean(br_frz)), 4),
            "ece_frozen_0pct_cal_mean": round(float(np.mean(ece_frz)), 4),
            "ece_quantile_10bin_frozen_mean": round(float(np.mean(qece_frz)), 4),
            "brier_refitted_postshift_cal_mean": round(float(np.mean(br_ref)), 4),
            "ece_refitted_postshift_cal_mean": round(float(np.mean(ece_ref)), 4),
        }

    neg_table = {mk: {f"extra_mask_{r}pct": _summarize_shift(mk, neg_shift[mk][r]) for r in (0, 10, 20, 30)} for mk in neg_shift}
    pos_table = {mk: _summarize_shift(mk, pos_shift_folds[mk]) for mk in pos_shift_folds}

    # Also stratify natural OOF cohort by empirical pre-cutoff HbA1c/glucose availability (>=1 recorded lab vs 0 recorded labs)
    has_lab_flags = []
    for f in range(5):
        d = torch.load(FOLDS_DIR / f"fold_{f}.pt", weights_only=False)
        fcols = d["meta"]["feature_cols"]
        W_va, A_va = d["W_val"], d["A_val"]
        act = A_va > 0.5
        a1c_i, glu_i = fcols.index("A1Cresult"), fcols.index("max_glu_serum")
        any_gly = (((W_va[:, a1c_i, :] > 0) | (W_va[:, glu_i, :] > 0)) & act).sum(axis=1) > 0
        has_lab_flags.append(any_gly)
    gly_mask = np.concatenate(has_lab_flags)

    emp_gly_subcohort = {}
    for mk in ["ua_tcn_pc", "lightgbm", "saits_tcn"]:
        cal_m, _ = oof_temperature_scale(oof_store[mk])
        ym = np.concatenate([x["y"] for x in oof_store[mk]])
        pm = np.concatenate([x["p"] for x in oof_store[mk]])
        pcm = np.concatenate(cal_m)
        emp_gly_subcohort[mk] = {
            "observed_glycemic_subcohort": {
                "n_patients": int(gly_mask.sum()),
                "n_cases": int(ym[gly_mask].sum()),
                "auroc": round(float(roc_auc_score(ym[gly_mask], pm[gly_mask])), 4),
                "auprc": round(float(average_precision_score(ym[gly_mask], pm[gly_mask])), 4),
                "ece_cal": round(float(compute_ece(ym[gly_mask], pcm[gly_mask], n_bins=10)), 4),
            },
            "unmeasured_glycemic_subcohort": {
                "n_patients": int((~gly_mask).sum()),
                "n_cases": int(ym[~gly_mask].sum()),
                "auroc": round(float(roc_auc_score(ym[~gly_mask], pm[~gly_mask])), 4),
                "auprc": round(float(average_precision_score(ym[~gly_mask], pm[~gly_mask])), 4),
                "ece_cal": round(float(compute_ece(ym[~gly_mask], pcm[~gly_mask], n_bins=10)), 4),
            },
        }

    return {
        "negative_masking_shift": neg_table,
        "positive_80pct_glycemic_capture_shift": pos_table,
        "empirical_glycemic_capture_subcohorts": emp_gly_subcohort,
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    oof_store = torch.load(RESULTS_DIR / "e2_all_oof_predictions.pt", weights_only=False)
    e2_json = json.loads((RESULTS_DIR / "e2_unified_results.json").read_text())

    print("=== [E3.1] Computing TRIPOD+AI Case-vs-Control Baseline Cohort Table ===", flush=True)
    baseline_table, pat_df = build_tripod_baseline_table()

    print("=== [E3.2] Computing Clinical Predictor-Level Attribution (Integrated Gradients + LightGBM Gain) ===", flush=True)
    attribution = compute_predictor_attribution(device)

    print("=== [E3.3] Computing Active-Visit Imputed-Entry Gate Interpretability Table ===", flush=True)
    gate_interp = compute_gate_interpretability_v2(device)

    print("=== [E3.4] Computing Subgroup Fairness & Proxy-Exclusion Audit ===", flush=True)
    fairness = compute_subgroup_fairness_audit(pat_df, oof_store)

    print("=== [E3.5] Computing Epistemic Uncertainty Benchmarks & DCA CIs / Referral Volumes ===", flush=True)
    unc_dca = compute_uncertainty_and_dca_benchmarks(oof_store, e2_json)

    print("=== [E3.6] Computing Negative (Frozen vs Refitted) & Positive (80% Glycemic Capture) Shift Audits ===", flush=True)
    shifts = compute_shift_audits(device, oof_store, e2_json)

    out = {
        "wall_time_sec": round(time.time() - t0, 2),
        "tripod_baseline_characteristics": baseline_table,
        "predictor_attribution": attribution,
        "gate_interpretability": gate_interp,
        "subgroup_fairness": fairness,
        "proxy_exclusion_45feat_summary": e2_json["models"]["fairness_no_proxy_45"]["summary"],
        "uncertainty_benchmark": unc_dca["uncertainty_benchmark"],
        "dca_table": unc_dca["dca_table"],
        "shift_audits": shifts,
    }
    out_p = RESULTS_DIR / "e3_clinical_fairness_shift_audits.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n--- Top 6 UA-TCN-PC Integrated Gradients Predictors ---")
    for r in attribution["top15_uatcn_ig"][:6]:
        print(f"  {r['feature']:26s} | UA-TCN-PC IG={r['uatcn_ig_share_pct']:5.2f}% | LightGBM Gain={r['lightgbm_gain_share_pct']:5.2f}%")
    print("\n--- Gate Interpretability (Active-Visit Imputed Entries) ---")
    for r in gate_interp["highlighted_features"][:7]:
        print(f"  {r['feature']:22s} | Miss={r['active_missing_pct']:6.2f}% | nat_Sig={str(r['nat_imputed_sigma_imp']):>6s} nat_G={str(r['nat_imputed_g_imp']):>6s} | m20_Sig={r['mask20_imputed_sigma_imp']:.4f} m20_G={r['mask20_imputed_g_imp']:.4f}")
    print("\n--- Uncertainty Misclassification Detection Benchmark ---")
    for b in unc_dca["uncertainty_benchmark"]["benchmarks"]:
        print(f"  {b['score_name']:52s} | AUROC={b['error_detection_auroc']:.4f} {b['auroc_ci95']} | AUPRC={b['error_detection_auprc']:.4f}")
    print(f"\nSaved E3 audits to {out_p} in {out['wall_time_sec']}s [PASS]")


if __name__ == "__main__":
    main()
