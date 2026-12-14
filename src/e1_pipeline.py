"""Cohort symmetrization (Tin >= 2), 48-predictor schema, precision-weighted ridge CP
completion with empirical-Bayes ultra-sparse variance flooring, and padding-masked
UA-TCN-PC model definitions."""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

SRC_DIR = Path(__file__).resolve().parent
REPO_ROOT = SRC_DIR.parent
RAW_CSV = Path(os.environ.get("UA_TCN_RAW_CSV", REPO_ROOT / "data" / "raw" / "uci_diabetes" / "diabetic_data.csv"))
OUTPUT_DIR = Path(os.environ.get("UA_TCN_OUTPUT_DIR", REPO_ROOT / "outputs"))
FOLDS_DIR = OUTPUT_DIR / "data_folds"
RESULTS_DIR = OUTPUT_DIR / "results"

CONTINUOUS_COLS = [
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
]

# Note: 'readmitted' is STRICTLY EXCLUDED
ORDINAL_MAPS = {
    "A1Cresult": {"Norm": 0.0, ">7": 1.0, ">8": 2.0},
    "max_glu_serum": {"Norm": 0.0, ">200": 1.0, ">300": 2.0},
    "age": {
        "[0-10)": 0.0, "[10-20)": 1.0, "[20-30)": 2.0, "[30-40)": 3.0,
        "[40-50)": 4.0, "[50-60)": 5.0, "[60-70)": 6.0, "[70-80)": 7.0,
        "[80-90)": 8.0, "[90-100)": 9.0,
    },
    "weight": {
        "[0-25)": 0.0, "[25-50)": 1.0, "[50-75)": 2.0, "[75-100)": 3.0,
        "[100-125)": 4.0, "[125-150)": 5.0, "[150-175)": 6.0,
        "[175-200)": 7.0, ">200": 8.0,
    },
    "change": {"No": 0.0, "Ch": 1.0},
    "diabetesMed": {"No": 0.0, "Yes": 1.0},
}

# 21 active diabetes medications (100%-constant 'examide' and 'citoglipton' excluded -> exact 48 features)
MED_COLS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "insulin", "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
]
for _mc in MED_COLS:
    ORDINAL_MAPS[_mc] = {"No": 0.0, "Down": 1.0, "Steady": 2.0, "Up": 3.0}

COMORBIDITY_COLS = [
    "comorb_nephropathy",
    "comorb_neuropathy",
    "comorb_dm_vascular_acute",
    "comorb_hypertension",
    "comorb_dyslipidemia",
    "comorb_cvd",
]

NOMINAL_ADMIN_COLS = [
    "race",
    "gender",
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
    "payer_code",
    "medical_specialty",
]

FEATURE_COLS_48 = CONTINUOUS_COLS + list(ORDINAL_MAPS.keys()) + COMORBIDITY_COLS + NOMINAL_ADMIN_COLS
assert len(FEATURE_COLS_48) == 48, f"Expected 48 features, got {len(FEATURE_COLS_48)}"
assert "readmitted" not in FEATURE_COLS_48


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def is_ophthalmic_dr_icd9(val) -> bool:
    """Detect ICD-9 250.5x or 3-digit truncated 362 / 362.0x retinal codes."""
    if pd.isna(val):
        return False
    s = str(val).strip()
    return s.startswith("250.5") or s == "362" or s.startswith("362.0")


def is_specific_2505_subcode(val) -> bool:
    """Detect type/acuity-specified 250.51, 250.52, 250.53 or co-coded 362."""
    if pd.isna(val):
        return False
    s = str(val).strip()
    return s in ("250.51", "250.52", "250.53", "362") or s.startswith("362.0")


def is_362_code(val) -> bool:
    if pd.isna(val):
        return False
    s = str(val).strip()
    return s == "362" or s.startswith("362.0")


def _parse_icd9_num(s: str) -> float:
    try:
        return float(s)
    except ValueError:
        return -1.0


def extract_comorbidity_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Derive 6 explicit clinical comorbidity indicators from non-DR diag_1..diag_3 (NaN if all 3 missing)."""
    d1 = df["diag_1"].astype(str).str.strip()
    d2 = df["diag_2"].astype(str).str.strip()
    d3 = df["diag_3"].astype(str).str.strip()
    missing_toks = {"?", "", "nan", "None"}
    all_miss = d1.isin(missing_toks) & d2.isin(missing_toks) & d3.isin(missing_toks)

    def _any(pred) -> np.ndarray:
        m = (d1.apply(pred) | d2.apply(pred) | d3.apply(pred)).astype(np.float32).values
        m[all_miss.values] = np.nan
        return m

    out = df.copy()
    out["comorb_nephropathy"] = _any(lambda s: s.startswith("250.4") or (580.0 <= _parse_icd9_num(s) < 590.0))
    out["comorb_neuropathy"] = _any(lambda s: s.startswith("250.6") or (354.0 <= _parse_icd9_num(s) < 358.0))
    out["comorb_dm_vascular_acute"] = _any(
        lambda s: s.startswith(("250.1", "250.2", "250.3", "250.7", "250.8"))
        or (440.0 <= _parse_icd9_num(s) < 449.0)
    )
    out["comorb_hypertension"] = _any(lambda s: 401.0 <= _parse_icd9_num(s) < 406.0)
    out["comorb_dyslipidemia"] = _any(lambda s: 272.0 <= _parse_icd9_num(s) < 273.0)
    out["comorb_cvd"] = _any(
        lambda s: (390.0 <= _parse_icd9_num(s) < 401.0) or (410.0 <= _parse_icd9_num(s) < 440.0)
    )
    return out


def icd9_broad_chapter(val) -> str:
    if pd.isna(val):
        return "__MISSING__"
    s = str(val).strip()
    if s in ("?", "", "nan", "None"):
        return "__MISSING__"
    if s.startswith("V"):
        return "V_code"
    if s.startswith("E"):
        return "E_code"
    code = _parse_icd9_num(s)
    if code < 0:
        return "Other"
    if 250.0 <= code < 251.0:
        return "Diabetes_nonDR"
    if 390 <= code <= 459 or code == 785:
        return "Circulatory"
    if 460 <= code <= 519 or code == 786:
        return "Respiratory"
    if 520 <= code <= 579 or code == 787:
        return "Digestive"
    if 580 <= code <= 629 or code == 788:
        return "Genitourinary"
    if 800 <= code <= 999:
        return "Injury"
    if 710 <= code <= 739:
        return "Musculoskeletal"
    if 140 <= code <= 239:
        return "Neoplasms"
    return "Other"


def build_symmetrized_cohort(max_t: int = 12, match_control_cutoffs: bool = False, seed: int = 42):
    """Build strictly symmetric Tin >= 2 (t_onset >= 3) pre-cutoff cohort."""
    df_raw = pd.read_csv(RAW_CSV, low_memory=False)
    raw_encounters = int(len(df_raw))
    raw_patients = int(df_raw["patient_nbr"].nunique())

    df = df_raw.sort_values(["patient_nbr", "encounter_id"]).reset_index(drop=True)
    diag_cols = ["diag_1", "diag_2", "diag_3"]

    df["_has_dr"] = (
        df["diag_1"].apply(is_ophthalmic_dr_icd9)
        | df["diag_2"].apply(is_ophthalmic_dr_icd9)
        | df["diag_3"].apply(is_ophthalmic_dr_icd9)
    )
    df["_has_spec2505"] = (
        df["diag_1"].apply(is_specific_2505_subcode)
        | df["diag_2"].apply(is_specific_2505_subcode)
        | df["diag_3"].apply(is_specific_2505_subcode)
    )
    df["_has_362"] = (
        df["diag_1"].apply(is_362_code)
        | df["diag_2"].apply(is_362_code)
        | df["diag_3"].apply(is_362_code)
    )

    # Step 1: Longitudinal eligibility T >= 3
    df = df[df.groupby("patient_nbr")["encounter_id"].transform("count") >= 3].copy()
    n_pat_t3 = int(df["patient_nbr"].nunique())
    n_enc_t3 = int(len(df))

    df["_t"] = df.groupby("patient_nbr").cumcount() + 1
    df["_T"] = df.groupby("patient_nbr")["encounter_id"].transform("count")

    # Step 2: Exclude prevalent/early ophthalmic coding at t=1 OR t=2
    # so EVERY eligible patient is DR-free across at least 2 baseline visits (Tin >= 2)
    t1_dr_pids = set(df.loc[(df["_t"] == 1) & df["_has_dr"], "patient_nbr"].unique())
    t2_dr_pids = set(df.loc[(df["_t"] == 2) & df["_has_dr"], "patient_nbr"].unique()) - t1_dr_pids
    early_dr_pids = t1_dr_pids | t2_dr_pids
    df = df[~df["patient_nbr"].isin(early_dr_pids)].copy()

    onset_map = df[df["_has_dr"]].groupby("patient_nbr")["_t"].min().to_dict()
    df["_t_onset"] = df["patient_nbr"].map(onset_map)
    df["_y"] = df["_t_onset"].notna().astype(int)

    # Identify endpoint sub-phenotypes at onset visit
    onset_rows = df[df["_y"] == 1].copy()
    onset_rows = onset_rows[onset_rows["_t"] == onset_rows["_t_onset"]]
    spec_pids = set(onset_rows.loc[onset_rows["_has_spec2505"], "patient_nbr"].unique())
    code362_pids = set(onset_rows.loc[onset_rows["_has_362"], "patient_nbr"].unique())

    if not match_control_cutoffs:
        df["_cutoff_t"] = np.where(df["_y"] == 1, df["_t_onset"] - 1, df["_T"] - 1).astype(int)
    else:
        # Sensitivity Cohort A: Match marginal control cutoff t_cut in [2, T-1] to empirical case (t_onset - 1)
        # distribution via descending-length bucket allocation so Tin_full AUROC == 0.50 (zero length separation!)
        rng = np.random.default_rng(seed)
        case_tins = (onset_rows["_t_onset"].values - 1).astype(int)
        pat_T = df.groupby("patient_nbr")["_T"].first()
        pat_y = df.groupby("patient_nbr")["_y"].first()
        pat_ton = df.groupby("patient_nbr")["_t_onset"].first()

        cut_map = {}
        ctrl_maxc = {}
        for pid, yv in pat_y.items():
            if yv == 1:
                cut_map[pid] = int(pat_ton[pid] - 1)
            else:
                ctrl_maxc[pid] = int(pat_T[pid] - 1)

        unassigned = set(ctrl_maxc.keys())
        n_ctrl = len(unassigned)
        n_case = len(case_tins)
        val_counts = pd.Series(case_tins).value_counts().sort_index(ascending=False)
        carry = 0
        for t_len, c_cnt in val_counts.items():
            t_len = int(t_len)
            if t_len <= 2:
                break
            target = int(round(n_ctrl * float(c_cnt) / float(n_case))) + carry
            elig = sorted([pid for pid in unassigned if ctrl_maxc[pid] >= t_len])
            take = min(target, len(elig))
            if take > 0:
                chosen = rng.choice(elig, size=take, replace=False)
                for pid in chosen:
                    cut_map[int(pid)] = t_len
                    unassigned.remove(int(pid))
            carry = max(0, target - take)
        for pid in unassigned:
            cut_map[int(pid)] = 2
        df["_cutoff_t"] = df["patient_nbr"].map(cut_map).astype(int)

    input_df = df[df["_t"] <= df["_cutoff_t"]].copy()

    # Scrub any ophthalmic code (250.5x or 362) from input diag_1..diag_3 and assert zero leakage
    for c in diag_cols:
        mask_dr = input_df[c].apply(is_ophthalmic_dr_icd9)
        input_df.loc[mask_dr, c] = "?"
        assert input_df[c].apply(is_ophthalmic_dr_icd9).sum() == 0

    # Derive explicit clinical comorbidity indicators BEFORE truncation
    input_df = extract_comorbidity_columns(input_df)

    # Full pre-cutoff sequence length Tin before max_t windowing
    tin_full = input_df.groupby("patient_nbr")["_t"].count()

    # Retain up to max_t most recent pre-cutoff encounters per patient
    input_df["_rev_rank"] = input_df.groupby("patient_nbr")["_t"].rank(ascending=False, method="first")
    input_df = input_df[input_df["_rev_rank"] <= max_t].copy()
    input_df["_len_i"] = input_df.groupby("patient_nbr")["_t"].transform("count")
    input_df["_pos_in_seq"] = input_df.groupby("patient_nbr").cumcount()  # 0 .. len_i - 1
    # Right-aligned (cutoff-aligned) slot index: most recent pre-cutoff visit lands at max_t - 1
    input_df["_t_idx_right"] = (max_t - input_df["_len_i"] + input_df["_pos_in_seq"]).astype(int)
    # Left-aligned slot index (for Ablation e): earliest retained visit lands at 0
    input_df["_t_idx_left"] = input_df["_pos_in_seq"].astype(int)

    patients = (
        input_df.groupby("patient_nbr", sort=True)
        .agg(
            y=("_y", "first"),
            T_total=("_T", "first"),
            t_onset=("_t_onset", "first"),
            cutoff_t=("_cutoff_t", "first"),
            Tin_windowed=("_len_i", "first"),
            race=("race", "last"),
            gender=("gender", "last"),
            age=("age", "last"),
            payer_code=("payer_code", "last"),
        )
        .reset_index()
    )
    patients["Tin_full"] = patients["patient_nbr"].map(tin_full).astype(int)
    patients["y_spec2505"] = patients["patient_nbr"].isin(spec_pids).astype(int)
    patients["y_362_cocoded"] = patients["patient_nbr"].isin(code362_pids).astype(int)

    # SYMMETRIC COHORT ASSERTIONS: min(Tin) >= 2 for both classes & Tin cannot separate y=1 from y=0
    min_tin_pos = int(patients.loc[patients["y"] == 1, "Tin_full"].min())
    min_tin_neg = int(patients.loc[patients["y"] == 0, "Tin_full"].min())
    assert min_tin_pos >= 2 and min_tin_neg >= 2, f"Symmetric cohort violation: min Tin pos={min_tin_pos}, neg={min_tin_neg}"
    tin_auc = float(roc_auc_score(patients["y"], patients["Tin_full"]))
    assert 0.42 <= tin_auc <= 0.58, f"Symmetric cohort violation: Tin AUROC={tin_auc:.4f} separates classes!"

    flow = {
        "raw_total_encounters": raw_encounters,
        "raw_unique_patients": raw_patients,
        "patients_T_ge_3": n_pat_t3,
        "encounters_T_ge_3": n_enc_t3,
        "excluded_t1_ophthalmic_patients": len(t1_dr_pids),
        "excluded_t2_ophthalmic_patients": len(t2_dr_pids),
        "total_excluded_early_ophthalmic_patients": len(early_dr_pids),
        "final_symmetrized_patients": int(len(patients)),
        "final_input_encounters": int(len(input_df)),
        "positive_cases": int(patients["y"].sum()),
        "positive_specific_25051_53_or_362": int(patients["y_spec2505"].sum()),
        "positive_362_cocoded": int(patients["y_362_cocoded"].sum()),
        "positive_unspecified_25050_only": int(patients["y"].sum() - patients["y_spec2505"].sum()),
        "negative_controls": int((patients["y"] == 0).sum()),
        "prevalence": round(float(patients["y"].mean()), 6),
        "min_Tin_cases": min_tin_pos,
        "min_Tin_controls": min_tin_neg,
        "median_Tin_cases": float(patients.loc[patients["y"] == 1, "Tin_full"].median()),
        "median_Tin_controls": float(patients.loc[patients["y"] == 0, "Tin_full"].median()),
        "Tin_alone_auroc": round(tin_auc, 5),
        "Tin_neg_alone_auprc": round(float(average_precision_score(patients["y"], -patients["Tin_full"])), 5),
        "match_control_cutoffs": match_control_cutoffs,
    }
    return input_df, patients, flow


def encode_fold_tensors_v2(
    input_df: pd.DataFrame,
    train_pids: np.ndarray,
    val_pids: np.ndarray,
    max_t: int = 12,
    alignment: str = "right",
    feature_mode: str = "comorbidity_48",
):
    """Fold-isolated tensor encoding supporting:
      - alignment in {'right', 'left'}
      - feature_mode in {'comorbidity_48', 'broad_chapter_48', 'no_proxy_45'}
    """
    assert alignment in ("right", "left")
    assert feature_mode in ("comorbidity_48", "broad_chapter_48", "no_proxy_45")

    if feature_mode == "comorbidity_48":
        feature_cols = list(FEATURE_COLS_48)
        nominal_cols = list(NOMINAL_ADMIN_COLS)
    elif feature_mode == "no_proxy_45":
        # Proxy-exclusion sensitivity: exclude race, payer_code, medical_specialty
        excluded = {"race", "payer_code", "medical_specialty"}
        feature_cols = [c for c in FEATURE_COLS_48 if c not in excluded]
        nominal_cols = [c for c in NOMINAL_ADMIN_COLS if c not in excluded]
    else:
        # Ablation (f): replace 6 explicit comorbidities with 3 broad ICD-9 chapters + 3 slot-count/nonDR indicators (still 48, readmitted still excluded!)
        med_broad = MED_COLS + ["examide", "citoglipton"]  # 23 meds + 8 cont + 6 ord + 7 admin + 3 diag + 1 nonDR = 48? Let's use 22 + 3 diag = 47?
        # Exact 48 without readmitted: 8 cont + 6 ord + 24? No: 8 cont + 6 ord + 21 meds + 7 admin + 3 broad diag_1..3 + 3 diag-present indicators = 48!
        feature_cols = (
            CONTINUOUS_COLS
            + list(ORDINAL_MAPS.keys())
            + ["diag_1", "diag_2", "diag_3", "diag1_nonDR_dm", "diag2_nonDR_dm", "diag3_nonDR_dm"]
            + NOMINAL_ADMIN_COLS
        )
        nominal_cols = NOMINAL_ADMIN_COLS + ["diag_1", "diag_2", "diag_3"]
    assert "readmitted" not in feature_cols

    cont_idx = [i for i, c in enumerate(feature_cols) if c in CONTINUOUS_COLS]
    ord_cat_idx = [i for i, c in enumerate(feature_cols) if c not in CONTINUOUS_COLS]

    train_set = set(train_pids.tolist())
    tr_df = input_df[input_df["patient_nbr"].isin(train_set)]

    nominal_maps = {}
    for c in nominal_cols:
        if c in ("diag_1", "diag_2", "diag_3"):
            vals = tr_df[c].apply(icd9_broad_chapter)
        else:
            vals = tr_df[c].astype(str).str.strip()
        vals = vals[~vals.isin(["?", "nan", "None", "__MISSING__", ""])]
        counts = vals.value_counts()
        nominal_maps[c] = {k: float(i) for i, k in enumerate(counts.index)}

    t_col = "_t_idx_right" if alignment == "right" else "_t_idx_left"

    def _to_tensor(pids: np.ndarray):
        pid_to_i = {p: i for i, p in enumerate(pids)}
        N, M, T = len(pids), len(feature_cols), max_t
        X_raw = np.full((N, M, T), np.nan, dtype=np.float32)
        A_visit = np.zeros((N, T), dtype=np.float32)  # Active visit mask (1 if real encounter, 0 if padded slot)

        sub = input_df[input_df["patient_nbr"].isin(pid_to_i)].copy()
        i_idx = sub["patient_nbr"].map(pid_to_i).values
        t_idx = sub[t_col].values.astype(int)
        A_visit[i_idx, t_idx] = 1.0

        for m, col in enumerate(feature_cols):
            if col in CONTINUOUS_COLS:
                vals = pd.to_numeric(sub[col], errors="coerce").values.astype(np.float32)
            elif col in ORDINAL_MAPS:
                vals = sub[col].astype(str).str.strip().map(ORDINAL_MAPS[col]).values.astype(np.float32)
            elif col in COMORBIDITY_COLS:
                vals = sub[col].values.astype(np.float32)
            elif col in ("diag1_nonDR_dm", "diag2_nonDR_dm", "diag3_nonDR_dm"):
                dcol = f"diag_{col[4]}"
                s = sub[dcol].astype(str).str.strip()
                v = s.str.startswith("250").astype(np.float32).values
                v[s.isin(["?", "", "nan", "None"]).values] = np.nan
                vals = v
            else:
                nmap = nominal_maps[col]
                if col in ("diag_1", "diag_2", "diag_3"):
                    s = sub[col].apply(icd9_broad_chapter)
                else:
                    s = sub[col].astype(str).str.strip()
                vals = s.map(nmap).values.astype(np.float32)
            X_raw[i_idx, m, t_idx] = vals

        W = (~np.isnan(X_raw)).astype(np.float32)
        return X_raw, W, A_visit

    X_tr_raw, W_tr, A_tr = _to_tensor(train_pids)
    X_va_raw, W_va, A_va = _to_tensor(val_pids)

    means = np.zeros(len(feature_cols), dtype=np.float32)
    stds = np.ones(len(feature_cols), dtype=np.float32)
    miss_rates_tr = np.zeros(len(feature_cols), dtype=np.float32)
    n_active_tr = float(A_tr.sum())

    for m in range(len(feature_cols)):
        obs = X_tr_raw[:, m, :][W_tr[:, m, :] > 0]
        miss_rates_tr[m] = 1.0 - (float(len(obs)) / max(n_active_tr, 1.0))
        if len(obs) > 0:
            means[m] = float(np.mean(obs))
            s = float(np.std(obs))
            stds[m] = s if s > 1e-6 else 1.0

    X_tr = np.where(W_tr > 0, (X_tr_raw - means[None, :, None]) / stds[None, :, None], 0.0).astype(np.float32)
    X_va = np.where(W_va > 0, (X_va_raw - means[None, :, None]) / stds[None, :, None], 0.0).astype(np.float32)

    meta = {
        "feature_cols": feature_cols,
        "continuous_idx": cont_idx,
        "ordinal_cat_idx": ord_cat_idx,
        "means": means.tolist(),
        "stds": stds.tolist(),
        "train_active_missing_rate": miss_rates_tr.tolist(),
        "alignment": alignment,
        "feature_mode": feature_mode,
    }
    return X_tr, W_tr, A_tr, X_va, W_va, A_va, meta


class PrecisionWeightedCPMember:
    """Precision-weighted L2/rank-regularized CP member with active-visit padding masks and EB variance floor:
      - Normal equations explicitly use squared weights w_tilde^2 scaled by inverse channel
        residual variance 1 / sigma_als_m^2 so Eq.(1)-(4) are 100% algebraically consistent.
      - Posterior predictive imputation variance combines irreducible empirical-Bayes channel
        residual variance sigma_eb_m^2, patient-factor posterior leverage k_{m,t}^T H_i^{-1} k_{m,t},
        and an empirical-Bayes ultra-sparse feature-factor prior floor so >95%-missing features
        (e.g., weight) never collapse below dense or moderately sparse features.
      - Strictly zeros X_hat and Sigma_imp on inactive padded visit slots (A_visit == 0).
    """

    def __init__(
        self,
        cont_idx: list[int],
        disc_idx: list[int],
        rank: int = 16,
        reg_cont: float = 0.22,
        reg_disc: float = 0.28,
        rank_slope: float = 1.2,
        disc_obs_weight: float = 1.05,
        n_iter: int = 25,
        init_noise: float = 0.045,
        boot_noise: float = 0.10,
        prior_var: float = 1.25,
        eb_pseudo_count: float = 250.0,
        als_var_floor: float = 0.50,
        anchor_seed: int = 777,
        seed: int = 42,
    ):
        self.cont_idx = cont_idx
        self.disc_idx = disc_idx
        self.rank = rank
        self.reg_cont = reg_cont
        self.reg_disc = reg_disc
        self.rank_slope = rank_slope
        self.disc_obs_weight = disc_obs_weight
        self.n_iter = n_iter
        self.init_noise = init_noise
        self.boot_noise = boot_noise
        self.prior_var = prior_var
        self.eb_pseudo_count = eb_pseudo_count
        self.als_var_floor = als_var_floor
        self.anchor_seed = anchor_seed
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _reg_diag(self, base_reg: float) -> torch.Tensor:
        r_grid = torch.linspace(0.0, 1.0, self.rank, device=self.device, dtype=torch.float32)
        return torch.diag(base_reg * (1.0 + self.rank_slope * r_grid))

    def _solve_mode(self, X_mat: torch.Tensor, P_mat: torch.Tensor, KR: torch.Tensor, reg_mat: torch.Tensor):
        """Solve (KR^T diag(P_i) KR + reg) f_i = KR^T (P_i * x_i), where P_i = w_tilde_i^2 / sigma_als_m^2."""
        weighted_KR = P_mat.unsqueeze(-1) * KR.unsqueeze(0)
        G = torch.bmm(weighted_KR.transpose(1, 2), KR.unsqueeze(0).expand(X_mat.shape[0], -1, -1))
        G = G + (reg_mat.unsqueeze(0) if reg_mat.dim() == 2 else reg_mat)
        rhs = torch.bmm(weighted_KR.transpose(1, 2), X_mat.unsqueeze(-1))
        sol = torch.linalg.solve(G, rhs).squeeze(-1)
        return sol, G

    def _estimate_eb_variance(
        self, X: torch.Tensor, X_hat: torch.Tensor, W: torch.Tensor, n_obs_m: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sq_res = (X - X_hat).pow(2) * W
        # Winsorize extreme heavy-tailed continuous outliers (> 3 SD) when estimating noise scale
        sq_res_cap = sq_res.clone()
        sq_res_cap[:, self.cont_idx, :] = sq_res_cap[:, self.cont_idx, :].clamp(max=9.0)
        emp_var = sq_res_cap.sum(dim=(0, 2)) / n_obs_m.clamp(min=1.0)
        alpha_eb = (n_obs_m / (n_obs_m + self.eb_pseudo_count)).clamp(0.0, 1.0)
        sigma_eb_sq = (alpha_eb * emp_var + (1.0 - alpha_eb) * self.prior_var).clamp(min=1e-3, max=2.5).detach()
        sigma_als_sq = sigma_eb_sq.clamp(min=self.als_var_floor, max=2.5).detach()
        return sigma_eb_sq, sigma_als_sq

    def fit_transform(
        self, X_np: np.ndarray, W_np: np.ndarray, A_np: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        N, M, T = X_np.shape
        R = self.rank
        X = torch.tensor(X_np, device=self.device, dtype=torch.float32)
        W = torch.tensor(W_np, device=self.device, dtype=torch.float32)
        A = torch.tensor(A_np, device=self.device, dtype=torch.float32)  # (N, T)

        self.disc_min = torch.zeros(M, device=self.device)
        self.disc_max = torch.zeros(M, device=self.device)
        for m in self.disc_idx:
            obs = X[:, m, :][W[:, m, :] > 0]
            if len(obs) > 0:
                self.disc_min[m] = obs.min()
                self.disc_max[m] = obs.max()

        # Per-feature active-visit missingness fraction mu_miss_m in [0, 1]
        n_active = A.sum().clamp(min=1.0)
        n_obs_m = W.sum(dim=(0, 2))
        self.miss_frac_m = (1.0 - (n_obs_m / n_active)).clamp(0.0, 1.0)

        anchor_gen = torch.Generator(device=self.device).manual_seed(self.anchor_seed)
        mem_gen = torch.Generator(device=self.device).manual_seed(self.seed)
        A_fac = 0.08 * torch.randn((N, R), generator=anchor_gen, device=self.device) + self.init_noise * torch.randn(
            (N, R), generator=mem_gen, device=self.device
        )
        B_fac = 0.08 * torch.randn((M, R), generator=anchor_gen, device=self.device) + self.init_noise * torch.randn(
            (M, R), generator=mem_gen, device=self.device
        )
        C_fac = 0.08 * torch.randn((T, R), generator=anchor_gen, device=self.device) + self.init_noise * torch.randn(
            (T, R), generator=mem_gen, device=self.device
        )

        # Amplitude weight w_tilde; squared weight w_tilde^2 enters normal equations
        W_tilde = W.clone()
        W_tilde[:, self.disc_idx, :] *= self.disc_obs_weight
        if self.boot_noise > 0:
            jitter = 1.0 + self.boot_noise * torch.randn(W.shape, generator=mem_gen, device=self.device)
            W_tilde = W_tilde * jitter.clamp(0.75, 1.25)
        W_sq = W_tilde.pow(2)

        reg_patient = self._reg_diag(0.5 * (self.reg_cont + self.reg_disc))
        reg_time = self._reg_diag(0.5 * (self.reg_cont + self.reg_disc))
        reg_feat = torch.zeros((M, R, R), device=self.device, dtype=torch.float32)
        reg_feat[self.cont_idx] = self._reg_diag(self.reg_cont)
        reg_feat[self.disc_idx] = self._reg_diag(self.reg_disc)

        # Initialize ALS variance scale to 1.0 on standardized channels, refine midway (iter 15)
        sigma_als_sq = torch.ones(M, device=self.device, dtype=torch.float32)

        X_0 = X.reshape(N, M * T)
        X_1 = X.permute(1, 0, 2).reshape(M, N * T)
        X_2 = X.permute(2, 0, 1).reshape(T, N * M)

        for it in range(self.n_iter):
            P = W_sq / sigma_als_sq[None, :, None]
            P_0 = P.reshape(N, M * T)
            P_1 = P.permute(1, 0, 2).reshape(M, N * T)
            P_2 = P.permute(2, 0, 1).reshape(T, N * M)

            KR_BC = (B_fac[:, None, :] * C_fac[None, :, :]).reshape(M * T, R)
            A_fac, _ = self._solve_mode(X_0, P_0, KR_BC, reg_patient)

            KR_AC = (A_fac[:, None, :] * C_fac[None, :, :]).reshape(N * T, R)
            B_fac, _ = self._solve_mode(X_1, P_1, KR_AC, reg_feat)

            KR_AB = (A_fac[:, None, :] * B_fac[None, :, :]).reshape(N * M, R)
            C_fac, _ = self._solve_mode(X_2, P_2, KR_AB, reg_time)

            na = A_fac.norm(dim=0).clamp(min=1e-5)
            nb = B_fac.norm(dim=0).clamp(min=1e-5)
            nc = C_fac.norm(dim=0).clamp(min=1e-5)
            sc = (na * nb * nc).pow(1.0 / 3.0)
            A_fac, B_fac, C_fac = A_fac * (sc / na), B_fac * (sc / nb), C_fac * (sc / nc)

            if it == 14:
                xh_mid = torch.einsum("nr,mr,tr->nmt", A_fac, B_fac, C_fac)
                _, sigma_als_sq = self._estimate_eb_variance(X, xh_mid, W, n_obs_m)

        # Final precision-weighted patient projection & EB residual scale
        xh_raw = torch.einsum("nr,mr,tr->nmt", A_fac, B_fac, C_fac)
        for m in self.disc_idx:
            xh_raw[:, m, :] = xh_raw[:, m, :].clamp(self.disc_min[m], self.disc_max[m])
        self.sigma_eb_sq, self.sigma_als_sq = self._estimate_eb_variance(X, xh_raw, W, n_obs_m)

        # Ultra-sparse feature-factor prior variance floor for unobserved entries (prevents ultra-sparse variance collapse):
        # 0% missing -> 0.0; 85% missing (A1C) -> ~0.72; 94% missing (max_glu) -> ~1.23; 99.6% missing (weight) -> ~4.0
        self.sparse_prior_floor_m = (
            self.prior_var * self.miss_frac_m.pow(4) * (1.0 + (self.eb_pseudo_count / (n_obs_m + 50.0)))
        ).detach()

        P_final = (W_sq / self.sigma_als_sq[None, :, None]).reshape(N, M * T)
        KR_BC = (B_fac[:, None, :] * C_fac[None, :, :]).reshape(M * T, R)
        A_fac, G_A = self._solve_mode(X_0, P_final, KR_BC, reg_patient)
        X_hat = torch.einsum("nr,mr,tr->nmt", A_fac, B_fac, C_fac)
        for m in self.disc_idx:
            X_hat[:, m, :] = X_hat[:, m, :].clamp(self.disc_min[m], self.disc_max[m])

        self.B = B_fac.detach()
        self.C = C_fac.detach()
        self.reg_patient = reg_patient.detach()

        # Exact Bayesian linear predictive error variance:
        # Var(X_{i,m,t} | D_i) = sigma_eb_m^2 + (sigma_eb_m^2 / sigma_als_m^2) * k_{m,t}^T H_i^{-1} k_{m,t} + sparse_floor_m
        G_inv = torch.linalg.inv(G_A)
        lev = torch.einsum("mr,nrs,ms->nm", KR_BC, G_inv, KR_BC).reshape(N, M, T).clamp(min=0.0)
        var_scale = (self.sigma_eb_sq / self.sigma_als_sq)[None, :, None]
        post_var = self.sigma_eb_sq[None, :, None] + var_scale * lev + (1.0 - W) * self.sparse_prior_floor_m[None, :, None]

        # Active-visit padding mask: strictly zero inactive padded visits (A_visit == 0)
        active_3d = A.unsqueeze(1)
        X_hat = X_hat * active_3d
        post_var = post_var * active_3d
        return X_hat.detach().cpu().numpy(), post_var.detach().cpu().numpy()

    def transform(
        self, X_np: np.ndarray, W_np: np.ndarray, A_np: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        N, M, T = X_np.shape
        R = self.rank
        X = torch.tensor(X_np, device=self.device, dtype=torch.float32)
        W = torch.tensor(W_np, device=self.device, dtype=torch.float32)
        A = torch.tensor(A_np, device=self.device, dtype=torch.float32)

        W_tilde = W.clone()
        W_tilde[:, self.disc_idx, :] *= self.disc_obs_weight
        P_val = (W_tilde.pow(2) / self.sigma_als_sq[None, :, None]).reshape(N, M * T)

        KR_BC = (self.B[:, None, :] * self.C[None, :, :]).reshape(M * T, R)
        A_val, G_val = self._solve_mode(X.reshape(N, M * T), P_val, KR_BC, self.reg_patient)
        X_hat = torch.einsum("nr,mr,tr->nmt", A_val, self.B, self.C)
        for m in self.disc_idx:
            X_hat[:, m, :] = X_hat[:, m, :].clamp(self.disc_min[m], self.disc_max[m])

        G_inv = torch.linalg.inv(G_val)
        lev = torch.einsum("mr,nrs,ms->nm", KR_BC, G_inv, KR_BC).reshape(N, M, T).clamp(min=0.0)
        var_scale = (self.sigma_eb_sq / self.sigma_als_sq)[None, :, None]
        post_var = self.sigma_eb_sq[None, :, None] + var_scale * lev + (1.0 - W) * self.sparse_prior_floor_m[None, :, None]

        active_3d = A.unsqueeze(1)
        X_hat = X_hat * active_3d
        post_var = post_var * active_3d
        return X_hat.detach().cpu().numpy(), post_var.detach().cpu().numpy()


def fit_ensemble_cp_v2(
    X_tr: np.ndarray,
    W_tr: np.ndarray,
    A_tr: np.ndarray,
    cont_idx: list[int],
    ord_cat_idx: list[int],
    K: int = 5,
    rank: int = 16,
    n_iter: int = 25,
    base_seed: int = 42,
    deterministic: bool = False,
):
    members = []
    tr_preds, tr_pvars = [], []
    for k in range(K):
        cp = PrecisionWeightedCPMember(
            cont_idx=cont_idx,
            disc_idx=ord_cat_idx,
            rank=rank,
            n_iter=n_iter,
            init_noise=0.0 if deterministic else 0.045,
            boot_noise=0.0 if deterministic else 0.10,
            anchor_seed=777 + base_seed,
            seed=base_seed + k * 101,
        )
        xh, pv = cp.fit_transform(X_tr, W_tr, A_tr)
        assert np.isfinite(xh).all() and np.isfinite(pv).all()
        members.append(cp)
        tr_preds.append(xh)
        tr_pvars.append(pv)

    tr_stack = np.stack(tr_preds, axis=0)
    tr_pvar_mean = np.mean(np.stack(tr_pvars, axis=0), axis=0)
    tr_var = (np.var(tr_stack, axis=0, ddof=1) + 0.5 * tr_pvar_mean) if K > 1 else (0.5 * tr_pvar_mean)
    tr_var = tr_var * A_tr[:, None, :]
    return members, np.mean(tr_stack, axis=0).astype(np.float32), tr_var.astype(np.float32)


def transform_ensemble_cp_v2(
    members: list[PrecisionWeightedCPMember],
    X_va: np.ndarray,
    W_va: np.ndarray,
    A_va: np.ndarray,
):
    va_preds, va_pvars = [], []
    for cp in members:
        xh, pv = cp.transform(X_va, W_va, A_va)
        assert np.isfinite(xh).all() and np.isfinite(pv).all()
        va_preds.append(xh)
        va_pvars.append(pv)
    va_stack = np.stack(va_preds, axis=0)
    va_pvar_mean = np.mean(np.stack(va_pvars, axis=0), axis=0)
    va_var = (np.var(va_stack, axis=0, ddof=1) + 0.5 * va_pvar_mean) if len(members) > 1 else (0.5 * va_pvar_mean)
    va_var = va_var * A_va[:, None, :]
    return np.mean(va_stack, axis=0).astype(np.float32), va_var.astype(np.float32)


class DilatedTCNBlockMasked(nn.Module):
    """Multi-branch dilated 1D conv block (d in {1,2,4}) that strictly masks inactive padded visits."""

    def __init__(self, in_ch: int, hidden_ch: int = 64, dropout: float = 0.20):
        super().__init__()
        self.proj = nn.Conv1d(in_ch, hidden_ch, kernel_size=1)
        self.b1 = nn.Conv1d(hidden_ch, hidden_ch, kernel_size=3, padding=1, dilation=1)
        self.b2 = nn.Conv1d(hidden_ch, hidden_ch, kernel_size=3, padding=2, dilation=2)
        self.b4 = nn.Conv1d(hidden_ch, hidden_ch, kernel_size=3, padding=4, dilation=4)
        self.fuse = nn.Conv1d(hidden_ch * 3, hidden_ch, kernel_size=1)
        self.norm = nn.GroupNorm(4, hidden_ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, active_mask: torch.Tensor) -> torch.Tensor:
        # x: (B, in_ch, T), active_mask: (B, 1, T)
        h = F.gelu(self.proj(x)) * active_mask
        b1 = F.gelu(self.b1(h)) * active_mask
        b2 = F.gelu(self.b2(h)) * active_mask
        b4 = F.gelu(self.b4(h)) * active_mask
        out = self.fuse(torch.cat([b1, b2, b4], dim=1)) * active_mask
        out = self.drop(F.gelu(self.norm(out))) * active_mask
        return (h + out) * active_mask


class UATCN_PC_V2(nn.Module):
    """UA-TCN-PC architecture with active-visit padding masks:
      - Strictly zeros X_hat, G, TCN activations, and H_skip on padded slots (A_{i,t} == 0).
      - Masks temporal attention logits to -1e9 on padded slots before softmax.
      - Supports all E2 ablations cleanly via flags:
          gate_mode in {'floored', 'none', 'unfloored_exp', 'fixed', 'sigma_free'}
          use_skip: bool (ablate H_skip)
          use_het_noise: bool (ablate s_i=0 deterministic focal loss)
    """

    def __init__(
        self,
        n_features: int = 48,
        hidden_ch: int = 64,
        dropout: float = 0.20,
        gate_mode: str = "floored",
        gate_floor: float = 0.20,
        use_skip: bool = True,
        use_het_noise: bool = True,
    ):
        super().__init__()
        assert gate_mode in ("floored", "none", "unfloored_exp", "fixed", "sigma_free")
        self.n_features = n_features
        self.gate_mode = gate_mode
        self.gate_floor = float(gate_floor)
        self.use_skip = use_skip
        self.use_het_noise = use_het_noise

        if gate_mode == "floored":
            self.W_g = nn.Parameter(-1.0 * torch.ones(1, n_features, 1))
            self.b_g = nn.Parameter(1.5 * torch.ones(1, n_features, 1))
        elif gate_mode == "fixed":
            self.register_buffer("W_g", -1.0 * torch.ones(1, n_features, 1))
            self.register_buffer("b_g", 1.5 * torch.ones(1, n_features, 1))
        elif gate_mode == "unfloored_exp":
            self.alpha_g = nn.Parameter(torch.full((1, n_features, 1), -0.43))

        in_ch = (n_features * 2 + 2) if gate_mode == "sigma_free" else (n_features * 3 + 2)
        self.tcn1 = DilatedTCNBlockMasked(in_ch, hidden_ch, dropout=dropout)
        self.tcn2 = DilatedTCNBlockMasked(hidden_ch, hidden_ch, dropout=dropout)

        if use_skip:
            self.tensor_skip = nn.Sequential(
                nn.Conv1d(n_features * 2 + 2, hidden_ch, kernel_size=1),
                nn.GroupNorm(4, hidden_ch),
            )
        else:
            self.tensor_skip = None

        self.attn_pool = nn.Linear(hidden_ch, 1)
        self.logit_head = nn.Sequential(
            nn.Linear(hidden_ch, hidden_ch // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_ch // 2, 1),
        )
        if use_het_noise:
            self.logvar_head = nn.Sequential(
                nn.Linear(hidden_ch, hidden_ch // 2),
                nn.GELU(),
                nn.Linear(hidden_ch // 2, 1),
            )
            nn.init.constant_(self.logvar_head[-1].bias, -3.0)
        else:
            self.logvar_head = None

    def compute_gate(
        self, sigma_imp: torch.Tensor, w_mask: torch.Tensor, active_mask: torch.Tensor
    ) -> torch.Tensor:
        # active_mask: (B, 1, T)
        if self.gate_mode in ("none", "sigma_free"):
            return torch.ones_like(w_mask) * active_mask
        sigma_sq = (1.0 - w_mask) * torch.clamp(sigma_imp, min=0.0, max=25.0)
        if self.gate_mode == "unfloored_exp":
            g_imp = torch.exp(-F.softplus(self.alpha_g) * sigma_sq)
        else:
            g_imp = self.gate_floor + (1.0 - self.gate_floor) * torch.sigmoid(
                self.W_g * sigma_sq + self.b_g
            )
        g_t = w_mask + (1.0 - w_mask) * g_imp
        return g_t * active_mask

    def forward(
        self,
        x_hat: torch.Tensor,
        sigma_imp: torch.Tensor,
        w_mask: torch.Tensor,
        active_visit: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, _, T = w_mask.shape
        if active_visit is None:
            active_mask = (w_mask.sum(dim=1, keepdim=True) > 0.0).float()
        else:
            active_mask = active_visit.unsqueeze(1) if active_visit.dim() == 2 else active_visit

        x_clean = x_hat * active_mask
        w_clean = w_mask * active_mask
        obs_frac = w_clean.mean(dim=1, keepdim=True) * active_mask
        pos = torch.linspace(0.0, 1.0, T, device=w_mask.device, dtype=w_mask.dtype).view(1, 1, T).expand(B, 1, T)
        visit_pos = pos * active_mask

        if self.gate_mode == "sigma_free":
            x_in = torch.cat([x_clean, w_clean, obs_frac, visit_pos], dim=1)
        else:
            sigma_sq = (1.0 - w_clean) * torch.clamp(sigma_imp, min=0.0, max=25.0) * active_mask
            g_t = self.compute_gate(sigma_imp, w_clean, active_mask)
            x_gated = x_clean * g_t
            x_in = torch.cat([x_gated, g_t, torch.log1p(sigma_sq), obs_frac, visit_pos], dim=1)

        h = self.tcn2(self.tcn1(x_in, active_mask), active_mask)
        if self.tensor_skip is not None:
            h_skip = self.tensor_skip(torch.cat([x_clean, w_clean, obs_frac, visit_pos], dim=1)) * active_mask
            h = (h + h_skip) * active_mask

        # Active-visit padding mask: Mask inactive padded visits to -1e9 before softmax attention pooling
        h_t = h.transpose(1, 2)  # (B, T, C)
        attn_logits = self.attn_pool(h_t)  # (B, T, 1)
        pad_bool = (active_mask.transpose(1, 2) < 0.5)
        attn_logits = attn_logits.masked_fill(pad_bool, -1e9)
        attn_w = torch.softmax(attn_logits, dim=1)
        pooled = (h_t * attn_w).sum(dim=1)

        logit = self.logit_head(pooled).squeeze(-1)
        if self.logvar_head is not None:
            log_var = torch.clamp(self.logvar_head(pooled).squeeze(-1), -6.0, 1.0)
        else:
            log_var = torch.full_like(logit, -20.0)
        return logit, log_var, pooled

    @torch.no_grad()
    def predict_mc(
        self,
        x_hat: torch.Tensor,
        sigma_imp: torch.Tensor,
        w_mask: torch.Tensor,
        active_visit: torch.Tensor | None = None,
        n_mc: int = 10,
    ) -> torch.Tensor:
        if n_mc <= 1:
            was_tr = self.training
            self.eval()
            logit, _, _ = self.forward(x_hat, sigma_imp, w_mask, active_visit)
            self.train(was_tr)
            return torch.sigmoid(logit)
        was_tr = self.training
        self.train()
        ps = []
        for _ in range(n_mc):
            logit, _, _ = self.forward(x_hat, sigma_imp, w_mask, active_visit)
            ps.append(torch.sigmoid(logit))
        self.train(was_tr)
        return torch.stack(ps, dim=0).mean(dim=0)


def build_and_save_e1_folds() -> dict:
    """Build primary right-aligned symmetrized 5-fold tensors, run CP completion & masking audit, and save manifest."""
    FOLDS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    input_df, patients, flow = build_symmetrized_cohort(max_t=12, match_control_cutoffs=False, seed=42)
    pids = patients["patient_nbr"].values
    y = patients["y"].values.astype(int)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_audits = []
    all_val_pids = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(pids, y)):
        tr_pids, va_pids = pids[tr_idx], pids[va_idx]
        assert len(set(tr_pids) & set(va_pids)) == 0
        all_val_pids.extend(va_pids.tolist())

        X_tr, W_tr, A_tr, X_va, W_va, A_va, meta = encode_fold_tensors_v2(
            input_df, tr_pids, va_pids, max_t=12, alignment="right", feature_mode="comorbidity_48"
        )

        # Fit K=5 Ensemble CP (R=16) strictly on training fold
        ens_members, X_tr_hat, S_tr = fit_ensemble_cp_v2(
            X_tr, W_tr, A_tr, meta["continuous_idx"], meta["ordinal_cat_idx"],
            K=5, rank=16, n_iter=25, base_seed=42 + fold * 1000, deterministic=False,
        )
        X_va_hat, S_va = transform_ensemble_cp_v2(ens_members, X_va, W_va, A_va)

        # Fit K=1 Strong Det-CP (R=16) strictly on training fold
        det_members, X_tr_sdet, _ = fit_ensemble_cp_v2(
            X_tr, W_tr, A_tr, meta["continuous_idx"], meta["ordinal_cat_idx"],
            K=1, rank=16, n_iter=25, base_seed=42 + fold * 1000, deterministic=True,
        )
        X_va_sdet, _ = transform_ensemble_cp_v2(det_members, X_va, W_va, A_va)

        # Controlled 10%, 20%, 30% holdout masking audit on active observed validation entries
        rng = np.random.default_rng(42 + fold)
        ma = {}
        for rate in (0.10, 0.20, 0.30):
            obs_mask = W_va > 0
            holdout = obs_mask & (rng.random(W_va.shape) < rate)
            W_m = np.where(holdout, 0.0, W_va).astype(np.float32)
            X_m = np.where(W_m > 0, X_va, 0.0).astype(np.float32)

            p_ens, s_ens = transform_ensemble_cp_v2(ens_members, X_m, W_m, A_va)
            p_sdet, _ = transform_ensemble_cp_v2(det_members, X_m, W_m, A_va)

            def _metrics(idxs):
                hm = holdout[:, idxs, :]
                yt = X_va[:, idxs, :][hm]
                ye = p_ens[:, idxs, :][hm]
                yd = p_sdet[:, idxs, :][hm]
                vp = s_ens[:, idxs, :][hm]
                sqe = (yt - ye) ** 2
                pr = float(pearsonr(vp, sqe)[0]) if np.std(vp) > 1e-12 else 0.0
                sr = float(spearmanr(vp, sqe)[0]) if np.std(vp) > 1e-12 else 0.0
                return {
                    "n_masked": int(hm.sum()),
                    "strong_det_cp_rmse": round(float(np.sqrt(np.mean((yt - yd) ** 2))), 5),
                    "ensemble_cp_rmse": round(float(np.sqrt(np.mean(sqe))), 5),
                    "sigma_imp_pearson": round(pr, 5),
                    "sigma_imp_spearman": round(sr, 5),
                }

            ma[f"mask_{int(rate*100)}pct"] = {
                "continuous": _metrics(meta["continuous_idx"]),
                "discrete_clinical": _metrics(meta["ordinal_cat_idx"]),
            }
        fold_audits.append(ma)

        torch.save(
            {
                "fold": fold,
                "train_pids": tr_pids,
                "val_pids": va_pids,
                "y_train": y[tr_idx],
                "y_val": y[va_idx],
                "y_val_spec2505": patients["y_spec2505"].values[va_idx].astype(int),
                "y_val_362": patients["y_362_cocoded"].values[va_idx].astype(int),
                "X_train_obs": X_tr,
                "W_train": W_tr,
                "A_train": A_tr,
                "X_train_hat": X_tr_hat,
                "Sigma_train_imp": S_tr,
                "X_train_sdet": X_tr_sdet,
                "X_val_obs": X_va,
                "W_val": W_va,
                "A_val": A_va,
                "X_val_hat": X_va_hat,
                "Sigma_val_imp": S_va,
                "X_val_sdet": X_va_sdet,
                "meta": meta,
                "masking_audit": ma,
            },
            FOLDS_DIR / f"fold_{fold}.pt",
        )
        print(
            f"[E1 Fold {fold}] train={len(tr_pids)} (pos={y[tr_idx].sum()}), val={len(va_pids)} (pos={y[va_idx].sum()}) | "
            f"20% Mask EnsCP RMSE cont={ma['mask_20pct']['continuous']['ensemble_cp_rmse']:.4f} "
            f"(r={ma['mask_20pct']['continuous']['sigma_imp_pearson']:.4f}, rho={ma['mask_20pct']['continuous']['sigma_imp_spearman']:.4f}), "
            f"disc={ma['mask_20pct']['discrete_clinical']['ensemble_cp_rmse']:.4f} "
            f"(r={ma['mask_20pct']['discrete_clinical']['sigma_imp_pearson']:.4f}, rho={ma['mask_20pct']['discrete_clinical']['sigma_imp_spearman']:.4f})",
            flush=True,
        )

    assert len(all_val_pids) == len(set(all_val_pids)) == len(patients)

    # Check active-visit missingness & active-visit natural Sigma_imp across all 48 features (verifying ultra-sparse variance floor)
    d0 = torch.load(FOLDS_DIR / "fold_0.pt", weights_only=False)
    fcols = d0["meta"]["feature_cols"]
    W0, A0, S0 = d0["W_val"], d0["A_val"], d0["Sigma_val_imp"]
    act0 = A0 > 0.5
    schema_table = []
    for m, col in enumerate(fcols):
        ftype = (
            "continuous_utilization" if col in CONTINUOUS_COLS
            else ("comorbidity_binary" if col in COMORBIDITY_COLS
                  else ("medication_ordinal" if col in MED_COLS
                        else ("clinical_ordinal" if col in ORDINAL_MAPS else "nominal_admin_demographic")))
        )
        miss_act = (W0[:, m, :] == 0) & act0
        obs_act = (W0[:, m, :] > 0) & act0
        miss_pct = 100.0 * float(miss_act.sum()) / max(float(act0.sum()), 1.0)
        mean_sig_imp = float(S0[:, m, :][miss_act].mean()) if miss_act.sum() > 0 else 0.0
        schema_table.append({
            "index": m,
            "feature": col,
            "category": ftype,
            "fold0_val_active_missing_pct": round(miss_pct, 3),
            "fold0_val_active_mean_sigma_imp": round(mean_sig_imp, 4),
        })

    # Verify ultra-sparse variance floor: weight (ultra-sparse >95% missing) has HIGHER Sigma_imp than A1Cresult and dense features!
    w_sig = next(r["fold0_val_active_mean_sigma_imp"] for r in schema_table if r["feature"] == "weight")
    a1c_sig = next(r["fold0_val_active_mean_sigma_imp"] for r in schema_table if r["feature"] == "A1Cresult")
    assert w_sig > a1c_sig > 0.2, f"Ultra-sparse variance floor check failed: weight Sigma_imp={w_sig:.4f} <= A1C Sigma_imp={a1c_sig:.4f}"

    # Count exact UATCN_PC_V2 trainable parameters (for EPV documentation, M2)
    m_ref = UATCN_PC_V2(n_features=48, hidden_ch=64, dropout=0.20, gate_mode="floored", gate_floor=0.20)
    n_params = sum(p.numel() for p in m_ref.parameters() if p.requires_grad)

    agg_mask = {}
    for rk in ("mask_10pct", "mask_20pct", "mask_30pct"):
        agg_mask[rk] = {}
        for fk in ("continuous", "discrete_clinical"):
            agg_mask[rk][fk] = {
                k: round(float(np.mean([fa[rk][fk][k] for fa in fold_audits])), 5)
                for k in ("strong_det_cp_rmse", "ensemble_cp_rmse", "sigma_imp_pearson", "sigma_imp_spearman")
            }

    manifest = {
        "cohort_flow": flow,
        "model_trainable_params": int(n_params),
        "schema_48_features": schema_table,
        "masking_audit_5fold_mean": agg_mask,
        "r1_tin_shortcut_eliminated": True,
        "r5_padding_masked": True,
        "r6_weight_sigma_imp_above_a1c": True,
        "r10_readmitted_excluded": True,
    }
    out_p = RESULTS_DIR / "e1_cohort_and_schema_manifest.json"
    out_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved E1 manifest to {out_p} (trainable params={n_params}, weight Sigma_imp={w_sig:.4f} > A1C={a1c_sig:.4f}) [PASS]")
    return manifest


if __name__ == "__main__":
    build_and_save_e1_folds()
