"""Calibration metrics, out-of-fold thresholding, Sun-Xu DeLong, and exact McNemar tests."""

from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import roc_curve


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """10-bin equal-width Expected Calibration Error (ECE)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        if i < n_bins - 1:
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        else:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def sensitivity_at_90_spec(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Maximum sensitivity achieved at specificity >= 0.90."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    spec = 1.0 - fpr
    valid = spec >= 0.90
    if not np.any(valid):
        return 0.0
    return float(np.max(tpr[valid]))


def select_threshold_on_train_folds(y_other: np.ndarray, p_other: np.ndarray) -> float:
    """Select F1-maximizing threshold strictly on the non-test folds (no test-fold leakage)."""
    best_f1, best_th = -1.0, 0.5
    for th in np.linspace(0.02, 0.98, 97):
        preds = (p_other >= th).astype(int)
        tp = int(((preds == 1) & (y_other == 1)).sum())
        denom = int(preds.sum() + y_other.sum())
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)
    return best_th


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    j_idx = np.argsort(x)
    z = x[j_idx]
    n = len(x)
    t = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    t2 = np.empty(n, dtype=float)
    t2[j_idx] = t
    return t2


def _fast_delong(preds_sorted_transposed: np.ndarray, label_1_count: int):
    m = label_1_count
    n = preds_sorted_transposed.shape[1] - m
    positive_examples = preds_sorted_transposed[:, :m]
    negative_examples = preds_sorted_transposed[:, m:]
    k = preds_sorted_transposed.shape[0]
    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)
    for r in range(k):
        tx[r, :] = _compute_midrank(positive_examples[r, :])
        ty[r, :] = _compute_midrank(negative_examples[r, :])
        tz[r, :] = _compute_midrank(preds_sorted_transposed[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_test(y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray) -> dict:
    """Paired non-parametric Sun & Xu (2014) fast DeLong test for two correlated ROC curves."""
    order = np.argsort(-y_true, kind="mergesort")
    y_sorted = y_true[order]
    m = int(y_sorted.sum())
    preds = np.vstack([prob_a[order], prob_b[order]])
    aucs, cov = _fast_delong(preds, m)
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var <= 1e-12:
        return {
            "auc_a": round(float(aucs[0]), 5),
            "auc_b": round(float(aucs[1]), 5),
            "delta_auc": round(diff, 5),
            "z": 0.0,
            "p_value": 1.0,
            "significant_p05": False,
        }
    z = float(diff / np.sqrt(var))
    p = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "auc_a": round(float(aucs[0]), 5),
        "auc_b": round(float(aucs[1]), 5),
        "delta_auc": round(diff, 5),
        "z": round(z, 4),
        "p_value": round(p, 6),
        "significant_p05": bool(p < 0.05),
    }


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Continuity-corrected asymptotic and exact binomial McNemar paired classification test."""
    corr_a = pred_a == y_true
    corr_b = pred_b == y_true
    agree = float(np.mean(pred_a == pred_b))
    b = int(np.sum(corr_a & ~corr_b))
    c = int(np.sum(~corr_a & corr_b))
    if b + c == 0:
        return {
            "b_a_right_b_wrong": b,
            "c_a_wrong_b_right": c,
            "agreement_rate": round(agree, 5),
            "chi2_cc": 0.0,
            "chi2_p": 1.0,
            "exact_p": 1.0,
            "significant_p05": False,
        }
    chi2_cc = float((max(abs(b - c) - 1.0, 0.0) ** 2) / (b + c))
    chi2_p = float(stats.chi2.sf(chi2_cc, df=1))
    exact_p = float(stats.binomtest(min(b, c), n=b + c, p=0.5).pvalue)
    return {
        "b_a_right_b_wrong": b,
        "c_a_wrong_b_right": c,
        "agreement_rate": round(agree, 5),
        "chi2_cc": round(chi2_cc, 4),
        "chi2_p": round(chi2_p, 6),
        "exact_p": round(exact_p, 6),
        "significant_p05": bool(exact_p < 0.05),
    }
