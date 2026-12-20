from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def auc_score(y_true: Iterable[int], y_score: Iterable[float]) -> float:
    return float(roc_auc_score(np.asarray(y_true), np.asarray(y_score)))


def bootstrap_auc_ci(
    y_true: Iterable[int],
    y_score: Iterable[float],
    n_boot: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    aucs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        ps = rng.choice(pos, size=pos.size, replace=True)
        ns = rng.choice(neg, size=neg.size, replace=True)
        aucs[b] = _auc_from_scores(ps, ns)
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.percentile(aucs, [100 * alpha, 100 * (1 - alpha)])
    return float(lo), float(hi)


def _auc_from_scores(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    n_pos, n_neg = pos_scores.size, neg_scores.size
    all_scores = np.concatenate([pos_scores, neg_scores])
    order = np.argsort(all_scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    sorted_scores = all_scores[order]
    i = 0
    n = all_scores.size
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1
    rank_sum_pos = ranks[:n_pos].sum()
    u = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def _delong_components(y_true: np.ndarray, scores: np.ndarray):
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    m, n = pos.size, neg.size
    cmp = (pos[:, None] > neg[None, :]).astype(float) + 0.5 * (
        pos[:, None] == neg[None, :]
    ).astype(float)
    v10 = cmp.mean(axis=1)
    v01 = 1.0 - cmp.mean(axis=0)
    auc = float(cmp.mean())
    return auc, v10, v01, m, n


def delong_roc_test(
    y_true: Iterable[int],
    scores_a: Iterable[float],
    scores_b: Iterable[float],
) -> dict:
    y = np.asarray(y_true, dtype=int)
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if not (y.size == a.size == b.size):
        raise ValueError("y_true and both score vectors must have equal length.")

    auc_a, v10_a, v01_a, m, n = _delong_components(y, a)
    auc_b, v10_b, v01_b, _, _ = _delong_components(y, b)

    def _cov(x: np.ndarray, y_: np.ndarray) -> np.ndarray:
        if x.size < 2:
            return np.array([[0.0]])
        return np.cov(np.vstack([x, y_]), ddof=1)

    s10 = _cov(v10_a, v10_b) / m
    s01 = _cov(v01_a, v01_b) / n
    var_a = s10[0, 0] + s01[0, 0]
    var_b = s10[1, 1] + s01[1, 1]
    cov_ab = s10[0, 1] + s01[0, 1]
    diff = auc_a - auc_b
    var_diff = max(var_a + var_b - 2.0 * cov_ab, 1e-15)
    se_diff = float(np.sqrt(var_diff))
    z = float(diff / se_diff)
    p = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "auc_a": auc_a,
        "auc_b": auc_b,
        "auc_diff": float(diff),
        "se_auc_a": float(np.sqrt(max(var_a, 0.0))),
        "se_auc_b": float(np.sqrt(max(var_b, 0.0))),
        "se_diff": se_diff,
        "z": z,
        "p_value": p,
    }


def binary_metrics(
    y_true: Iterable[int],
    y_score: Iterable[float],
    threshold: float,
) -> dict:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    y_hat = (s >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, y_hat, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    npv = tn / (tn + fn) if (tn + fn) > 0 else float("nan")
    acc = accuracy_score(y, y_hat)
    f1 = 2.0 * ppv * sens / (ppv + sens) if (ppv + sens) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "accuracy": float(acc),
        "ppv": float(ppv),
        "npv": float(npv),
        "f1": float(f1),
        "balanced_accuracy": float(0.5 * (sens + spec)),
        "youden_j": float(sens + spec - 1.0),
    }


def youden_threshold(y_true: Iterable[int], y_score: Iterable[float]) -> tuple[float, dict]:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    fpr, tpr, thresholds = roc_curve(y, s, drop_intermediate=False)
    j = tpr - fpr
    idx = int(np.argmax(j))
    thr = float(thresholds[idx])
    if not np.isfinite(thr):
        thr = float(np.max(s))
    return thr, binary_metrics(y, s, thr)


def summarize_performance(
    y_true: Iterable[int],
    y_score: Iterable[float],
    n_boot: int = 2000,
    threshold: float | None = None,
    calibration_bins: int = 5,
    seed: int = 42,
) -> dict:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    auc = auc_score(y, s)
    lo, hi = bootstrap_auc_ci(y, s, n_boot=n_boot, seed=seed)
    thr, youden = youden_threshold(y, s)
    if threshold is None:
        threshold = 0.5
    fixed = binary_metrics(y, s, threshold)
    return {
        "n": int(y.size),
        "n_positive": int(np.sum(y == 1)),
        "n_negative": int(np.sum(y == 0)),
        "auc": auc,
        "auc_ci_low": lo,
        "auc_ci_high": hi,
        "pr_auc": float(average_precision_score(y, s)),
        "youden_threshold": thr,
        "at_youden": youden,
        "f1_at_0_5": fixed["f1"],
        "at_fixed_threshold": fixed,
        "brier": float(brier_score_loss(y, s)),
        "calibration": calibration_stats(y, s, n_bins=calibration_bins),
    }


def pr_curve_data(y_true: Iterable[int], y_score: Iterable[float]) -> dict:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    precision, recall, thresholds = precision_recall_curve(y, s)
    auprc_trap = float(np.sum(np.diff(recall[::-1]) * precision[::-1][:-1]))
    return {
        "precision": precision,
        "recall": recall,
        "thresholds": np.append(thresholds, 1.0),
        "average_precision": float(average_precision_score(y, s)),
        "auprc_trapezoid": abs(auprc_trap),
    }


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def calibration_stats(y_true: Iterable[int], y_score: Iterable[float],
                      n_bins: int = 5) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_score, dtype=float).clip(1e-6, 1 - 1e-6)
    logit_p = _logit(p)

    slope, intercept = np.polyfit(logit_p, y, 1) if np.unique(y).size == 2 else (np.nan, np.nan)

    edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    hl_stat, df = 0.0, 0
    for b in range(n_bins):
        mask = (p > edges[b]) & (p <= edges[b + 1])
        n_b = int(mask.sum())
        if n_b == 0:
            continue
        obs = y[mask].sum()
        exp = p[mask].sum()
        denom = exp * (1.0 - exp / n_b)
        if denom > 1e-9:
            hl_stat += (obs - exp) ** 2 / denom
        df += 1
    df = max(df - 2, 1)
    hl_p = float(stats.chi2.sf(hl_stat, df)) if hl_stat >= 0 else float("nan")

    return {
        "calibration_intercept": float(intercept),
        "calibration_slope": float(slope),
        "brier": float(brier_score_loss(y, p)),
        "hosmer_lemeshow_stat": float(hl_stat),
        "hosmer_lemeshow_df": int(df),
        "hosmer_lemeshow_p": hl_p,
    }


def calibration_points(y_true: Iterable[int], y_score: Iterable[float],
                       n_bins: int = 5, strategy: str = "quantile") -> dict:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_score, dtype=float)
    if strategy == "quantile":
        edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    else:
        edges = np.linspace(0, 1, n_bins + 1)
    edges[0], edges[-1] = -np.inf, np.inf
    mean_pred, obs_rate, counts = [], [], []
    for b in range(n_bins):
        mask = (p > edges[b]) & (p <= edges[b + 1])
        if mask.sum() == 0:
            continue
        mean_pred.append(float(p[mask].mean()))
        obs_rate.append(float(y[mask].mean()))
        counts.append(int(mask.sum()))
    return {"mean_predicted": np.array(mean_pred),
            "observed": np.array(obs_rate),
            "count": np.array(counts)}


def decision_curve(
    y_true: Iterable[int],
    y_score: Iterable[float],
    thresholds: np.ndarray | None = None,
) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_score, dtype=float)
    if thresholds is None:
        thresholds = np.linspace(0.01, 0.95, 95)
    thresholds = np.asarray(thresholds, dtype=float)
    n = y.size
    nb_model, nb_all = [], []
    prevalence = y.mean()
    for pt in thresholds:
        pred = p >= pt
        tp = np.sum(pred & (y == 1))
        fp = np.sum(pred & (y == 0))
        w = pt / (1.0 - pt)
        nb_model.append(tp / n - fp / n * w)
        nb_all.append(prevalence - (1.0 - prevalence) * w)
    return {
        "thresholds": thresholds,
        "net_benefit_model": np.array(nb_model),
        "net_benefit_all": np.array(nb_all),
        "net_benefit_none": np.zeros_like(thresholds),
    }


def compare_models_table(
    y_true: Iterable[int],
    scores: dict[str, Iterable[float]],
    reference: str | None = None,
) -> list[dict]:
    y = np.asarray(y_true, dtype=int)
    out = []
    for name, s in scores.items():
        s = np.asarray(s, dtype=float)
        row = {"model": name, "auc": auc_score(y, s)}
        if reference is not None and name != reference:
            test = delong_roc_test(y, s, np.asarray(scores[reference], dtype=float))
            row["p_vs_reference"] = test["p_value"]
        out.append(row)
    return out
