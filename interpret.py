from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.tree import export_text

from .config import OPTIMAL_PANEL, SEV_MARKERS


def permutation_shap(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X: pd.DataFrame | np.ndarray,
    background: pd.DataFrame | np.ndarray | None = None,
    n_samples: int = 100,
    random_state: int = 42,
) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        feature_names = list(X.columns)
        X_arr = X.to_numpy(dtype=float)
    else:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        feature_names = [f"f{i}" for i in range(X_arr.shape[1])]

    if background is None:
        bg = X_arr
    elif isinstance(background, pd.DataFrame):
        bg = background.to_numpy(dtype=float)
    else:
        bg = np.asarray(background, dtype=float)

    n_instances, p = X_arr.shape
    rng = np.random.default_rng(random_state)
    out = np.zeros((n_instances, p), dtype=float)
    rows = np.arange(n_samples)

    for i in range(n_instances):
        x = X_arr[i]
        z = bg[rng.integers(0, bg.shape[0], size=n_samples)].copy()
        perms = np.argsort(rng.random((n_samples, p)), axis=1)

        hybrid = z
        f_prev = predict_fn(hybrid)
        contrib = np.zeros((n_samples, p), dtype=float)
        for k in range(p):
            feat = perms[:, k]
            hybrid[rows, feat] = x[feat]
            f_new = predict_fn(hybrid)
            contrib[rows, feat] += f_new - f_prev
            f_prev = f_new
        out[i] = contrib.mean(axis=0)

    return pd.DataFrame(out, columns=feature_names, index=getattr(X, "index", None))


def fusion_shap(
    model,
    X: pd.DataFrame,
    background: pd.DataFrame | np.ndarray | None = None,
    n_samples: int = 80,
    random_state: int = 42,
    per_base_model: bool = False,
):
    panel = list(model.panel_)
    Xp = X.loc[:, panel]
    if background is None:
        bg_df = None
    elif isinstance(background, pd.DataFrame):
        bg_df = background.loc[:, panel]
    else:
        bg_arr = np.asarray(background, dtype=float)
        bg_df = pd.DataFrame(bg_arr, columns=panel)

    per_model: dict[str, pd.DataFrame] = {}
    total = pd.DataFrame(0.0, index=Xp.index, columns=panel)
    for j, name in enumerate(model.base_models):
        est = model.base_estimators_[name]
        fn = lambda z, est=est: est.predict_proba(z)[:, 1]
        shap_df = permutation_shap(
            fn, Xp.reset_index(drop=True), background=None if bg_df is None else bg_df.reset_index(drop=True),
            n_samples=n_samples, random_state=random_state + j,
        )
        shap_df.index = Xp.index
        per_model[name] = shap_df
        total += model.weights_[name] * shap_df
    if per_base_model:
        return total, per_model
    return total


def shap_importance_table(shap_df: pd.DataFrame,
                          sev_markers: Sequence[str] = tuple(SEV_MARKERS)) -> pd.DataFrame:
    imp = shap_df.abs().mean().sort_values(ascending=False)
    table = pd.DataFrame({
        "feature": imp.index,
        "mean_abs_shap": imp.to_numpy(),
        "group": ["sEV" if f in sev_markers else "serum" for f in imp.index],
    })
    total = table["mean_abs_shap"].sum()
    table["relative_importance_pct"] = 100.0 * table["mean_abs_shap"] / total if total > 0 else np.nan
    return table.reset_index(drop=True)


def group_importance(shap_df: pd.DataFrame,
                     sev_markers: Sequence[str] = tuple(SEV_MARKERS)) -> dict:
    imp = shap_df.abs().mean()
    total = float(imp.sum())
    sev = float(sum(v for k, v in imp.items() if k in sev_markers))
    serum = float(total - sev)
    return {
        "sev_mean_abs_shap": sev,
        "serum_mean_abs_shap": serum,
        "sev_share_pct": 100.0 * sev / total if total > 0 else float("nan"),
        "serum_share_pct": 100.0 * serum / total if total > 0 else float("nan"),
    }


def permutation_importance(
    predict_fn: Callable[[pd.DataFrame], np.ndarray],
    X: pd.DataFrame,
    y: Sequence[int],
    n_repeats: int = 20,
    random_state: int = 42,
    scoring: str = "roc_auc",
) -> pd.DataFrame:
    y_arr = np.asarray(y, dtype=int)
    rng = np.random.default_rng(random_state)
    base = _score(predict_fn(X), y_arr, scoring)
    rows = []
    for col in X.columns:
        drops = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            X_perm[col] = rng.permutation(X_perm[col].to_numpy())
            drops.append(base - _score(predict_fn(X_perm), y_arr, scoring))
        rows.append({"feature": col, "importance_mean": float(np.mean(drops)),
                     "importance_sd": float(np.std(drops, ddof=1))})
    return pd.DataFrame(rows).sort_values("importance_mean", ascending=False).reset_index(drop=True)


def _score(scores: np.ndarray, y: np.ndarray, scoring: str) -> float:
    if scoring == "roc_auc":
        return float(roc_auc_score(y, scores))
    raise ValueError("Only scoring='roc_auc' is implemented.")

def representative_decision_tree(
    X_train: pd.DataFrame,
    y_train: Sequence[int],
    feature_names: Sequence[str] | None = None,
    X_eval: pd.DataFrame | None = None,
    y_eval: Sequence[int] | None = None,
    max_depth: int = 4,
    n_estimators: int = 200,
    random_state: int = 42,
) -> dict:
    from sklearn.ensemble import RandomForestClassifier

    cols = list(feature_names or X_train.columns)
    Xtr = X_train.loc[:, cols].to_numpy(float)
    ytr = np.asarray(y_train, dtype=int)
    rf = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth, random_state=random_state
    )
    rf.fit(Xtr, ytr)

    Xev = Xtr if X_eval is None else X_eval.loc[:, cols].to_numpy(float)
    yev = ytr if y_eval is None else np.asarray(y_eval, dtype=int)

    aucs = []
    for tree in rf.estimators_:
        p = tree.predict_proba(Xev)[:, 1]
        aucs.append(float(roc_auc_score(yev, p)) if len(np.unique(yev)) == 2 else np.nan)
    aucs_arr = np.asarray(aucs)
    median_auc = float(np.nanmedian(aucs_arr))
    best_idx = int(np.nanargmin(np.abs(aucs_arr - median_auc)))

    text = export_text(rf.estimators_[best_idx], feature_names=list(cols), decimals=3)
    return {
        "tree_index": best_idx,
        "median_tree_auc": median_auc,
        "selected_tree_auc": float(aucs_arr[best_idx]),
        "n_trees": n_estimators,
        "max_depth": max_depth,
        "tree_rules": text,
    }


def format_decision_path(decision_df: pd.DataFrame, weights: dict[str, float],
                         sample_id: str | int | None = None) -> str:
    if sample_id is not None:
        row = decision_df.loc[sample_id]
    else:
        row = decision_df.iloc[0]
    lines = ["Patient decision path"]
    total = 0.0
    for name, w in weights.items():
        p = float(row[f"p_{name}"])
        c = p * w
        total += c
        lines.append(f"  {name:3s}: p={p:.4f}  x weight {w:.3f}  = contribution {c:.4f}")
    lines.append(f"  Fused probability = {total:.4f}  ->  prediction = {int(total >= 0.5)}")
    return "\n".join(lines)
