from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .baselines import make_logistic_regression
from .config import BASE_MODEL_NAMES, DEFAULT_THRESHOLD, N_CV_SPLITS, RANDOM_STATE
from .evaluation import binary_metrics, youden_threshold


DEFAULT_BASE_PARAMS: dict[str, dict] = {
    "SVM": {"kernel": "rbf", "C": 10.0, "gamma": "scale"},
    "KNN": {"n_neighbors": 7, "weights": "distance", "p": 2},
    "RF": {"n_estimators": 400, "max_depth": None, "min_samples_leaf": 1,
           "max_features": "sqrt"},
}

DEFAULT_PARAM_GRIDS: dict[str, dict[str, list]] = {
    "SVM": {"C": [0.1, 1.0, 10.0, 100.0], "gamma": ["scale", 0.01, 0.1]},
    "KNN": {"n_neighbors": [3, 5, 7, 9, 11], "weights": ["uniform", "distance"],
            "p": [1, 2]},
    "RF": {"max_depth": [None, 6, 10], "min_samples_leaf": [1, 2, 4],
           "max_features": ["sqrt", 0.5]},
}


SELECTION_RF_TREES = 80


def build_base_estimator(name: str, params: Mapping | None = None,
                         random_state: int = RANDOM_STATE):
    name = name.upper()
    params = dict(params or {})

    if name == "SVM":
        kernel = params.pop("kernel", "rbf")
        svc = SVC(kernel=kernel, **params)
        calibrated = CalibratedClassifierCV(
            estimator=svc, method="sigmoid", ensemble=False, cv=5
        )
        return Pipeline([("scaler", StandardScaler()), ("clf", calibrated)])

    if name == "KNN":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(**params)),
        ])

    if name == "RF":
        params.setdefault("n_estimators", 400)
        params.setdefault("random_state", random_state)
        params.setdefault("n_jobs", 1)
        return RandomForestClassifier(**params)

    raise ValueError(f"Unknown base model '{name}'. Choose from SVM, KNN, RF.")


def _score_panel_cv(
    X: np.ndarray,
    y: np.ndarray,
    col_idx: Sequence[int],
    base_params: Mapping[str, Mapping],
    base_models: Sequence[str],
    random_state: int,
    n_splits: int,
    weights: Mapping[str, float] | None = None,
    rf_trees: int | None = None,
) -> tuple[float, float, float, float]:
    Xp = X[:, list(col_idx)]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    aucs, accs = [], []
    for tr, va in skf.split(Xp, y):
        prob = np.zeros(len(va), dtype=float)
        for name in base_models:
            params = dict(base_params.get(name, {}))
            if rf_trees is not None and name.upper() == "RF":
                params["n_estimators"] = rf_trees
            est = build_base_estimator(name, params, random_state)
            est.fit(Xp[tr], y[tr])
            p = est.predict_proba(Xp[va])[:, 1]
            w = (1.0 / len(base_models)) if weights is None else float(weights[name])
            prob += w * p
        aucs.append(roc_auc_score(y[va], prob))
        accs.append(accuracy_score(y[va], (prob >= DEFAULT_THRESHOLD).astype(int)))
    aucs_arr = np.asarray(aucs)
    accs_arr = np.asarray(accs)
    return (float(aucs_arr.mean()), float(aucs_arr.std(ddof=1)),
            float(accs_arr.mean()), float(accs_arr.std(ddof=1)))


@dataclass
class FusionFitInfo:

    weights: dict[str, float]
    raw_coefficients: dict[str, float]
    intercept: float
    oof_predictions: pd.DataFrame


class ModelFusion:

    def __init__(
        self,
        base_models: Sequence[str] = BASE_MODEL_NAMES,
        random_state: int = RANDOM_STATE,
        n_splits: int = N_CV_SPLITS,
        rf_trees_selection: int = SELECTION_RF_TREES,
        n_jobs: int = -1,
        weight_alpha: float = 1.0,
    ) -> None:
        self.base_models = tuple(m.upper() for m in base_models)
        self.random_state = int(random_state)
        self.n_splits = int(n_splits)
        self.rf_trees_selection = int(rf_trees_selection)
        self.n_jobs = int(n_jobs)
        self.weight_alpha = float(weight_alpha)

        self.feature_names_in_: list[str] | None = None
        self.panel_: list[str] | None = None
        self.params_: dict[str, dict] | None = None
        self.weights_: dict[str, float] | None = None
        self.base_estimators_: dict[str, object] | None = None
        self.tune_table_: pd.DataFrame | None = None
        self.selection_table_: pd.DataFrame | None = None
        self.weight_info_: FusionFitInfo | None = None


    @staticmethod
    def _to_frame(X, columns: Sequence[str] | None = None) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if columns is None:
            columns = [f"f{i}" for i in range(arr.shape[1])]
        return pd.DataFrame(arr, columns=list(columns))

    def _check_fitted(self) -> None:
        if self.base_estimators_ is None or self.panel_ is None:
            raise RuntimeError("ModelFusion is not fitted yet; call fit() first.")

    def _panel_matrix(self, X: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.panel_ if c not in X.columns]
        if missing:
            raise KeyError(f"Missing columns in X: {missing}")
        return X.loc[:, self.panel_].to_numpy(dtype=float)

    @staticmethod
    def _normalise_params(params: Mapping[str, Mapping] | None) -> dict[str, dict]:
        out = {}
        for name in BASE_MODEL_NAMES:
            merged = dict(DEFAULT_BASE_PARAMS[name])
            if params and name in params:
                merged.update(params[name])
            out[name] = merged
        if params:
            for name in params:
                if name not in out:
                    out[name] = dict(params[name])
        return out

    def tune(
        self,
        X_train,
        y_train,
        X_val,
        y_val,
        param_grids: Mapping[str, Mapping[str, list]] | None = None,
        verbose: bool = False,
    ) -> dict[str, dict]:
        Xtr = self._to_frame(X_train)
        Xva = self._to_frame(X_val, columns=list(Xtr.columns))
        if list(Xva.columns) != list(Xtr.columns):
            Xva = Xva.reindex(columns=Xtr.columns)
        ytr = np.asarray(y_train, dtype=int)
        yva = np.asarray(y_val, dtype=int)

        self.feature_names_in_ = list(Xtr.columns)
        grids = param_grids or DEFAULT_PARAM_GRIDS
        rows: list[dict] = []
        best_params: dict[str, dict] = {}

        for name in self.base_models:
            grid = grids.get(name, {})
            keys = list(grid.keys())
            combos = list(product(*(grid[k] for k in keys))) if keys else [()]
            best_auc, best_acc, best = -np.inf, -np.inf, dict(DEFAULT_BASE_PARAMS.get(name, {}))
            for values in combos:
                params = dict(DEFAULT_BASE_PARAMS.get(name, {}))
                params.update(dict(zip(keys, values)))
                if name == "RF":
                    params["n_estimators"] = DEFAULT_BASE_PARAMS["RF"]["n_estimators"]
                est = build_base_estimator(name, params, self.random_state)
                est.fit(Xtr.to_numpy(float), ytr)
                prob = est.predict_proba(Xva.to_numpy(float))[:, 1]
                auc = float(roc_auc_score(yva, prob))
                acc = float(accuracy_score(yva, (prob >= 0.5).astype(int)))
                rows.append({"model": name, "params": params, "val_auc": auc,
                             "val_accuracy": acc})
                if verbose:
                    print(f"  [{name}] {params} -> val AUC {auc:.4f}")
                if auc > best_auc + 1e-12 or (
                    np.isclose(auc, best_auc) and acc > best_acc
                ):
                    best_auc, best_acc, best = auc, acc, params
            best_params[name] = best

        self.params_ = best_params
        self.tune_table_ = pd.DataFrame(rows)
        return best_params

    def select_features(
        self,
        X_train,
        y_train,
        feature_names: Sequence[str] | None = None,
        params: Mapping[str, Mapping] | None = None,
        verbose: bool = True,
    ) -> tuple[list[str], pd.DataFrame]:
        Xdf = self._to_frame(X_train)
        y = np.asarray(y_train, dtype=int)
        if feature_names is None:
            feature_names = list(Xdf.columns)
        feature_names = list(feature_names)
        if not 1 <= len(feature_names) <= 15:
            raise ValueError("Feature selection expects between 1 and 15 markers.")
        if not isinstance(feature_names, list):
            feature_names = list(feature_names)

        base_params = self._normalise_params(params or self.params_)
        X_np = Xdf.loc[:, feature_names].to_numpy(float)
        col_index = {c: i for i, c in enumerate(feature_names)}

        combos: list[tuple[str, ...]] = []
        for k in range(1, len(feature_names) + 1):
            combos.extend(combinations(feature_names, k))

        def _evaluate(combo: tuple[str, ...]):
            idx = [col_index[c] for c in combo]
            auc_m, auc_s, acc_m, acc_s = _score_panel_cv(
                X_np, y, idx, base_params, self.base_models,
                self.random_state, self.n_splits, weights=None,
                rf_trees=self.rf_trees_selection,
            )
            return combo, auc_m, auc_s, acc_m, acc_s

        if self.n_jobs != 1 and len(combos) > 1:
            results = Parallel(n_jobs=self.n_jobs, prefer="processes")(
                delayed(_evaluate)(c) for c in combos
            )
        else:
            results = [_evaluate(c) for c in combos]

        rows = [
            {"panel": combo, "k": len(combo), "cv_auc_mean": auc_m,
             "cv_auc_sd": auc_s, "cv_accuracy_mean": acc_m,
             "cv_accuracy_sd": acc_s}
            for combo, auc_m, auc_s, acc_m, acc_s in results
        ]
        table = pd.DataFrame(rows)
        table = table.sort_values(
            ["cv_auc_mean", "k"], ascending=[False, True]
        ).reset_index(drop=True)
        table.insert(0, "rank", np.arange(1, len(table) + 1))
        self.selection_table_ = table

        best_panel = list(table.loc[0, "panel"])
        if verbose:
            top = table.head(3)
            print("Feature selection: %d combinations evaluated." % len(table))
            for _, r in top.iterrows():
                print(f"  top: {r['panel']}  CV AUC={r['cv_auc_mean']:.4f}")
        return best_panel, table

    @staticmethod
    def summarize_selection_by_k(table: pd.DataFrame) -> pd.DataFrame:
        return (
            table.groupby("k")
            .agg(n_combinations=("panel", "count"),
                 auc_mean=("cv_auc_mean", "mean"),
                 auc_sd=("cv_auc_mean", "std"),
                 accuracy_mean=("cv_accuracy_mean", "mean"),
                 accuracy_sd=("cv_accuracy_mean", "std"))
            .reset_index()
        )

    def learn_weights(
        self,
        X_train,
        y_train,
        panel: Sequence[str] | None = None,
        params: Mapping[str, Mapping] | None = None,
        non_negative: str = "clip",
    ) -> tuple[dict[str, float], FusionFitInfo]:
        Xdf = self._to_frame(X_train)
        y = np.asarray(y_train, dtype=int)
        if panel is None:
            panel = self.panel_ or list(Xdf.columns)
        panel = list(panel)
        base_params = self._normalise_params(params or self.params_)

        Xp = Xdf.loc[:, panel].to_numpy(float)
        skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True,
                              random_state=self.random_state)
        oof = np.zeros((len(y), len(self.base_models)), dtype=float)

        for tr, va in skf.split(Xp, y):
            for j, name in enumerate(self.base_models):
                est = build_base_estimator(name, base_params[name], self.random_state)
                est.fit(Xp[tr], y[tr])
                oof[va, j] = est.predict_proba(Xp[va])[:, 1]

        oof_df = pd.DataFrame(oof, columns=list(self.base_models))
        lr = make_logistic_regression(alpha=self.weight_alpha, max_iter=5000,
                                      fit_intercept=True)
        lr.fit(oof, y)
        raw = lr.coef_[0].astype(float)
        intercept = float(lr.intercept_[0])

        if non_negative == "softmax":
            shifted = raw - raw.max()
            w = np.exp(shifted)
        elif non_negative == "clip":
            w = np.clip(raw, 0.0, None)
        else:
            raise ValueError("non_negative must be 'clip' or 'softmax'.")
        if w.sum() <= 0:
            w = np.ones_like(w)
        w = w / w.sum()

        weights = {name: float(wi) for name, wi in zip(self.base_models, w)}
        self.weights_ = weights
        info = FusionFitInfo(
            weights=weights,
            raw_coefficients={n: float(c) for n, c in zip(self.base_models, raw)},
            intercept=intercept,
            oof_predictions=oof_df,
        )
        self.weight_info_ = info
        return weights, info

    def fit(
        self,
        X_train,
        y_train,
        panel: Sequence[str] | None = None,
        params: Mapping[str, Mapping] | None = None,
        weights: Mapping[str, float] | None = None,
        tune_on: tuple | None = None,
        verbose: bool = True,
    ) -> "ModelFusion":
        Xdf = self._to_frame(X_train)
        y = np.asarray(y_train, dtype=int)
        self.feature_names_in_ = list(Xdf.columns)

        if tune_on is not None:
            self.tune(Xdf, y, tune_on[0], tune_on[1], verbose=verbose)

        base_params = self._normalise_params(params or self.params_)
        self.params_ = base_params

        if panel is None:
            panel, _ = self.select_features(
                Xdf, y, feature_names=list(Xdf.columns), params=base_params,
                verbose=verbose,
            )
        self.panel_ = list(panel)

        if weights is None:
            weights, _ = self.learn_weights(Xdf, y, panel=self.panel_,
                                            params=base_params)
        self.weights_ = {name: float(weights[name]) for name in self.base_models}

        Xp = Xdf.loc[:, self.panel_].to_numpy(float)
        self.base_estimators_ = {}
        for name in self.base_models:
            est = build_base_estimator(name, base_params[name], self.random_state)
            est.fit(Xp, y)
            self.base_estimators_[name] = est
        return self

    def predict_proba(self, X) -> np.ndarray:
        self._check_fitted()
        Xdf = self._to_frame(X)
        Xp = self._panel_matrix(Xdf)
        prob = np.zeros(Xp.shape[0], dtype=float)
        for name in self.base_models:
            p = self.base_estimators_[name].predict_proba(Xp)[:, 1]
            prob += self.weights_[name] * p
        return prob

    def predict(self, X, threshold: float = DEFAULT_THRESHOLD) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    def base_probabilities(self, X) -> pd.DataFrame:
        self._check_fitted()
        Xp = self._panel_matrix(self._to_frame(X))
        out = pd.DataFrame(index=getattr(X, "index", None))
        for name in self.base_models:
            out[f"p_{name}"] = self.base_estimators_[name].predict_proba(Xp)[:, 1]
        return out

    def decision_path(self, X) -> pd.DataFrame:
        self._check_fitted()
        base = self.base_probabilities(X)
        out = base.copy()
        total = np.zeros(len(base), dtype=float)
        for name in self.base_models:
            out[f"contrib_{name}"] = base[f"p_{name}"] * self.weights_[name]
            total += out[f"contrib_{name}"].to_numpy()
        out["fusion_probability"] = total
        out["prediction"] = (total >= DEFAULT_THRESHOLD).astype(int)
        return out

    def fusion_weights(self) -> dict[str, float]:
        if self.weights_ is None:
            raise RuntimeError("Fusion weights are not available before fitting.")
        return dict(self.weights_)

    def cv_score(self, X, y, panel: Sequence[str] | None = None) -> dict:
        self._check_fitted()
        Xdf = self._to_frame(X)
        panel = list(panel or self.panel_)
        y = np.asarray(y, dtype=int)
        col_idx = [list(Xdf.columns).index(c) for c in panel]
        auc_m, auc_s, acc_m, acc_s = _score_panel_cv(
            Xdf.to_numpy(float), y, col_idx, self.params_, self.base_models,
            self.random_state, self.n_splits, weights=self.weights_,
        )
        return {"cv_auc_mean": auc_m, "cv_auc_sd": auc_s,
                "cv_accuracy_mean": acc_m, "cv_accuracy_sd": acc_s}

    def evaluate_at_youden(self, X, y) -> tuple[float, dict]:
        prob = self.predict_proba(X)
        return youden_threshold(y, prob)


def make_validation_cohorts(discovery: pd.DataFrame, train_fraction: float = 0.70,
                            seed: int = RANDOM_STATE,
                            group_col: str = "group"):
    from sklearn.model_selection import train_test_split

    train_idx, val_idx = train_test_split(
        np.arange(len(discovery)), train_size=train_fraction,
        random_state=seed, stratify=discovery[group_col],
    )
    return discovery.iloc[train_idx].reset_index(drop=True), \
        discovery.iloc[val_idx].reset_index(drop=True)
