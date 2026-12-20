from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_logistic_regression(alpha: float = 1.0, max_iter: int = 5000,
                             fit_intercept: bool = True):
    try:
        return LogisticRegression(alpha=alpha, max_iter=max_iter,
                                  fit_intercept=fit_intercept)
    except TypeError:
        c = 1.0 / alpha if alpha > 0 else 1e12
        return LogisticRegression(C=c, max_iter=max_iter,
                                  fit_intercept=fit_intercept)


def galad_score(
    age: np.ndarray | float,
    sex_male: np.ndarray | int,
    afp: np.ndarray | float,
    afp_l3_pct: np.ndarray | float,
    dcp: np.ndarray | float,
) -> np.ndarray:
    age_arr = np.asarray(age, dtype=float)
    sex_arr = np.asarray(sex_male, dtype=float)
    afp_arr = np.maximum(np.asarray(afp, dtype=float), 0.3)
    afpl3_arr = np.maximum(np.asarray(afp_l3_pct, dtype=float), 0.1)
    dcp_arr = np.maximum(np.asarray(dcp, dtype=float), 0.1)
    return (
        -10.08
        + 0.09 * age_arr
        + 1.67 * sex_arr
        + 2.34 * np.log10(afp_arr)
        + 0.04 * afpl3_arr
        + 1.33 * np.log10(dcp_arr)
    )


def galad_from_dataframe(df: pd.DataFrame) -> np.ndarray:
    return galad_score(
        df["age"].to_numpy(float),
        df["sex"].to_numpy(float),
        df["AFP"].to_numpy(float),
        df["AFP_L3"].to_numpy(float),
        df["PIVKAII"].to_numpy(float),
    )


class LogisticModel:

    def __init__(self, panel: Sequence[str] | None = None, alpha: float = 1e-6,
                 max_iter: int = 5000) -> None:
        self.panel = list(panel) if panel is not None else None
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.pipeline_: Pipeline | None = None
        self.columns_: list[str] | None = None

    def fit(self, X, y) -> "LogisticModel":
        if isinstance(X, pd.DataFrame):
            self.columns_ = list(self.panel or X.columns)
            Xv = X.loc[:, self.columns_].to_numpy(float)
        else:
            Xv = np.asarray(X, dtype=float)
            self.columns_ = list(self.panel) if self.panel else [f"f{i}" for i in range(Xv.shape[1])]
        yv = np.asarray(y, dtype=int)
        self.pipeline_ = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", make_logistic_regression(alpha=self.alpha, max_iter=self.max_iter)),
        ])
        self.pipeline_.fit(Xv, yv)
        return self

    def predict_proba(self, X) -> np.ndarray:
        if self.pipeline_ is None:
            raise RuntimeError("LogisticModel is not fitted.")
        if isinstance(X, pd.DataFrame):
            Xv = X.loc[:, self.columns_].to_numpy(float)
        else:
            Xv = np.asarray(X, dtype=float)
        return self.pipeline_.predict_proba(Xv)[:, 1]

    def predict(self, X, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    @property
    def coefficients(self) -> dict[str, float]:
        if self.pipeline_ is None:
            raise RuntimeError("LogisticModel is not fitted.")
        coefs = self.pipeline_.named_steps["clf"].coef_[0]
        return {c: float(v) for c, v in zip(self.columns_, coefs)}
