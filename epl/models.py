"""The five models, the calibrated ensemble and the scoreline mathematics.

Outcome order is always H, D, A.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.miscmodels.ordinal_model import OrderedModel
from xgboost import XGBClassifier

from . import config as C
from .features import FEATURES

MAX_GOALS = 10
MODEL_NAMES = {"logistic": "Logistic Regression", "forest": "Random Forest", "xgboost": "XGBoost", "poisson": "Poisson Regression", "elo": "Elo Rating Model",
               "ensemble": "Calibrated Ensemble"}
BASE = ["logistic", "forest", "xgboost", "poisson", "elo"]

# Chosen by scripts/tune.py on the development seasons (2012-13 to 2018-19) only.
PARAMS = {"logistic_alpha": 300.0, "forest_leaf": 40, "xgb_depth": 2, "xgb_rounds": 200}


def y_index(m: pd.DataFrame) -> np.ndarray:
    return m.result.map({"H": 0, "D": 1, "A": 2}).to_numpy()


# ---------- classifiers ----------
class SklearnOutcome:
    """Logistic regression, random forest and XGBoost share this wrapper."""

    def __init__(self, est):
        self.est = est

    def fit(self, X, m):
        self.est.fit(X[FEATURES], y_index(m))
        return self

    def predict_proba(self, X):
        return np.asarray(self.est.predict_proba(X[FEATURES]), dtype=float)


def make_logistic(p):
    return SklearnOutcome(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(alpha=p["logistic_alpha"], max_iter=3000)))


def make_forest(p):
    return SklearnOutcome(make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(
        n_estimators=400, min_samples_leaf=p["forest_leaf"], max_features="sqrt", n_jobs=1, random_state=C.RANDOM_STATE)))


def make_xgb(p):
    return SklearnOutcome(XGBClassifier(n_estimators=p["xgb_rounds"], max_depth=p["xgb_depth"], learning_rate=0.03, subsample=0.8, colsample_bytree=0.5,
                                        min_child_weight=20, reg_lambda=5.0, objective="multi:softprob", n_jobs=1, random_state=C.RANDOM_STATE))


class EloModel:
    """Ordered logit on the Elo gap alone: home advantage and the draw band are the two fitted cut points."""

    def fit(self, X, m):
        y = pd.Series(pd.Categorical(m.result.values, categories=["A", "D", "H"], ordered=True))
        r = OrderedModel(y, X[["elo_diff"]].to_numpy() / 400, distr="logit").fit(method="bfgs", disp=False)
        self.beta = float(r.params.iloc[0])
        self.cuts = np.asarray(r.model.transform_threshold_params(np.asarray(r.params)))[1:3]
        return self

    def predict_proba(self, X):
        z = self.beta * X["elo_diff"].to_numpy() / 400
        cdf = lambda c: 1 / (1 + np.exp(-(c - z)))
        a, ad = cdf(self.cuts[0]), cdf(self.cuts[1])
        return np.column_stack([1 - ad, ad - a, a])


# ---------- goals ----------
def _goal_design(X: pd.DataFrame, side: str) -> np.ndarray:
    """One row per team per match: expected goals from ratings, Elo advantage, venue."""
    s, home = (1.0, 1.0) if side == "home" else (-1.0, 0.0)
    return np.column_stack([np.ones(len(X)), np.full(len(X), home), X[f"log_mu_{side}"], s * X["elo_diff"] / 400])


class PoissonModel:
    """Poisson GLM for goals with a Dixon-Coles correction for low scores."""

    def __init__(self, home_col="home_goals", away_col="away_goals"):
        self.cols = (home_col, away_col)
        self.rho = 0.0

    def fit(self, X, m):
        ok = m[list(self.cols)].notna().all(axis=1).to_numpy()
        X, m = X[ok], m[ok]
        D = np.vstack([_goal_design(X, "home"), _goal_design(X, "away")])
        y = np.concatenate([m[self.cols[0]], m[self.cols[1]]]).astype(float)
        res = sm.GLM(y, D, family=sm.families.Poisson()).fit()
        self.beta, self.se = np.asarray(res.params), np.asarray(res.bse)
        lh, la = self.rates(X)
        h, a = m[self.cols[0]].to_numpy(), m[self.cols[1]].to_numpy()
        self.rho = float(minimize_scalar(lambda r: -np.sum(np.log(np.clip(_dc_tau(h, a, lh, la, r), 1e-9, None))), bounds=(-0.2, 0.2), method="bounded").x)
        return self

    def rates(self, X):
        return tuple(np.exp(np.clip(_goal_design(X, s) @ self.beta, -4, 2)) for s in ("home", "away"))

    def matrices(self, X):
        return score_matrices(*self.rates(X), self.rho)

    def predict_proba(self, X):
        return outcome_probs(self.matrices(X))


def _dc_tau(h, a, lh, la, rho):
    t = np.ones(np.broadcast(h, a, lh, la).shape)
    t = np.where((h == 0) & (a == 0), 1 - lh * la * rho, t)
    t = np.where((h == 0) & (a == 1), 1 + lh * rho, t)
    t = np.where((h == 1) & (a == 0), 1 + la * rho, t)
    return np.where((h == 1) & (a == 1), 1 - rho, t)


def score_matrices(lh, la, rho) -> np.ndarray:
    """P(home scores i, away scores j), shape (n, 11, 11), each summing to 1."""
    lh, la = np.atleast_1d(lh)[:, None], np.atleast_1d(la)[:, None]
    g = np.arange(MAX_GOALS + 1)
    M = poisson.pmf(g, lh)[:, :, None] * poisson.pmf(g, la)[:, None, :]
    M = np.clip(M * _dc_tau(g[None, :, None], g[None, None, :], lh[:, :, None], la[:, :, None], rho), 0, None)
    return M / M.sum(axis=(1, 2), keepdims=True)


_I, _J = np.indices((MAX_GOALS + 1, MAX_GOALS + 1))
REGIONS = [_I > _J, _I == _J, _I < _J]


def outcome_probs(M: np.ndarray) -> np.ndarray:
    return np.column_stack([M[:, r].sum(axis=1) for r in REGIONS])


def reconcile(M: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Rescale the win, draw and loss regions so the scoreline grid agrees with the final 1X2 probabilities."""
    q, out = outcome_probs(M), M.copy()
    for k, r in enumerate(REGIONS):
        out[:, r] *= (p[:, k] / q[:, k])[:, None]
    return out


def markets(M: np.ndarray) -> pd.DataFrame:
    """All goal markets from the scoreline grid, so every number on a match card is consistent."""
    total = _I + _J
    top = M.reshape(len(M), -1).argmax(axis=1)
    return pd.DataFrame({
        "exp_home": (M * _I).sum(axis=(1, 2)), "exp_away": (M * _J).sum(axis=(1, 2)), "over25": M[:, total >= 3].sum(axis=1),
        "btts": M[:, (_I > 0) & (_J > 0)].sum(axis=1), "home_cs": M[:, :, 0].sum(axis=1), "away_cs": M[:, 0, :].sum(axis=1),
        "score_h": top // (MAX_GOALS + 1), "score_a": top % (MAX_GOALS + 1), "score_p": M.reshape(len(M), -1).max(axis=1)})


# ---------- ensemble ----------
def temper(p: np.ndarray, t: float) -> np.ndarray:
    q = np.clip(p, 1e-9, 1) ** (1 / t)
    return q / q.sum(axis=1, keepdims=True)


@dataclass
class Blend:
    """Weighted average of the five models, then temperature scaling. Learned only from earlier out-of-sample predictions."""
    weights: dict = field(default_factory=lambda: {k: 1 / len(BASE) for k in BASE})
    temperature: float = 1.0
    n_fit: int = 0

    def fit(self, probs: dict[str, np.ndarray], y: np.ndarray) -> "Blend":
        if len(y) < 300:
            return self
        P = np.stack([probs[k] for k in BASE])       # models x matches x 3
        rows = np.arange(len(y))

        def loss(v):
            w = np.exp(v[:-1] - v[:-1].max())
            w /= w.sum()
            q = temper(np.tensordot(w, P, axes=1), np.exp(v[-1]))
            # Small pull toward equal weights: the five models agree closely, so raw optimal weights are unstable.
            return -np.log(np.clip(q[rows, y], 1e-9, 1)).mean() + 0.002 * np.sum((w - 1 / len(w)) ** 2)

        v = minimize(loss, np.zeros(len(BASE) + 1), method="L-BFGS-B", bounds=[(-6, 6)] * len(BASE) + [(-0.5, 0.5)]).x
        w = np.exp(v[:-1] - v[:-1].max())
        self.weights, self.temperature, self.n_fit = dict(zip(BASE, map(float, w / w.sum()))), float(np.exp(v[-1])), len(y)
        return self

    def predict(self, probs: dict[str, np.ndarray]) -> np.ndarray:
        return temper(sum(self.weights[k] * probs[k] for k in BASE), self.temperature)


class Bundle:
    """All base models fitted on one training window."""

    def __init__(self, params: dict | None = None):
        self.params = {**PARAMS, **(params or {})}

    def fit(self, X: pd.DataFrame, m: pd.DataFrame) -> "Bundle":
        k = (m.season >= C.TRAIN_FROM_SEASON).to_numpy()
        X, m = X[k], m[k]
        p = self.params
        self.models = {"logistic": make_logistic(p), "forest": make_forest(p), "xgboost": make_xgb(p), "poisson": PoissonModel(), "elo": EloModel()}
        for mod in self.models.values():
            mod.fit(X, m)
        self.half = PoissonModel("ht_home", "ht_away").fit(X, m)
        self.trained_through, self.n_train = str(m.date.max().date()), len(m)
        self.medians = X[FEATURES].median()
        return self

    def predict_all(self, X) -> dict[str, np.ndarray]:
        return {k: v.predict_proba(X) for k, v in self.models.items()}
