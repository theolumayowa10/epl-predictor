"""End-to-end steps shared by the command line and the app."""
from __future__ import annotations

import json
import logging
from importlib.metadata import version

import joblib
import pandas as pd

from . import backtest as B
from . import config as C
from . import features as F
from . import models as M
from . import store
from .data import clean, collect
from .predict import Engine

log = logging.getLogger("epl")
F_X, F_BT, F_REP, F_BUNDLE = C.PROCESSED / "features.parquet", C.PROCESSED / "backtest.parquet", C.PROCESSED / "report.json", C.MODELS / "bundle.joblib"


def current_season() -> int:
    return C.season_of(pd.Timestamp.now())


def refresh(download: bool = True) -> dict:
    """Download, clean, rebuild features, refit the production models and settle stored predictions."""
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    C.MODELS.mkdir(parents=True, exist_ok=True)
    s = current_season()
    if download:
        collect.collect_all(s)
    rep = clean.build(s)
    train()
    rep["settled"] = store.settle(clean.load_matches())
    return rep


def train() -> None:
    m = clean.load_matches()
    X, _ = F.build(m, clean.load_fixtures())
    X.to_parquet(F_X)
    joblib.dump({"versions": _versions(), "bundle": M.Bundle().fit(X, m)}, F_BUNDLE, compress=3)


def _versions() -> dict:
    return {k: version(k) for k in ("numpy", "pandas", "scikit-learn", "xgboost", "statsmodels")}


def load_bundle() -> M.Bundle:
    """Saved models only load safely under the library versions that made them. Otherwise refit (about 30 seconds)."""
    try:
        d = joblib.load(F_BUNDLE)
        if d["versions"] == _versions():
            return d["bundle"]
    except Exception as e:
        log.warning("Saved models could not be read: %s", e)
    log.info("Library versions differ from the saved models. Refitting.")
    train()
    return joblib.load(F_BUNDLE)["bundle"]


def backtest() -> dict:
    m, X = clean.load_matches(), pd.read_parquet(F_X)
    bt = B.run(X, m)
    bt.to_parquet(F_BT)
    rep = B.full_report(bt)
    F_REP.write_text(json.dumps(rep, indent=1))
    return rep


def load_engine() -> Engine:
    m, X = clean.load_matches(), pd.read_parquet(F_X)
    if len(m) != len(X):
        raise RuntimeError("Features are older than the match table. Run: python -m epl refresh")
    return Engine(m, clean.load_fixtures(), X, pd.read_parquet(F_BT), load_bundle(), json.loads(F_REP.read_text())["champion"], clean.load_cups())


def predict_upcoming(engine: Engine | None = None, days: int = 10) -> int:
    """Save a forecast for every fixture that kicks off in the next `days` days. Matches already started are skipped."""
    engine = engine or load_engine()
    f, t = engine.fixtures, store.now()
    if not len(f):
        return 0
    f = f[(f.kickoff > t) & (f.kickoff <= t + pd.Timedelta(days=days))]
    for r in f.itertuples():
        store.save(engine.predict(r.home, r.away, r.kickoff), kickoff=r.kickoff)
    return len(f)
