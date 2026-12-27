"""Cached access to the pipeline outputs."""
import json

import pandas as pd
import streamlit as st

from epl import backtest as B, config as C, models as M, pipeline as P, store
from epl.data import clean


def stamp() -> float:
    """Changes whenever the pipeline writes new outputs, which refreshes every cache."""
    return max(f.stat().st_mtime for f in (P.F_BUNDLE, P.F_BT, P.F_X, C.PROCESSED / "matches.csv"))


def ready() -> bool:
    return all(f.exists() for f in (P.F_BUNDLE, P.F_BT, P.F_X, P.F_REP))


@st.cache_resource(show_spinner="Loading models and match history", max_entries=1)
def _engine(_v):
    e = P.load_engine()
    store.settle(e.m)
    return e


def engine():
    return _engine(stamp())


@st.cache_data(max_entries=2)
def _report(_v):
    return json.loads(P.F_REP.read_text()), clean.load_report()


def report():
    return _report(P.F_REP.stat().st_mtime + stamp())


@st.cache_data(show_spinner="Forecasting upcoming fixtures", max_entries=2)
def _upcoming(_v, n):
    e = engine()
    rows = []
    for r in e.fixtures.head(n).itertuples():
        p = e.predict(r.home, r.away, r.kickoff)
        rows.append({"home": r.home, "away": r.away, "kickoff": r.kickoff, "gameweek": r.gameweek, "p": p.probs.tolist(), "score": (int(p.goals["score_h"]), int(p.goals["score_a"]))})
    return rows


def upcoming(n=13):
    return _upcoming(stamp(), n)


@st.cache_data(max_entries=2)
def _backtest(_v):
    bt = pd.read_parquet(P.F_BT)
    k = json.loads(P.F_REP.read_text())["champion"]
    p = B.probs(bt, k)
    bt[["p_home", "p_draw", "p_away"]] = p
    bt["pick"] = [C.OUTCOMES[i] for i in p.argmax(axis=1)]
    bt["confidence"] = p.max(axis=1)
    bt["correct"] = bt.pick == bt.result
    return bt


def backtest():
    return _backtest(stamp())


def model_name(k: str) -> str:
    return M.MODEL_NAMES[k]
