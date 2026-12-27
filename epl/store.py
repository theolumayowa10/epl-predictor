"""Prediction storage (SQLite). A prediction is never edited after it is saved; only the actual result is added."""
from __future__ import annotations

import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd

from . import config as C

SCHEMA = """CREATE TABLE IF NOT EXISTS predictions (
 id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, kind TEXT NOT NULL, season INTEGER NOT NULL, match_date TEXT NOT NULL, kickoff TEXT,
 home TEXT NOT NULL, away TEXT NOT NULL, p_home REAL NOT NULL, p_draw REAL NOT NULL, p_away REAL NOT NULL, exp_home REAL, exp_away REAL,
 score_h INTEGER, score_a INTEGER, over25 REAL, btts REAL, model TEXT, trained_through TEXT, odds_h REAL, odds_d REAL, odds_a REAL,
 actual_h INTEGER, actual_a INTEGER, settled_at TEXT)"""


def _db():
    C.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(C.DB_PATH, timeout=20)
    c.execute(SCHEMA)
    return c


def now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").tz_convert(None)


def save(pred, kickoff=None, odds=None, created=None) -> int:
    """Kinds: live (before kick-off), late (after kick-off, result not in the data yet), retrospective."""
    created = pd.Timestamp(created) if created is not None else now()
    start = pd.Timestamp(kickoff) if kickoff is not None else pred.date + pd.Timedelta(hours=11)
    kind = pred.kind if pred.kind == "retrospective" else "live" if created < start else "late"
    g, o = pred.goals, odds or (None, None, None)
    row = (created.isoformat(timespec="seconds"), kind, C.season_of(pred.date), str(pred.date.date()), str(kickoff) if kickoff is not None else None, pred.home, pred.away,
           *map(float, pred.probs), g["exp_home"], g["exp_away"], int(g["score_h"]), int(g["score_a"]), g["over25"], g["btts"], pred.champion, pred.trained_through, *o)
    with closing(_db()) as c, c:
        same = c.execute("SELECT id FROM predictions WHERE kind=? AND match_date=? AND home=? AND away=? AND trained_through=? AND model=? AND abs(p_home-?)<1e-6 AND odds_h IS ? AND odds_d IS ? AND odds_a IS ?",
                         (kind, row[3], pred.home, pred.away, pred.trained_through, pred.champion, float(pred.probs[0]), *o)).fetchone()
        if same:                      # pressing the button twice does not make two forecasts
            return same[0]
        return c.execute(f"""INSERT INTO predictions (created_at,kind,season,match_date,kickoff,home,away,p_home,p_draw,p_away,exp_home,exp_away,score_h,score_a,over25,btts,
            model,trained_through,odds_h,odds_d,odds_a) VALUES ({','.join('?' * len(row))})""", row).lastrowid


def settle(matches: pd.DataFrame) -> int:
    """Add the real score to every stored prediction whose match has now been played."""
    res = matches.drop_duplicates(["season", "home", "away"]).set_index(["season", "home", "away"])[["home_goals", "away_goals"]]
    n = 0
    with closing(_db()) as c, c:
        for i, s, h, a in c.execute("SELECT id,season,home,away FROM predictions WHERE actual_h IS NULL").fetchall():
            if (s, h, a) in res.index:
                r = res.loc[(s, h, a)]
                c.execute("UPDATE predictions SET actual_h=?, actual_a=?, settled_at=? WHERE id=?", (int(r.home_goals), int(r.away_goals), now().isoformat(timespec="seconds"), i))
                n += 1
    return n


def load() -> pd.DataFrame:
    with closing(_db()) as c:
        d = pd.read_sql("SELECT * FROM predictions ORDER BY created_at DESC, id DESC", c)
    d["pick"] = np.array(C.OUTCOMES)[d[["p_home", "p_draw", "p_away"]].to_numpy().argmax(axis=1)] if len(d) else pd.Series(dtype=object)
    done = d.actual_h.notna()
    d["actual"] = None
    d.loc[done, "actual"] = np.select([d.actual_h[done] > d.actual_a[done], d.actual_h[done] == d.actual_a[done]], ["H", "D"], "A") if done.any() else None
    d["correct"] = np.where(done, d.pick == d.actual, None)
    return d


def scored_live(d: pd.DataFrame) -> pd.DataFrame:
    """Only genuine forecasts count: the last one made before kick-off for each fixture."""
    k = d[(d.kind == "live") & d.actual.notna()]
    return k.sort_values("created_at").drop_duplicates(["season", "home", "away"], keep="last").sort_values("match_date")
