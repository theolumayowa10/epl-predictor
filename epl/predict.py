"""Prediction engine: turns a fixture and a date into a full, consistent set of probabilities."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import backtest as B
from . import config as C
from . import explain
from . import features as F
from . import models as M


@dataclass
class Prediction:
    home: str
    away: str
    date: pd.Timestamp
    kind: str                       # "live" or "retrospective"
    probs: np.ndarray               # H, D, A from the selected model
    by_model: dict[str, np.ndarray]
    grid: np.ndarray
    half: np.ndarray
    goals: dict
    drivers: pd.DataFrame
    second_opinion: pd.DataFrame
    evidence: list[dict]
    comparison: pd.DataFrame
    champion: str
    trained_through: str
    data_through: str
    notes: list[str] = field(default_factory=list)

    @property
    def pick(self) -> str:
        return C.OUTCOMES[int(self.probs.argmax())]

    def top_scores(self, n=8) -> pd.DataFrame:
        o = np.argsort(self.grid.ravel())[::-1][:n]
        return pd.DataFrame({"home": o // self.grid.shape[1], "away": o % self.grid.shape[1], "p": self.grid.ravel()[o]})


class Engine:
    def __init__(self, matches, fixtures, X, bt, bundle, champion: str, cups=None):
        self.m, self.fixtures, self.X, self.bt, self.bundle, self.champion, self.cups = matches, fixtures, X, bt, bundle, champion, cups
        self.teams = F.season_teams(matches, fixtures)
        self.season = max(self.teams)
        self.data_through = matches.date.max()
        self._states: dict = {}

    def state(self, date, season: int) -> F.LeagueState:
        """Everything known before `date`. Cached, because replaying 25 seasons takes a few seconds."""
        key = (int((self.m.date < date).sum()), season)
        if key not in self._states:
            if len(self._states) > 6:
                self._states.pop(next(iter(self._states)))
            self._states[key] = F.state_before(self.m, date, season, self.fixtures)
        return self._states[key]

    def _scheduled(self, team: str, date) -> list[pd.Timestamp]:
        """League matches still to be played before `date`: they count for rest and congestion."""
        f = self.fixtures
        if not len(f):
            return []
        d = f.kickoff.dt.normalize()
        return sorted(d[((f.home == team) | (f.away == team)) & (d < date)])

    def predict(self, home: str, away: str, date) -> Prediction:
        date = pd.Timestamp(date).normalize()
        season = min(C.season_of(date), self.season)
        if home == away:
            raise ValueError("Choose two different teams.")
        for t in (home, away):
            if t not in self.teams.get(season, set()):
                raise ValueError(f"{C.display(t)} did not play in the Premier League in {C.season_label(season)}.")
        retro = date <= self.data_through
        notes = []
        if retro:
            if season < C.FIRST_BACKTEST_SEASON:
                raise ValueError(f"Retrospective predictions start in {C.season_label(C.FIRST_BACKTEST_SEASON)}, so the models have enough earlier matches to learn from.")
            # Rebuild the past: refit everything on matches before this date.
            k = self.m.date < date
            bundle = M.Bundle().fit(self.X[k], self.m[k])
            blend = B.fit_blend(self.bt, before_date=date)
            notes.append(f"Retrospective: the models were refitted on the matches before {date:%d %b %Y} only.")
        else:
            bundle, blend = self.bundle, B.fit_blend(self.bt)
            ahead = (date - self.data_through).days
            if ahead > 14:
                notes.append(f"This date is {ahead} days after the latest result in the data. Form and ratings will change before then.")
        state = self.state(date, season)
        row = state.features(home, away, date)
        sched = {home: [], away: []} if retro else {t: self._scheduled(t, date) for t in (home, away)}
        for side, t in (("h", home), ("a", away)):
            if sched[t]:
                row[f"{side}_rest"] = min((date - sched[t][-1]).days, 14)
                row[f"{side}_load14"] += sum((date - x).days <= 14 for x in sched[t])
        X = pd.DataFrame([row])
        by = bundle.predict_all(X)
        by["ensemble"] = blend.predict(by)
        p = by[self.champion]
        grid = M.reconcile(bundle.models["poisson"].matrices(X), p)
        half = bundle.half.predict_proba(X)[0]
        new = [C.display(t) for t in (home, away) if t in state.promoted and state.teams[t].played < 10]
        if new:
            notes.append(f"{' and '.join(new)} joined the division this season and have played under 10 matches, so their ratings lean on what promoted sides usually do.")
        d = lambda model: explain.drivers(bundle, X, state, home, away, model)
        return Prediction(home, away, date, "retrospective" if retro else "live", p[0], {k: v[0] for k, v in by.items()}, grid[0], half,
                          M.markets(grid).iloc[0].to_dict(), d(self.champion if self.champion in bundle.models else "poisson"), d("logistic"),
                          explain.evidence(state, home, away, date, self.cups, sched), explain.comparison(state, home, away), self.champion, bundle.trained_through,
                          str(self.m.date[self.m.date < date].max().date()), notes)
