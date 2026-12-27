"""Leakage-safe feature engineering.

One class, `LeagueState`, holds everything known up to a point in time. `features()` only reads the
state; `update()` is the only way a result enters it. Backtest rows and live predictions use the same
code, so there is no train/serve skew. Matches on the same calendar day never inform each other.
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd

from . import config as C

# Rating settings were compared on the development seasons (2012-13 to 2018-19) only.
ELO_K, ELO_HOME, ELO_MEAN, ELO_REVERT = 15.0, 65.0, 1500.0, 0.20
DECAY = 0.975         # weight of a match falls by 2.5% with each later match
PRIOR_MATCHES = 10.0  # shrinkage of strength ratings toward the league average
HISTORY = 60


def _mean(v, default=np.nan):
    v = [x for x in v if x == x]
    return float(sum(v) / len(v)) if v else default


class TeamState:
    def __init__(self, elo: float):
        self.elo = elo
        self.log: deque = deque(maxlen=HISTORY)   # most recent last
        self.reset_season()

    def reset_season(self):
        self.pts = self.gf = self.ga = self.played = self.won = self.drawn = self.lost = 0


class LeagueState:
    def __init__(self):
        self.teams: dict[str, TeamState] = {}
        self.season: int | None = None
        self.current: set[str] = set()
        self.h2h: dict = defaultdict(lambda: deque(maxlen=10))
        self.recent: deque = deque()              # last 380 league matches: (home goals, away goals, home xg, away xg)
        self._sum, self._n = np.zeros(4), np.zeros(4)
        self.promoted: set[str] = set()

    # ---------- season handling ----------
    def start_season(self, season: int, teams: set[str]):
        """Regress ratings to the mean; promoted sides start at the average rating of those they replace."""
        if season == self.season:
            return
        gone = self.current - teams
        entry = _mean([self.teams[t].elo for t in gone], ELO_MEAN - 100 if self.current else ELO_MEAN)
        self.promoted = teams - self.current if self.current else set()
        for t in teams:
            if t not in self.current:
                self.teams[t] = TeamState(entry)   # old top-flight form is stale: start clean
            else:
                s = self.teams[t]
                s.elo += ELO_REVERT * (ELO_MEAN - s.elo)
                s.reset_season()
        self.season, self.current = season, set(teams)

    # ---------- reading ----------
    def table(self) -> pd.DataFrame:
        rows = [{"team": t, "played": s.played, "won": s.won, "drawn": s.drawn, "lost": s.lost, "gf": s.gf, "ga": s.ga,
                 "gd": s.gf - s.ga, "points": s.pts} for t in self.current for s in [self.teams[t]]]
        d = pd.DataFrame(rows).sort_values(["points", "gd", "gf", "team"], ascending=[False, False, False, True])
        d.insert(0, "position", range(1, len(d) + 1))
        return d.reset_index(drop=True)

    def positions(self) -> dict[str, int]:
        key = lambda t: (-self.teams[t].pts, self.teams[t].ga - self.teams[t].gf, -self.teams[t].gf, t)
        return {t: i for i, t in enumerate(sorted(self.current, key=key), 1)}

    def league_avg(self) -> dict:
        """Mean goals and xG by venue over the last 380 league matches, steadied by a small prior."""
        prior, n0 = np.array([1.5, 1.15, 1.5, 1.15]), 40
        v = (self._sum + n0 * prior) / (self._n + n0)
        return dict(zip(("home", "away", "xhome", "xaway"), map(float, v)))

    def strength(self, team: str) -> dict:
        """Opponent-blind attack and defence indices: 1.0 is league average.

        Each match compares goals and xG with the league average for that venue, so home-heavy runs do
        not inflate a rating. Newer matches weigh more and small samples shrink toward 1.0.
        """
        log = self.teams[team].log
        w = DECAY ** np.arange(len(log) - 1, -1, -1.0)

        def idx(key):
            v = np.array([r[key] for r in log], dtype=float)
            ok = np.isfinite(v)
            return float((np.sum(w[ok] * v[ok]) + PRIOR_MATCHES) / (np.sum(w[ok]) + PRIOR_MATCHES)) if len(v) else 1.0

        ag, dg, ax, dx = idx("rel_gf"), idx("rel_ga"), idx("rel_xgf"), idx("rel_xga")
        return {"att_goals": ag, "def_goals": dg, "att_xg": ax, "def_xg": dx, "attack": (ag + ax) / 2, "defence": (dg + dx) / 2}

    def _team(self, team: str, date, venue: str, pos: dict) -> dict:
        s = self.teams[team]
        log = list(s.log)
        l5, l10 = log[-5:], log[-10:]
        ven = [r for r in log if r["venue"] == venue][-10:]
        f = {}
        for name, rows in (("5", l5), ("10", l10)):
            for k in ("gf", "ga", "xgf", "xga", "pts"):
                f[f"{k}{name}"] = _mean([r[k] for r in rows])
        for k in ("sotf", "sota"):
            f[f"{k}10"] = _mean([r[k] for r in l10])
        for k in ("gf", "ga", "pts", "xgf", "xga"):
            f[f"venue_{k}"] = _mean([r[k] for r in ven])
        streak = {"win": 0, "draw": 0, "loss": 0, "unbeaten": 0, "winless": 0}
        recent_first = log[::-1]
        for key, good in (("win", {3}), ("draw", {1}), ("loss", {0}), ("unbeaten", {1, 3}), ("winless", {0, 1})):
            for r in recent_first:
                if r["pts"] not in good:
                    break
                streak[key] += 1
        f |= {f"{k}_streak": min(v, 10) for k, v in streak.items()}
        f |= {k: v for k, v in self.strength(team).items()}
        f["elo"] = s.elo
        f["opp_elo5"] = _mean([r["opp_elo"] for r in l5])
        f["rest"] = min((date - log[-1]["date"]).days, 14) if log else 14
        f["load14"] = sum((date - r["date"]).days <= 14 for r in log)
        f["position"] = pos[team]
        f["season_ppg"] = (s.pts + 1.35 * 4) / (s.played + 4)     # shrunk to a typical 1.35 points a game
        f["season_gd"] = (s.gf - s.ga) / (s.played + 4)
        f["promoted"] = float(team in self.promoted)
        return f

    def features(self, home: str, away: str, date) -> dict:
        date = pd.Timestamp(date)
        pos = self.positions()
        h, a = self._team(home, date, "H", pos), self._team(away, date, "A", pos)
        f = {f"h_{k}": v for k, v in h.items()} | {f"a_{k}": v for k, v in a.items()}
        f["elo_diff"] = h["elo"] - a["elo"]
        meets = list(self.h2h[frozenset((home, away))])[-6:]
        # Points per game for today's home side in recent meetings, shrunk: small samples say little.
        hp = [3 if (r["gd"] if r["home"] == home else -r["gd"]) > 0 else 1 if r["gd"] == 0 else 0 for r in meets]
        gd = [np.clip(r["gd"] if r["home"] == home else -r["gd"], -3, 3) for r in meets]
        f["h2h_ppg"] = (sum(hp) + 1.37 * 4) / (len(hp) + 4)
        f["h2h_gd"] = float(sum(gd)) / (len(gd) + 4)
        lg = self.league_avg()
        f["league_home_edge"] = lg["home"] - lg["away"]
        f["log_mu_home"] = np.log(lg["home"] * h["attack"] * a["defence"])
        f["log_mu_away"] = np.log(lg["away"] * a["attack"] * h["defence"])
        f["round"] = min(self.teams[home].played, self.teams[away].played)
        return f

    # ---------- writing ----------
    def _add_recent(self, row: tuple, sign: int = 1):
        v = np.array(row, dtype=float)
        ok = np.isfinite(v)
        self._sum += sign * np.where(ok, v, 0.0)
        self._n += sign * ok
        if sign > 0:
            self.recent.append(row)
            if len(self.recent) > 380:
                self._add_recent(self.recent.popleft(), -1)

    def update(self, m) -> None:
        lg = self.league_avg()
        h, a = self.teams[m.home], self.teams[m.away]
        hg, ag = float(m.home_goals), float(m.away_goals)
        hx = m.home_xg if m.home_xg == m.home_xg else m.home_xg_est
        ax = m.away_xg if m.away_xg == m.away_xg else m.away_xg_est
        hp, ap = (3, 0) if hg > ag else (1, 1) if hg == ag else (0, 3)
        base = {"date": m.date, "season": m.season}
        h.log.append(base | {"venue": "H", "opp": m.away, "gf": hg, "ga": ag, "xgf": hx, "xga": ax, "pts": hp, "sotf": m.home_sot, "sota": m.away_sot,
                             "opp_elo": a.elo, "rel_gf": hg / lg["home"], "rel_ga": ag / lg["away"], "rel_xgf": hx / lg["xhome"], "rel_xga": ax / lg["xaway"]})
        a.log.append(base | {"venue": "A", "opp": m.home, "gf": ag, "ga": hg, "xgf": ax, "xga": hx, "pts": ap, "sotf": m.away_sot, "sota": m.home_sot,
                             "opp_elo": h.elo, "rel_gf": ag / lg["away"], "rel_ga": hg / lg["home"], "rel_xgf": ax / lg["xaway"], "rel_xga": hx / lg["xhome"]})
        exp = 1 / (1 + 10 ** (-(h.elo + ELO_HOME - a.elo) / 400))
        margin = np.log1p(abs(hg - ag)) / np.log(2) if hg != ag else 1.0
        d = ELO_K * margin * ((1.0 if hg > ag else 0.5 if hg == ag else 0.0) - exp)
        h.elo += d
        a.elo -= d
        for s, gf, ga, p in ((h, hg, ag, hp), (a, ag, hg, ap)):
            s.played += 1; s.gf += int(gf); s.ga += int(ga); s.pts += p
            s.won += p == 3; s.drawn += p == 1; s.lost += p == 0
        self.h2h[frozenset((m.home, m.away))].append({"home": m.home, "gd": hg - ag, "hg": int(hg), "ag": int(ag), "date": m.date})
        self._add_recent((hg, ag, hx, ax))


def season_teams(matches: pd.DataFrame, fixtures: pd.DataFrame | None = None) -> dict[int, set]:
    """Who is in the league each season. The line-up is public before the season starts."""
    d = matches[["season", "home", "away"]]
    if fixtures is not None and len(fixtures):
        d = pd.concat([d, fixtures[["season", "home", "away"]]])
    return {int(s): set(g.home) | set(g.away) for s, g in d.groupby("season")}


def build(matches: pd.DataFrame, fixtures: pd.DataFrame | None = None, collect: bool = True) -> tuple[pd.DataFrame, LeagueState]:
    """Replay every match in date order. Returns the pre-match feature table and the final state."""
    st, rows, teams = LeagueState(), [], season_teams(matches, fixtures)
    for date, day in matches.groupby("date", sort=True):
        st.start_season(int(day.season.iloc[0]), teams[int(day.season.iloc[0])])
        day = list(day.itertuples())
        if collect:
            rows += [st.features(m.home, m.away, m.date) | {"idx": m.Index} for m in day]   # read first
        for m in day:
            st.update(m)                                                                    # write after
    if not collect:
        return pd.DataFrame(), st
    return pd.DataFrame(rows).set_index("idx").loc[matches.index], st


def state_before(matches: pd.DataFrame, date, season: int, fixtures=None) -> LeagueState:
    """State using only matches played before `date`, rolled into `season` if it has not started yet."""
    _, st = build(matches[matches.date < pd.Timestamp(date).normalize()], fixtures, collect=False)
    teams = season_teams(matches, fixtures)
    if season in teams:
        st.start_season(season, teams[season])
    return st


_PER_TEAM = ["gf5", "ga5", "xgf5", "xga5", "pts5", "gf10", "ga10", "xgf10", "xga10", "pts10", "sotf10", "sota10", "venue_gf", "venue_ga", "venue_pts",
             "venue_xgf", "venue_xga", "win_streak", "draw_streak", "loss_streak", "unbeaten_streak", "winless_streak", "attack", "defence", "elo", "opp_elo5",
             "rest", "load14", "position", "season_ppg", "season_gd", "promoted"]
FEATURES = [f"{s}_{k}" for k in _PER_TEAM for s in ("h", "a")] + ["elo_diff", "h2h_ppg", "h2h_gd", "league_home_edge", "log_mu_home", "log_mu_away", "round"]

# Used by the explanation engine: which inputs express which idea.
_G = {
    "Overall team strength (Elo, league position)": ["elo", "position", "season_ppg", "season_gd", "promoted"],
    "Attack and defence ratings": ["attack", "defence"],
    "Recent form and streaks": ["pts5", "pts10", "win_streak", "draw_streak", "loss_streak", "unbeaten_streak", "winless_streak", "opp_elo5"],
    "Recent goals, xG and shots": ["gf5", "ga5", "gf10", "ga10", "xgf5", "xga5", "xgf10", "xga10", "sotf10", "sota10"],
    "Home and away record": ["venue_gf", "venue_ga", "venue_pts", "venue_xgf", "venue_xga"],
    "Rest and fixture congestion": ["rest", "load14"],
}
FEATURE_GROUPS = {g: [f"{s}_{k}" for k in ks for s in ("h", "a")] for g, ks in _G.items()}
FEATURE_GROUPS["Overall team strength (Elo, league position)"].append("elo_diff")
FEATURE_GROUPS["Attack and defence ratings"] += ["log_mu_home", "log_mu_away"]
FEATURE_GROUPS["Head-to-head record"] = ["h2h_ppg", "h2h_gd"]
