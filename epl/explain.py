"""Evidence and model sensitivity for one prediction.

Two different things, kept apart on purpose:
  * drivers():  how the probability moves when one model input is set to league average. This describes
                the model, not football causation.
  * evidence(): plain facts from past matches, with their sample size.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .features import FEATURE_GROUPS, LeagueState


def drivers(bundle, X: pd.DataFrame, state: LeagueState, home: str, away: str, model: str) -> pd.DataFrame:
    """Change in home and away win probability due to each input, in percentage points."""
    mod = bundle.models[model]
    base = mod.predict_proba(X)[0]
    rows = []

    def add(name, alt):
        p = mod.predict_proba(alt)[0]
        rows.append({"factor": name, "home_pp": 100 * (base[0] - p[0]), "draw_pp": 100 * (base[1] - p[1]), "away_pp": 100 * (base[2] - p[2])})

    if model == "poisson":
        hs, as_, lg = state.strength(home), state.strength(away), state.league_avg()
        H, A = C.display(home), C.display(away)
        for name, col, v in ((f"{H} attack rating", "log_mu_home", hs["attack"]), (f"{A} defence rating", "log_mu_home", as_["defence"]),
                             (f"{A} attack rating", "log_mu_away", as_["attack"]), (f"{H} defence rating", "log_mu_away", hs["defence"])):
            add(name, X.assign(**{col: X[col] - np.log(v)}))
        add("Gap in Elo rating", X.assign(elo_diff=0.0))
        # Neutral ground: both teams get the average of the home and away rates.
        mid = (np.log(lg["home"]) + np.log(lg["away"])) / 2
        venue = bundle.models["poisson"].beta[1]
        neutral = X.assign(log_mu_home=X.log_mu_home + mid - np.log(lg["home"]), log_mu_away=X.log_mu_away + mid - np.log(lg["away"]))
        lh, la = bundle.models["poisson"].rates(neutral)
        from .models import outcome_probs, score_matrices
        p = outcome_probs(score_matrices(lh * np.exp(-venue / 2), la * np.exp(venue / 2), bundle.models["poisson"].rho))[0]
        rows.append({"factor": "Home advantage", "home_pp": 100 * (base[0] - p[0]), "draw_pp": 100 * (base[1] - p[1]), "away_pp": 100 * (base[2] - p[2])})
    else:
        for g, cols in FEATURE_GROUPS.items():
            add(g, X.assign(**{c: bundle.medians[c] for c in cols}))
    d = pd.DataFrame(rows)
    return d.reindex((d.home_pp - d.away_pp).abs().sort_values(ascending=False).index).reset_index(drop=True)


def _rec(rows) -> str:
    w, d, l = (sum(r["pts"] == k for r in rows) for k in (3, 1, 0))
    return f"{w}W {d}D {l}L"


def _avg(rows, k):
    v = [r[k] for r in rows if r[k] == r[k]]
    return float(np.mean(v)) if v else np.nan


def evidence(state: LeagueState, home: str, away: str, date, cups: pd.DataFrame | None = None, scheduled: dict | None = None) -> list[dict]:
    """Facts for the match card. `edge` names who the fact favours: home, away or even."""
    H, A = C.display(home), C.display(away)
    hl, al = list(state.teams[home].log), list(state.teams[away].log)
    out: list[dict] = []

    def add(topic, text, edge, n, small=5):
        out.append({"topic": topic, "text": text + (f" Small sample: {n} matches." if n < small else ""), "edge": edge, "n": n})

    def lean(x, y, tol, high=True):
        if not (x == x and y == y) or abs(x - y) <= tol:
            return "even"
        return "home" if (x > y) == high else "away"

    h5, a5 = hl[-5:], al[-5:]
    if h5 and a5:
        hp, ap = sum(r["pts"] for r in h5), sum(r["pts"] for r in a5)
        add("Recent form", f"{H} have won {sum(r['pts'] == 3 for r in h5)} of their last {len(h5)} league matches ({_rec(h5)}, {hp} points). "
            f"{A} have won {sum(r['pts'] == 3 for r in a5)} of their last {len(a5)} ({_rec(a5)}, {ap} points).", lean(hp, ap, 1), min(len(h5), len(a5)))
    hv, av = [r for r in hl if r["venue"] == "H"][-10:], [r for r in al if r["venue"] == "A"][-10:]
    if hv and av:
        n = min(len(hv), len(av))
        add("Attack by venue", f"{H} average {_avg(hv, 'gf'):.1f} goals over their last {len(hv)} home matches. {A} average {_avg(av, 'gf'):.1f} over their last {len(av)} away.",
            lean(_avg(hv, "gf"), _avg(av, "gf"), 0.25), n)
        add("Defence by venue", f"{H} concede {_avg(hv, 'ga'):.1f} goals a match at home (last {len(hv)}). {A} concede {_avg(av, 'ga'):.1f} away (last {len(av)}).",
            lean(_avg(hv, "ga"), _avg(av, "ga"), 0.25, high=False), n)
    h10, a10 = hl[-10:], al[-10:]
    hx, ax = _avg(h10, "xgf") - _avg(h10, "xga"), _avg(a10, "xgf") - _avg(a10, "xga")
    if hx == hx and ax == ax:
        add("Chance quality (xG)", f"Over the last {min(len(h10), len(a10))} matches {H} have an xG difference of {hx:+.2f} a match and {A} {ax:+.2f}.", lean(hx, ax, 0.2), min(len(h10), len(a10)))
    order = state.positions()
    top = set(sorted(state.current, key=lambda t: -state.teams[t].elo)[:6])
    for t, name, log, side, other in ((home, H, hl, "home", "away"), (away, A, al, "away", "home")):
        v = [r for r in log[-38:] if r["opp"] in top]
        if len(v) >= 3 and ((side == "home") == (away in top)):
            opp = away if side == "home" else home
            if opp in top:
                gap = _avg(v, "ga") - _avg(log[-38:], "ga")
                add("Against strong sides", f"{name} concede {_avg(v, 'ga'):.1f} goals a match against the six highest-rated sides (last {len(v)}), "
                    f"compared with {_avg(log[-38:], 'ga'):.1f} overall.", other if gap > 0.25 else side if gap < -0.25 else "even", len(v))
    hs, as_ = state.teams[home], state.teams[away]
    if hs.played and as_.played:
        add("League position", f"{H} are {_ord(order[home])} with {hs.pts} points from {hs.played}. {A} are {_ord(order[away])} with {as_.pts} from {as_.played}.",
            lean(hs.pts / hs.played, as_.pts / as_.played, 0.25), min(hs.played, as_.played))
    meets = list(state.h2h[frozenset((home, away))])[-6:]
    if meets:
        g = [r["gd"] if r["home"] == home else -r["gd"] for r in meets]
        w, d, l = sum(x > 0 for x in g), sum(x == 0 for x in g), sum(x < 0 for x in g)
        add("Head to head", f"In the last {len(meets)} league meetings since 2000 {H} won {w}, drew {d} and lost {l}.", lean(w, l, 1), len(meets))
    if hl and al:
        d = pd.Timestamp(date).normalize()

        def last(t, log):
            cand = [(log[-1]["date"], "league")]
            if cups is not None and len(cups):
                c = cups[(cups.team == t) & (cups.date < d)]
                if len(c):
                    cand.append((c.date.max(), str(c.sort_values("date").tournament.iloc[-1]).replace("-", " ")))
            if scheduled and scheduled.get(t):
                cand.append((scheduled[t][-1], "league, still to be played"))
            return max(cand)
        (hd, hc), (ad, ac) = last(home, hl), last(away, al)
        rh, ra = (d - hd).days, (d - ad).days
        if max(rh, ra) <= 30:
            add("Rest", f"{H} have {rh} days between matches (previous: {hc}). {A} have {ra} (previous: {ac}).", lean(min(rh, 7), min(ra, 7), 1), 99)
    return out


def _ord(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def comparison(state: LeagueState, home: str, away: str) -> pd.DataFrame:
    """Side-by-side averages over the last ten league matches, for the evidence chart."""
    rows = []
    for t, side in ((home, "home"), (away, "away")):
        v = list(state.teams[t].log)[-10:]
        rows.append({"side": side, "Points": _avg(v, "pts"), "Goals scored": _avg(v, "gf"), "Goals conceded": _avg(v, "ga"), "xG created": _avg(v, "xgf"),
                     "xG conceded": _avg(v, "xga"), "Shots on target": _avg(v, "sotf")})
    return pd.DataFrame(rows).set_index("side").T
