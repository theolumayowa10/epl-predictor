"""Write web/data.json for the browser version of the predictor: python -m epl web

The page repeats the Poisson model's arithmetic in JavaScript (web/model.js), so it needs only the fitted
coefficients and today's team ratings. tests/test_web.py checks both versions agree.
"""
from __future__ import annotations

import json

import pandas as pd

from . import config as C
from . import explain, pipeline as P, store
from .data import clean

OUT = C.ROOT / "web" / "data.json"


def _r(v, n=3):
    return None if v is None or v != v else round(float(v), n)


def build(engine=None) -> dict:
    e = engine or P.load_engine()
    if e.champion != "poisson":
        raise RuntimeError(f"The web version supports the Poisson model only, but the selected model is {e.champion}.")
    store.settle(e.m)
    s, rep = e.state(e.data_through + pd.Timedelta(days=1), e.season), json.loads(P.F_REP.read_text())
    lg, pos, av = s.league_avg(), s.positions(), clean.load_availability()
    teams = {}
    for t in sorted(s.current):
        x, log = s.teams[t], list(s.teams[t].log)
        st, l5, l10 = s.strength(t), log[-5:], log[-10:]
        hv, aw = [r for r in log if r["venue"] == "H"][-10:], [r for r in log if r["venue"] == "A"][-10:]
        a = explain._avg
        out = av[av.team == t] if len(av) else av
        teams[t] = {"name": C.display(t), "att": st["attack"], "def": st["defence"], "elo": x.elo, "pos": pos[t], "pts": x.pts, "played": x.played, "w": x.won, "d": x.drawn, "l": x.lost, "gd": x.gf - x.ga,
                    "form": "".join({3: "W", 1: "D", 0: "L"}[r["pts"]] for r in l5), "hgf": _r(a(hv, "gf")), "hga": _r(a(hv, "ga")), "hn": len(hv), "agf": _r(a(aw, "gf")), "aga": _r(a(aw, "ga")), "an": len(aw),
                    "xgd": _r(a(l10, "xgf") - a(l10, "xga")), "out": [[str(p.player), p.status, str(p.news)] for p in out.itertuples()]}
    h2h = {}
    for h in teams:
        for a_ in teams:
            m = list(s.h2h[frozenset((h, a_))])[-6:] if h < a_ else []
            if m:
                g = [r["gd"] if r["home"] == h else -r["gd"] for r in m]
                h2h[f"{h}|{a_}"] = [sum(x > 0 for x in g), sum(x == 0 for x in g), sum(x < 0 for x in g)]
    po, hf = e.bundle.models["poisson"], e.bundle.half
    cur = e.m[e.m.season == e.season]
    d = store.load()
    d = d[d.kind == "live"].sort_values("created_at").drop_duplicates(["season", "home", "away"], keep="last").sort_values("match_date") if len(d) else d
    champ = next(r for r in rep["holdout"] if r["model"] == rep["champion_name"])
    base = next(r for r in rep["holdout"] if r["model"].startswith("Always"))
    mk = rep["market"]
    return {
        "updated": store.now().isoformat(timespec="minutes") + "Z", "through": str(e.data_through.date()), "season": C.season_label(e.season),
        "model": {"beta": po.beta.tolist(), "rho": po.rho, "htBeta": hf.beta.tolist(), "htRho": hf.rho, "home": lg["home"], "away": lg["away"]},
        "teams": teams, "h2h": h2h,
        "fixtures": [[r.home, r.away, r.kickoff.isoformat() + "Z"] for r in e.fixtures.itertuples()],
        "results": {f"{r.home}|{r.away}": [int(r.home_goals), int(r.away_goals), str(r.date.date())] for r in cur.itertuples()},
        "log": [{"h": r.home, "a": r.away, "date": r.match_date, "made": r.created_at + "Z", "p": [_r(r.p_home, 4), _r(r.p_draw, 4), _r(r.p_away, 4)], "score": [int(r.score_h), int(r.score_a)],
                 "actual": None if r.actual_h != r.actual_h or r.actual_h is None else [int(r.actual_h), int(r.actual_a)]} for r in d.itertuples()],
        "report": {"from": rep["holdout_from"], "n": champ["matches"], "acc": champ["accuracy"], "homeAcc": base["accuracy"], "ll": champ["log_loss"], "baseLl": base["log_loss"], "ece": champ["ece"],
                   "cal": [[_r(c["forecast"], 4), _r(c["observed"], 4), c["n"]] for c in rep["calibration"]["poisson"] if c["n"] >= 20], "models": [[r["model"], _r(r["log_loss"], 4), _r(r["accuracy"], 4)] for r in rep["holdout"]],
                   "mkN": mk["matches"], "mkLl": mk["market"]["log_loss"], "mdLl": mk["model"]["log_loss"], "sims": [[k, v["bets"], _r(v["roi"], 6), _r(v["roi_low"], 6), _r(v["roi_high"], 6)] for k, v in mk["simulations"].items()],
                   "exact": rep["extra"]["exact_score_hit_rate"]}}


def write(engine=None, public=False):
    """public=True leaves out injury news, which belongs to the source and should not be republished."""
    d = build(engine)
    if public:
        for t in d["teams"].values():
            t["out"] = None
    OUT.write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    return OUT
