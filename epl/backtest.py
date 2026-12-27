"""Walk-forward backtest.

Each test season is split in two blocks (start of season, 1 January). For every block all models are
refitted on matches strictly before the block, then predict it. Match features always use only earlier
days. Ensemble weights and temperature for season S come from out-of-sample predictions before S.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import config as C
from . import evaluate as E
from . import models as M

OUT = ["h", "d", "a"]


def blocks(m: pd.DataFrame, first=C.FIRST_BACKTEST_SEASON) -> list[pd.Index]:
    out = []
    for s in range(first, int(m.season.max()) + 1):
        g, cut = m[m.season == s], pd.Timestamp(s + 1, 1, 1)
        out += [i for i in (g.index[g.date < cut], g.index[g.date >= cut]) if len(i)]
    return out


def _run_block(X, m, idx, params):
    start = m.loc[idx, "date"].min()
    tr = m.index[m.date < start]
    assert m.loc[tr, "date"].max() < start, "training data must end before the test block"
    b = M.Bundle(params).fit(X.loc[tr], m.loc[tr])
    Xt = X.loc[idx]
    out = pd.DataFrame(index=idx)
    for k, p in b.predict_all(Xt).items():
        out[[f"{k}_{o}" for o in OUT]] = p
    out["lam_h"], out["lam_a"] = b.models["poisson"].rates(Xt)
    out["ht_lam_h"], out["ht_lam_a"] = b.half.rates(Xt)
    out["rho"], out["ht_rho"] = b.models["poisson"].rho, b.half.rho
    freq = np.bincount(M.y_index(m.loc[tr].query("season >= @C.TRAIN_FROM_SEASON")), minlength=3) / (m.loc[tr].season >= C.TRAIN_FROM_SEASON).sum()
    out[[f"baserate_{o}" for o in OUT]] = freq
    out["trained_through"] = b.trained_through
    return out


def probs(bt: pd.DataFrame, model: str) -> np.ndarray:
    return bt[[f"{model}_{o}" for o in OUT]].to_numpy()


def fit_blend(bt: pd.DataFrame, before_season: int | None = None, before_date=None) -> M.Blend:
    past = bt
    if before_season is not None:
        past = past[past.season < before_season]
    if before_date is not None:
        past = past[past.date < pd.Timestamp(before_date)]
    return M.Blend().fit({k: probs(past, k) for k in M.BASE}, M.y_index(past)) if len(past) else M.Blend()


def goal_columns(bt: pd.DataFrame, champion: str) -> pd.DataFrame:
    """Goal markets implied by the scoreline grid after it is matched to the chosen model's 1X2."""
    groups = [g for _, g in bt.groupby("rho", sort=False)]      # rho is constant within a training window
    grid = np.concatenate([M.reconcile(M.score_matrices(g.lam_h.to_numpy(), g.lam_a.to_numpy(), g.rho.iloc[0]), probs(g, champion)) for g in groups])
    order = np.concatenate([g.index for g in groups])
    return M.markets(grid).set_index(order).loc[bt.index]


def run(X: pd.DataFrame, m: pd.DataFrame, params: dict | None = None, n_jobs: int = -1, first=C.FIRST_BACKTEST_SEASON) -> pd.DataFrame:
    parts = Parallel(n_jobs=n_jobs)(delayed(_run_block)(X, m, i, params) for i in blocks(m, first))
    keep = ["season", "date", "home", "away", "home_goals", "away_goals", "ht_home", "ht_away", "result", "odds_h", "odds_d", "odds_a", "odds_over", "odds_under"]
    bt = m[keep].join(pd.concat(parts), how="inner")
    for s in bt.season.unique():
        blend, k = fit_blend(bt, before_season=s), bt.season == s
        bt.loc[k, [f"ensemble_{o}" for o in OUT]] = blend.predict({n: probs(bt[k], n) for n in M.BASE})
    bt = bt.join(goal_columns(bt, choose_champion(bt)[0]))
    inv = 1 / bt[["odds_h", "odds_d", "odds_a"]].to_numpy()
    bt[[f"market_{o}" for o in OUT]] = inv / inv.sum(axis=1, keepdims=True)
    bt["round"] = X.loc[bt.index, "round"]
    bt["elo_gap"] = X.loc[bt.index, "elo_diff"].abs()
    bt["big6"] = bt.home.isin(BIG6).astype(int) + bt.away.isin(BIG6).astype(int)
    bt["has_promoted"] = X.loc[bt.index, ["h_promoted", "a_promoted"]].max(axis=1)
    return bt


BIG6 = {"Arsenal", "Chelsea", "Liverpool", "Man City", "Man United", "Tottenham"}


# ---------- reports ----------
def model_table(bt: pd.DataFrame) -> pd.DataFrame:
    y = M.y_index(bt)
    rows = {M.MODEL_NAMES[k]: E.summary(probs(bt, k), y) for k in [*M.BASE, "ensemble"]}
    rows["Always the historical base rate"] = E.summary(probs(bt, "baserate"), y)
    return pd.DataFrame(rows).T.rename_axis("model").reset_index()


def season_table(bt: pd.DataFrame, model="ensemble") -> pd.DataFrame:
    rows = []
    for s, g in bt.groupby("season"):
        r = {"season": C.season_label(s), **E.summary(probs(g, model), M.y_index(g)), "base_log_loss": E.log_loss(probs(g, "baserate"), M.y_index(g))}
        rows.append(r)
    return pd.DataFrame(rows)


ORDER = {
    "Favourite's chance": ["Under 45%", "45-55%", "55-65%", "65% and over"], "Predicted result": ["Home win", "Draw", "Away win"],
    "Gap in Elo rating": ["0-50 (even)", "50-125", "125-225", "Over 225 (mismatch)"],
    "Stage of season": ["First 6 rounds", "Rounds 7-19", "Rounds 20-32", "Rounds 33-38"],
    "Big Six involvement": ["Neither side", "One side", "Both sides"], "Promoted side involved": ["No", "Yes"]}


def segment_table(bt: pd.DataFrame, model="ensemble") -> pd.DataFrame:
    p = probs(bt, model)
    top = p.max(axis=1)
    seg = {
        "Favourite's chance": pd.cut(top, [0, .45, .55, .65, 1], labels=["Under 45%", "45-55%", "55-65%", "65% and over"]),
        "Predicted result": pd.Series(p.argmax(axis=1)).map({0: "Home win", 1: "Draw", 2: "Away win"}).to_numpy(),
        "Gap in Elo rating": pd.cut(bt.elo_gap, [-1, 50, 125, 225, 2000], labels=["0-50 (even)", "50-125", "125-225", "Over 225 (mismatch)"]),
        "Stage of season": pd.cut(bt["round"], [-1, 5, 18, 31, 40], labels=["First 6 rounds", "Rounds 7-19", "Rounds 20-32", "Rounds 33-38"]),
        "Big Six involvement": bt.big6.map({0: "Neither side", 1: "One side", 2: "Both sides"}),
        "Promoted side involved": bt.has_promoted.map({0: "No", 1: "Yes"}),
    }
    rows = []
    for name, lab in seg.items():
        lab = pd.Series(np.asarray(lab, dtype=object), index=bt.index)
        for v in ORDER[name]:
            g = bt[lab == v]
            if len(g) >= 20:
                y = M.y_index(g)
                rows.append({"group": name, "segment": v, **{k: x for k, x in E.summary(probs(g, model), y).items() if k in ("matches", "accuracy", "log_loss", "brier")},
                             "base_log_loss": E.log_loss(probs(g, "baserate"), y)})
    return pd.DataFrame(rows)


def goals_table(bt: pd.DataFrame) -> pd.DataFrame:
    hg, ag = bt.home_goals, bt.away_goals
    rows = {"Over 2.5 goals": E.binary_summary(bt.over25, hg + ag >= 3), "Both teams to score": E.binary_summary(bt.btts, (hg > 0) & (ag > 0)),
            "Home clean sheet": E.binary_summary(bt.home_cs, ag == 0), "Away clean sheet": E.binary_summary(bt.away_cs, hg == 0)}
    return pd.DataFrame(rows).T.rename_axis("market").reset_index()


def extra_checks(bt: pd.DataFrame) -> dict:
    h = bt.dropna(subset=["ht_home"])
    ph = np.concatenate([M.outcome_probs(M.score_matrices(g.ht_lam_h.to_numpy(), g.ht_lam_a.to_numpy(), r)) for r, g in h.groupby("ht_rho", sort=False)])
    h = pd.concat([g for _, g in h.groupby("ht_rho", sort=False)])
    yh = np.select([h.ht_home > h.ht_away, h.ht_home == h.ht_away], [0, 1], 2)
    freq = np.bincount(yh, minlength=3) / len(yh)
    return {"exact_score_hit_rate": float(((bt.score_h == bt.home_goals) & (bt.score_a == bt.away_goals)).mean()),
            "exact_score_expected": float(bt.score_p.mean()),
            "always_1_1_hit_rate": float(((bt.home_goals == 1) & (bt.away_goals == 1)).mean()),
            "total_goals_mae": float((bt.exp_home + bt.exp_away - bt.home_goals - bt.away_goals).abs().mean()),
            "total_goals_mean_predicted": float((bt.exp_home + bt.exp_away).mean()), "total_goals_mean_actual": float((bt.home_goals + bt.away_goals).mean()),
            "half_time": {**E.summary(ph, yh), "base_log_loss": E.log_loss(np.tile(freq, (len(yh), 1)), yh)}}


def bet_log(bt: pd.DataFrame, edge: float = 0.05, model="ensemble") -> pd.DataFrame:
    """One flat unit on the outcome with the best model edge, when expected value exceeds `edge` at Bet365 pre-match odds."""
    g = bt.dropna(subset=["odds_h", "odds_d", "odds_a"])
    p, o = probs(g, model), g[["odds_h", "odds_d", "odds_a"]].to_numpy()
    ev = p * o - 1
    k, r = ev.argmax(axis=1), np.arange(len(g))
    d = pd.DataFrame({"date": g.date, "season": g.season, "home": g.home, "away": g.away, "pick": k, "odds": o[r, k], "model_p": p[r, k], "ev": ev[r, k], "won": M.y_index(g) == k})
    d = d[d.ev > edge].sort_values("date")
    d["profit"] = np.where(d.won, d.odds - 1, -1.0)
    return d


def market_report(bt: pd.DataFrame, champion: str) -> dict:
    g = bt.dropna(subset=["odds_h", "odds_d", "odds_a"])
    y, mk, md = M.y_index(g), probs(g, "market"), probs(g, champion)
    rng, sims = np.random.default_rng(C.RANDOM_STATE), {}
    for edge in (0.0, 0.05, 0.10, 0.20):
        b = bet_log(bt, edge, champion)
        if len(b):
            boot = b.profit.to_numpy()[rng.integers(0, len(b), (4000, len(b)))].mean(axis=1)
            sims[f"{edge:.2f}"] = {"bets": len(b), "win_rate": float(b.won.mean()), "avg_odds": float(b.odds.mean()), "profit_units": float(b.profit.sum()),
                                   "roi": float(b.profit.mean()), "roi_low": float(np.quantile(boot, .025)), "roi_high": float(np.quantile(boot, .975))}
    fav = mk.argmax(axis=1)
    o = g[["odds_h", "odds_d", "odds_a"]].to_numpy()
    r = np.arange(len(g))
    return {"matches": len(g), "market": E.summary(mk, y), "model": E.summary(md, y), "gap": E.paired_bootstrap(md, mk, y),
            "margin": float((1 / o).sum(axis=1).mean() - 1), "favourite_roi": float(np.where(fav == y, o[r, fav] - 1, -1).mean()), "simulations": sims}


def choose_champion(bt: pd.DataFrame) -> tuple[str, dict]:
    """Lowest log loss on the development seasons wins. The hold-out seasons play no part in the choice."""
    dev = bt[bt.season < C.FIRST_HOLDOUT_SEASON]
    dev = dev if len(dev) else bt
    s = {k: E.log_loss(probs(dev, k), M.y_index(dev)) for k in [*M.BASE, "ensemble"]}
    return min(s, key=s.get), s


def full_report(bt: pd.DataFrame) -> dict:
    dev, hold = bt[bt.season < C.FIRST_HOLDOUT_SEASON], bt[bt.season >= C.FIRST_HOLDOUT_SEASON]
    champ, scores = choose_champion(bt)
    y = M.y_index(hold)
    rec = lambda d: json.loads(d.to_json(orient="records"))
    others = {M.MODEL_NAMES[k]: E.paired_bootstrap(probs(hold, champ), probs(hold, k), y) for k in [*M.BASE, "ensemble"] if k != champ}
    others["Always the historical base rate"] = E.paired_bootstrap(probs(hold, champ), probs(hold, "baserate"), y)
    final = fit_blend(bt)
    return {"champion": champ, "champion_name": M.MODEL_NAMES[champ], "selection_log_loss": scores,
            "holdout_from": C.season_label(C.FIRST_HOLDOUT_SEASON), "last_match": str(bt.date.max().date()),
            "dev": rec(model_table(dev)), "holdout": rec(model_table(hold)), "seasons": rec(season_table(bt, champ)), "segments": rec(segment_table(hold, champ)),
            "champion_vs": others, "confusion": {k: E.confusion(probs(hold, k), y).tolist() for k in [*M.BASE, "ensemble"]},
            "calibration": {k: rec(E.calibration(probs(hold, k), y)) for k in [*M.BASE, "ensemble"]}, "goals": rec(goals_table(hold)), "extra": extra_checks(hold),
            "market": market_report(hold, champ), "blend_weights": final.weights, "blend_temperature": final.temperature}
