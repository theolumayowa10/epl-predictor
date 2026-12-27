"""Turn raw files into one validated match table, a fixture list and context tables.

Measured and estimated values stay distinguishable: `home_xg`/`away_xg` hold measured xG only,
`home_xg_est`/`away_xg_est` hold a shot-based estimate, and `xg_source` says which applies.
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from .. import config as C
from . import collect

log = logging.getLogger(__name__)

RENAME = {"FTHG": "home_goals", "FTAG": "away_goals", "HTHG": "ht_home", "HTAG": "ht_away", "HS": "home_shots",
          "AS": "away_shots", "HST": "home_sot", "AST": "away_sot", "HC": "home_corners", "AC": "away_corners",
          "HY": "home_yellow", "AY": "away_yellow", "HR": "home_red", "AR": "away_red"}
KEY = ["season", "home", "away"]


def _parse_dates(s: pd.Series) -> pd.Series:
    iso = s.astype(str).str.match(r"^\d{4}-")
    return pd.to_datetime(s, format="%Y-%m-%d") if iso.all() else pd.to_datetime(s, dayfirst=True, format="mixed")


def read_results_csv(f) -> pd.DataFrame:
    """Some original season files carry extra trailing commas. Cut those rows to the header width instead of losing them."""
    enc = "utf-8-sig" if f.read_bytes()[:3] == b"\xef\xbb\xbf" else "latin-1"
    width = len(f.open(encoding=enc).readline().rstrip("\r\n").split(","))
    return pd.read_csv(f, encoding=enc, engine="python", on_bad_lines=lambda row: row[:width])


def load_results() -> pd.DataFrame:
    frames = []
    for f in sorted((C.RAW / "results").glob("*.csv")):
        d = read_results_csv(f).dropna(subset=["HomeTeam", "AwayTeam", "FTHG"])
        d["date"] = _parse_dates(d["Date"])
        d["season"] = int(f.stem)
        d["home"], d["away"] = d.HomeTeam.map(C.canonical), d.AwayTeam.map(C.canonical)
        d = d.rename(columns=RENAME)
        frames.append(d[KEY + ["date"] + [c for c in RENAME.values() if c in d]])
    out = pd.concat(frames, ignore_index=True)
    out["result_source"] = "football-data.co.uk"
    return out


def load_core() -> pd.DataFrame:
    """Every match row from FPL-Core-Insights (league and cups), one row per match."""
    frames = []
    for d in sorted((C.RAW / "core").glob("*")):
        for f in d.glob("gw*.csv") if d.name != "2024" else [d / "matches.csv"]:
            if f.exists() and f.stat().st_size > 10:
                frames.append(pd.read_csv(f).assign(season=int(d.name)))
    if not frames:
        return pd.DataFrame()
    x = pd.concat(frames, ignore_index=True).copy()
    x["tournament"] = x.get("tournament", pd.Series(index=x.index, dtype=object)).fillna("prem")
    x["kickoff"] = pd.to_datetime(x.kickoff_time, format="mixed", errors="coerce", utc=True).dt.tz_convert(None)
    x["home"], x["away"] = x.home_team.map(C.CODE_TO_TEAM), x.away_team.map(C.CODE_TO_TEAM)
    x["finished"] = x.finished.astype(str).str.lower().eq("true")
    # A postponed match can appear in two gameweek files: keep the finished row, else the latest kick-off.
    return x.sort_values(["finished", "kickoff"]).drop_duplicates("match_id", keep="last")


def load_understat() -> pd.DataFrame:
    rows = []
    for f in (C.RAW / "understat").glob("*/*.csv"):
        d = pd.read_csv(f)
        d = d[d.h_a == "h"]
        rows.append(pd.DataFrame({"season": int(f.parent.name), "home": C.canonical(f.stem), "date": pd.to_datetime(d.date).dt.normalize(),
                                  "home_xg": d.xG, "away_xg": d.xGA, "hg": d.scored, "ag": d.missed}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def load_understat_api() -> pd.DataFrame:
    rows = []
    for f in (C.RAW / "understat_api").glob("*.json"):
        for m in json.loads(f.read_text()).get("dates", []):
            if m.get("isResult"):
                rows.append({"season": int(f.stem), "home": C.canonical(m["h"]["title"]), "away": C.canonical(m["a"]["title"]),
                             "home_xg": float(m["xG"]["h"]), "away_xg": float(m["xG"]["a"])})
    return pd.DataFrame(rows)


def load_fpl_xg() -> pd.DataFrame:
    """Team xG as the sum of official FPL (Opta) player xG. FPL published none before GW16 of 2022-23."""
    out = []
    for d in (C.RAW / "fpl").glob("*"):
        if not all((d / f"{n}.csv").exists() for n in ("merged_gw", "fixtures", "teams")):
            continue
        g = pd.read_csv(d / "merged_gw.csv", on_bad_lines="skip", low_memory=False)
        names = pd.read_csv(d / "teams.csv").set_index("id")["name"].map(C.canonical)
        fx = pd.read_csv(d / "fixtures.csv")[["id", "team_h", "team_a"]].set_index("id")
        g["expected_goals"] = pd.to_numeric(g.expected_goals, errors="coerce")
        w = g.assign(side=g.was_home.astype(str).str.lower().eq("true")).pivot_table(
            index="fixture", columns="side", values="expected_goals", aggfunc="sum")
        w = w[(w[True] + w[False]) > 0]  # all zero means unpublished, not a match without chances
        w = w.join(fx)
        out.append(pd.DataFrame({"season": int(d.name), "home": w.team_h.map(names), "away": w.team_a.map(names),
                                 "home_xg": w[True], "away_xg": w[False]}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def attach_xg(m: pd.DataFrame, core: pd.DataFrame) -> pd.DataFrame:
    m = m.copy()
    m[["home_xg", "away_xg"]] = np.nan
    m["xg_source"] = None

    def fill(src: pd.DataFrame, keys: list[str], label: str):
        if src.empty:
            return
        j = m[keys].merge(src.dropna(subset=["home_xg", "away_xg"]).drop_duplicates(keys)[keys + ["home_xg", "away_xg"]], on=keys, how="left")
        j.index = m.index
        take = m.home_xg.isna() & j.home_xg.notna()
        m.loc[take, ["home_xg", "away_xg"]] = j.loc[take, ["home_xg", "away_xg"]]
        m.loc[take, "xg_source"] = label

    if not core.empty:
        c = core[(core.tournament == "prem") & core.finished].rename(columns={"home_expected_goals_xg": "home_xg", "away_expected_goals_xg": "away_xg"})
        # Some source rows were captured mid-match. Trust xG only where the score agrees with the verified result and the
        # shot count is close to it; the shot-based estimate takes over elsewhere.
        v = c.merge(m[KEY + ["home_goals", "away_goals", "home_shots", "away_shots"]], on=KEY)
        same = (v.home_goals == v.home_score) & (v.away_goals == v.away_score)
        full = (v.home_total_shots + v.away_total_shots) >= 0.75 * (v.home_shots + v.away_shots)
        m.attrs["xg_rejected"] = int((~(same & full)).sum())
        fill(v[same & full], KEY, "Opta (FPL-Core-Insights)")
    u = load_understat()
    if not u.empty:
        # Understat files name one side only: match on season + home + score within two days of the date.
        j = m[["season", "home", "date", "home_goals", "away_goals", "away"]].merge(u, on=["season", "home"], suffixes=("", "_u"))
        j = j[((j.date - j.date_u).abs() <= pd.Timedelta(days=2)) & (j.home_goals == j.hg) & (j.away_goals == j.ag)]
        fill(j[KEY + ["home_xg", "away_xg"]], KEY, "Understat")
    fill(load_understat_api(), KEY, "Understat")
    fill(load_fpl_xg(), KEY, "Opta (FPL player totals)")
    return m


def estimate_xg(m: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Shot-based xG estimate: goals ~ shots on target + shots off target + corners.

    Coefficients for season S are fitted only on the seasons before S, so the estimate leaks nothing.
    """
    m = m.copy()
    m[["home_xg_est", "away_xg_est"]] = np.nan

    def design(d, side):
        sot, sh, co = d[f"{side}_sot"], d[f"{side}_shots"], d[f"{side}_corners"]
        return np.column_stack([np.ones(len(d)), sot, (sh - sot).clip(lower=0), co]).astype(float)

    for s in sorted(m.season.unique()):
        tr = m[(m.season < s) & (m.season >= s - window)].dropna(subset=["home_sot", "home_shots", "home_corners"])
        if tr.empty:
            continue
        X = np.vstack([design(tr, "home"), design(tr, "away")])
        y = np.concatenate([tr.home_goals, tr.away_goals]).astype(float)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        idx = m.index[m.season == s]
        for side in ("home", "away"):
            m.loc[idx, f"{side}_xg_est"] = np.clip(design(m.loc[idx], side) @ beta, 0.05, None)
    return m


def attach_odds(m: pd.DataFrame) -> pd.DataFrame:
    f = C.RAW / "odds" / "Matches.csv"
    cols = {"OddHome": "odds_h", "OddDraw": "odds_d", "OddAway": "odds_a", "Over25": "odds_over", "Under25": "odds_under"}
    if not f.exists():
        return m.assign(**{c: np.nan for c in cols.values()})
    o = pd.read_csv(f, usecols=["Division", "MatchDate", "HomeTeam", "AwayTeam", *cols], low_memory=False)
    o = o[o.Division == "E0"].rename(columns=cols)
    o["season"] = pd.to_datetime(o.MatchDate).map(C.season_of)
    o["home"], o["away"] = o.HomeTeam.map(C.canonical), o.AwayTeam.map(C.canonical)
    return m.merge(o.drop_duplicates(KEY)[KEY + list(cols.values())], on=KEY, how="left")


def _live_org_rows(season: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    try:
        raw = collect.fetch_football_data_org(season)
    except Exception as e:  # optional source: never block the pipeline
        log.warning("football-data.org skipped: %s", e)
        raw = []
    res, fix = [], []
    for x in raw:
        ko = pd.Timestamp(x["utcDate"]).tz_convert(None)
        row = {"season": season, "home": C.canonical(x["homeTeam"]["name"]), "away": C.canonical(x["awayTeam"]["name"])}
        if x["status"] == "FINISHED":
            ft, ht = x["score"]["fullTime"], x["score"]["halfTime"]
            res.append({**row, "date": ko.normalize(), "home_goals": ft["home"], "away_goals": ft["away"], "ht_home": ht["home"],
                        "ht_away": ht["away"], "result_source": "football-data.org"})
        else:
            fix.append({**row, "kickoff": ko, "gameweek": x.get("matchday"), "source": "football-data.org"})
    return pd.DataFrame(res), pd.DataFrame(fix)


def _add_missing(m: pd.DataFrame, extra: pd.DataFrame) -> pd.DataFrame:
    if extra.empty:
        return m
    known = set(map(tuple, m[KEY].values))
    new = extra[[tuple(k) not in known for k in extra[KEY].values]]
    return pd.concat([m, new], ignore_index=True) if len(new) else m


def build(current_season: int) -> dict:
    """Build and save all processed tables. Returns the data-quality report."""
    m, core = load_results(), load_core()
    report: dict = {"built_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")}
    fixtures = pd.DataFrame()
    if not core.empty:
        prem = core[(core.tournament == "prem")]
        done = prem[prem.finished].dropna(subset=["home_score", "home", "away"])
        chk = m.merge(done[KEY + ["home_score", "away_score"]], on=KEY)
        report["score_cross_check"] = {"matches_compared": len(chk),
                                       "disagreements": int(((chk.home_goals != chk.home_score) | (chk.away_goals != chk.away_score)).sum())}
        extra = pd.DataFrame({**{k: done[k] for k in KEY}, "date": done.kickoff.dt.normalize(), "home_goals": done.home_score, "away_goals": done.away_score,
                              "home_shots": done.home_total_shots, "away_shots": done.away_total_shots, "home_sot": done.home_shots_on_target,
                              "away_sot": done.away_shots_on_target, "home_corners": done.home_corners, "away_corners": done.away_corners,
                              "result_source": "FPL-Core-Insights"})
        m = _add_missing(m, extra)
        f = prem[(~prem.finished) & (prem.season == current_season)].dropna(subset=["home", "away", "kickoff"])
        fixtures = f[KEY + ["kickoff", "gameweek"]].assign(source="FPL-Core-Insights")
        cups = core[(core.tournament != "prem") & (core.tournament != "friendly") & core.finished]
        cup = pd.concat([cups[["kickoff", "tournament", side]].rename(columns={side: "team"}) for side in ("home", "away")]).dropna()
        cup.assign(date=cup.kickoff.dt.normalize())[["team", "date", "tournament"]].sort_values("date").to_csv(C.PROCESSED / "cup_matches.csv", index=False)
    org_res, org_fix = _live_org_rows(current_season)
    m = _add_missing(m, org_res)
    if not org_fix.empty:
        fixtures = org_fix
    if not fixtures.empty:  # a source may still list a match another source has finished
        played = set(map(tuple, m[KEY].values))
        fixtures = fixtures[[tuple(k) not in played for k in fixtures[KEY].values]].sort_values("kickoff")

    m = attach_xg(m, core)
    report["xg_rows_rejected"] = m.attrs.pop("xg_rejected", 0)
    m = attach_odds(estimate_xg(m))
    m["xg_source"] = m.xg_source.where(m.xg_source.notna(), np.where(m.home_xg_est.notna(), "Estimated from shots", None))
    m["result"] = np.select([m.home_goals > m.away_goals, m.home_goals == m.away_goals], ["H", "D"], "A")
    m = m.sort_values(["date", "home"], kind="stable").reset_index(drop=True)
    problems = validate(m)
    report |= {"matches": len(m), "first_date": str(m.date.min().date()), "last_date": str(m.date.max().date()), "problems": problems,
               "xg_coverage": {C.season_label(s): g.xg_source.fillna("Unavailable").value_counts().to_dict() for s, g in m.groupby("season")},
               "half_time_missing": int(m.ht_home.isna().sum()), "odds_matches": int(m.odds_h.notna().sum()), "fixtures_remaining": len(fixtures)}
    if problems:
        raise ValueError("Data validation failed: " + "; ".join(problems))
    m.to_csv(C.PROCESSED / "matches.csv", index=False)
    if not fixtures.empty:
        fixtures.to_csv(C.PROCESSED / "fixtures.csv", index=False)
    report["availability"] = build_availability(current_season)
    (C.PROCESSED / "data_quality.json").write_text(json.dumps(report, indent=2))
    return report


def validate(m: pd.DataFrame) -> list[str]:
    p = []
    if m.duplicated(KEY).any():
        p.append(f"{m.duplicated(KEY).sum()} duplicate fixtures")
    if m[["date", "home", "away", "home_goals", "away_goals"]].isna().any().any():
        p.append("missing core fields")
    if (m.home == m.away).any():
        p.append("team listed against itself")
    if ((m.ht_home > m.home_goals) | (m.ht_away > m.away_goals)).any():
        p.append("half-time goals exceed full-time goals")
    if (m.date.map(C.season_of) != m.season).any():
        p.append("dates outside their season")
    last = m.season.max()
    for s, g in m[m.season < last].groupby("season"):
        if len(g) != 380:
            p.append(f"{s}: {len(g)} matches, expected 380")
    n = m[m.season == last]
    if len(set(n.home) | set(n.away)) > 20:
        p.append("more than 20 teams in the current season")
    return p


def build_availability(season: int) -> dict:
    """Current injury and suspension flags published by the official FPL game."""
    d = C.RAW / "core" / str(season)
    if not ((d / "players.csv").exists() and (d / "playerstats.csv").exists()):
        return {"available": False}
    s, p = pd.read_csv(d / "playerstats.csv", low_memory=False), pd.read_csv(d / "players.csv")
    gw = int(s.gw.max())
    s = s[(s.gw == gw) & s.status.isin(["i", "s", "d"])].merge(p[["player_id", "team_code", "position"]], left_on="id", right_on="player_id")
    s["team"] = s.team_code.map(C.CODE_TO_TEAM)
    s["status"] = s.status.map({"i": "Injured", "s": "Suspended", "d": "Doubtful"})
    out = s[["team", "web_name", "position", "status", "news", "chance_of_playing_next_round", "minutes", "goals_scored", "expected_goals"]]
    out = out.rename(columns={"web_name": "player", "chance_of_playing_next_round": "chance"}).sort_values(["team", "minutes"], ascending=[True, False])
    out["source"] = "Official FPL flags"
    if C.API_FOOTBALL_KEY:
        out = pd.concat([out, _api_football_rows(season)], ignore_index=True)
    out.to_csv(C.PROCESSED / "availability.csv", index=False)
    return {"available": True, "gameweek": gw, "players_flagged": len(out)}


def _api_football_rows(season: int) -> pd.DataFrame:
    """Optional second opinion on absences for the next match day."""
    f = load_fixtures()
    nxt = f.kickoff[f.kickoff > pd.Timestamp.now(tz="UTC").tz_convert(None)] if len(f) else f
    if not len(nxt):
        return pd.DataFrame()
    try:
        raw = collect.fetch_api_football_injuries(season, str(nxt.min().date()))
    except Exception as e:  # optional source: never block the pipeline
        log.warning("API-Football skipped: %s", e)
        return pd.DataFrame()
    return pd.DataFrame([{"team": C.canonical(x["team"]["name"]), "player": x["player"]["name"], "news": x["player"].get("reason"), "source": "API-Football",
                          "status": "Suspended" if "suspen" in str(x["player"].get("reason")).lower() else "Doubtful" if x["player"].get("type") == "Questionable" else "Injured"}
                         for x in raw])


def load_matches() -> pd.DataFrame:
    return pd.read_csv(C.PROCESSED / "matches.csv", parse_dates=["date"], low_memory=False)


def _load_optional(name: str, dates: list[str]) -> pd.DataFrame:
    f = C.PROCESSED / name
    return pd.read_csv(f, parse_dates=dates) if f.exists() else pd.DataFrame()


def load_fixtures() -> pd.DataFrame:
    return _load_optional("fixtures.csv", ["kickoff"])


def load_cups() -> pd.DataFrame:
    return _load_optional("cup_matches.csv", ["date"])


def load_availability() -> pd.DataFrame:
    return _load_optional("availability.csv", [])


def load_report() -> dict:
    f = C.PROCESSED / "data_quality.json"
    return json.loads(f.read_text()) if f.exists() else {}
