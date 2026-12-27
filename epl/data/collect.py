"""Download raw data. Nothing here alters values: cleaning lives in clean.py.

Default sources need no key and are public GitHub datasets:
  * datasets/football-datasets          daily mirror of football-data.co.uk (results, half-time, shots, cards)
  * olbauday/FPL-Core-Insights          2024-25 onward: match xG, fixtures, cups, FPL injury flags
  * vaastav/Fantasy-Premier-League      Understat team xG 2019-22, official FPL player xG 2022-24
  * xgabora/Club-Football-Match-Data    bookmaker odds, used only as a benchmark
Optional sources: football-data.co.uk direct, Understat, football-data.org, API-Football.
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import requests

from .. import config as C

log = logging.getLogger(__name__)
GH = "https://raw.githubusercontent.com"
CORE = f"{GH}/olbauday/FPL-Core-Insights/main/data"
VAASTAV = f"{GH}/vaastav/Fantasy-Premier-League/master/data"
MIRROR = f"{GH}/datasets/football-datasets/main/datasets/premier-league"
ODDS = f"{GH}/xgabora/Club-Football-Match-Data-2000-2025/main/data/Matches.csv"
LOGO_REPO = f"{GH}/luukhopman/football-logos/master/logos/England%20-%20Premier%20League"

UNDERSTAT_TEAMS = {
    2019: "Arsenal Aston_Villa Bournemouth Brighton Burnley Chelsea Crystal_Palace Everton Leicester Liverpool Manchester_City Manchester_United Newcastle_United Norwich Sheffield_United Southampton Tottenham Watford West_Ham Wolverhampton_Wanderers",
    2020: "Arsenal Aston_Villa Brighton Burnley Chelsea Crystal_Palace Everton Fulham Leeds Leicester Liverpool Manchester_City Manchester_United Newcastle_United Sheffield_United Southampton Tottenham West_Bromwich_Albion West_Ham Wolverhampton_Wanderers",
    2021: "Arsenal Aston_Villa Brentford Brighton Burnley Chelsea Crystal_Palace Everton Leeds Leicester Liverpool Manchester_City Manchester_United Newcastle_United Norwich Southampton Tottenham Watford West_Ham Wolverhampton_Wanderers",
}


class DownloadError(RuntimeError):
    pass


def fetch(url: str, dest: Path, force: bool = False, required: bool = True, headers=None) -> Path | None:
    """Download to a cache file. On failure an existing cached copy is kept and used."""
    if dest.exists() and not force:
        return dest
    err = None
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=60, headers=headers)
            if r.status_code == 404:
                err = "404 not found"
                break
            r.raise_for_status()
            if r.content[:200].lstrip().lower().startswith((b"<!doctype html", b"<html")):
                err = "the site returned a web page instead of data"     # maintenance pages often come with status 200
                break
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(r.content)
            tmp.replace(dest)
            return dest
        except requests.RequestException as e:
            err = e
            time.sleep(1.5 * (attempt + 1))
    if dest.exists():
        log.warning("Using cached %s (%s)", dest.name, err)
        return dest
    if required:
        raise DownloadError(f"Could not download {url}: {err}")
    log.info("Unavailable: %s (%s)", url, err)
    return None


def _yy(season: int) -> str:
    return f"{season % 100:02d}{(season + 1) % 100:02d}"


def _long(season: int) -> str:
    return f"{season}-{season + 1}"


def collect_all(current_season: int, force_current: bool = True) -> None:
    """Fetch every raw file. Finished seasons are cached, the current one is refreshed."""
    jobs: list[tuple] = []
    for s in range(C.FIRST_SEASON, current_season + 1):
        cur = s == current_season and force_current
        if C.RESULTS_SOURCE == "direct":
            url = f"https://football-data.co.uk/mmz4281/{_yy(s)}/E0.csv"
        else:
            url = f"{MIRROR}/season-{_yy(s)}.csv"
        jobs.append((url, C.RAW / "results" / f"{s}.csv", cur, True))
    for s, teams in UNDERSTAT_TEAMS.items():
        for t in teams.split():
            jobs.append((f"{VAASTAV}/{C.season_label(s)}/understat/understat_{t}.csv",
                         C.RAW / "understat" / str(s) / f"{t}.csv", False, False))
    for s in (2022, 2023):
        for name, path in (("merged_gw", "gws/merged_gw.csv"), ("fixtures", "fixtures.csv"), ("teams", "teams.csv")):
            jobs.append((f"{VAASTAV}/{C.season_label(s)}/{path}", C.RAW / "fpl" / str(s) / f"{name}.csv", False, False))
    jobs.append((f"{CORE}/2024-2025/matches/matches.csv", C.RAW / "core" / "2024" / "matches.csv", False, False))
    for s in range(2025, current_season + 1):
        cur = s == current_season and force_current
        for gw in range(1, 39):
            jobs.append((f"{CORE}/{_long(s)}/{quote('By Gameweek')}/GW{gw}/matches.csv",
                         C.RAW / "core" / str(s) / f"gw{gw}.csv", cur, False))
        if s == current_season:
            for f in ("players", "playerstats"):
                jobs.append((f"{CORE}/{_long(s)}/{f}.csv", C.RAW / "core" / str(s) / f"{f}.csv", cur, False))
    jobs.append((ODDS, C.RAW / "odds" / "Matches.csv", False, False))
    with ThreadPoolExecutor(12) as ex:
        list(ex.map(lambda j: fetch(j[0], j[1], force=j[2], required=j[3]), jobs))
    if C.USE_UNDERSTAT:
        for s in range(2014, 2019):
            collect_understat_season(s)


def collect_understat_season(season: int) -> Path | None:
    """Optional: Understat's own league JSON (measured xG from 2014-15)."""
    return fetch(f"https://understat.com/getLeagueData/EPL/{season}", C.RAW / "understat_api" / f"{season}.json",
                 required=False, headers={"X-Requested-With": "XMLHttpRequest", "Referer": f"https://understat.com/league/EPL/{season}"})


def fetch_football_data_org(season: int) -> list[dict]:
    """Optional: live fixtures and results. Needs FOOTBALL_DATA_ORG_KEY."""
    if not C.FOOTBALL_DATA_ORG_KEY:
        return []
    r = requests.get("https://api.football-data.org/v4/competitions/PL/matches", params={"season": season},
                     headers={"X-Auth-Token": C.FOOTBALL_DATA_ORG_KEY}, timeout=30)
    r.raise_for_status()
    return r.json().get("matches", [])


def fetch_api_football_injuries(season: int, date: str) -> list[dict]:
    """Optional: injuries and suspensions for one match day. Needs API_FOOTBALL_KEY."""
    if not C.API_FOOTBALL_KEY:
        return []
    r = requests.get("https://v3.football.api-sports.io/injuries", params={"league": 39, "season": season, "date": date},
                     headers={"x-apisports-key": C.API_FOOTBALL_KEY}, timeout=30)
    r.raise_for_status()
    body = r.json()
    if body.get("errors"):
        raise DownloadError(f"API-Football: {body['errors']}")
    return body.get("response", [])


def collect_logos(teams: list[str]) -> int:
    """Club crests for local display. They are trademarks of the clubs; the app falls back to monograms."""
    special = {"Bournemouth": "AFC Bournemouth", "Sunderland": "Sunderland AFC", "Aston Villa": "Aston Villa",
               "Crystal Palace": "Crystal Palace", "Brighton": "Brighton & Hove Albion"}
    n = 0
    for t in teams:
        dest = C.LOGOS / f"{C.short(t)}.png"
        name = C.display(t)
        for cand in dict.fromkeys([special.get(t, name), name, f"{name} FC"]):
            if fetch(f"{LOGO_REPO}/{quote(cand)}.png", dest, required=False):
                n += 1
                break
    return n
