"""Paths, settings and team metadata. All secrets come from environment variables (or .env)."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
LOGOS = ROOT / "assets" / "logos"
DB_PATH = Path(os.getenv("EPL_DB_PATH", ROOT / "data" / "predictions.db"))

FOOTBALL_DATA_ORG_KEY = os.getenv("FOOTBALL_DATA_ORG_KEY", "").strip()
API_FOOTBALL_KEY = os.getenv("API_FOOTBALL_KEY", "").strip()
RESULTS_SOURCE = os.getenv("EPL_RESULTS_SOURCE", "mirror").strip().lower()
USE_UNDERSTAT = os.getenv("EPL_USE_UNDERSTAT", "0").strip() == "1"

FIRST_SEASON = 2000          # first season with shots data
TRAIN_FROM_SEASON = 2003     # earlier seasons only warm up ratings and rolling form
FIRST_BACKTEST_SEASON = 2012
FIRST_HOLDOUT_SEASON = 2019  # seasons before this choose the model, seasons from here test it
RANDOM_STATE = 42

OUTCOMES = ["H", "D", "A"]
OUTCOME_NAMES = {"H": "Home win", "D": "Draw", "A": "Away win"}


def season_of(date) -> int:
    """Season start year. The 2019-20 season finished in late July 2020, hence the August cut-off."""
    if date.year == 2020 and date.month < 9:
        return 2019
    return date.year if date.month >= 8 else date.year - 1


def season_label(season: int) -> str:
    return f"{season}-{(season + 1) % 100:02d}"


# canonical name -> (display name, short code, FPL team code, aliases)
_TEAMS = {
    "Arsenal": ("Arsenal", "ARS", 3, ["Arsenal FC"]),
    "Aston Villa": ("Aston Villa", "AVL", 7, ["Aston Villa FC"]),
    "Bournemouth": ("Bournemouth", "BOU", 91, ["AFC Bournemouth"]),
    "Brentford": ("Brentford", "BRE", 94, ["Brentford FC"]),
    "Brighton": ("Brighton", "BHA", 36, ["Brighton & Hove Albion", "Brighton & Hove Albion FC", "Brighton and Hove Albion"]),
    "Burnley": ("Burnley", "BUR", 90, ["Burnley FC"]),
    "Chelsea": ("Chelsea", "CHE", 8, ["Chelsea FC"]),
    "Coventry": ("Coventry City", "COV", 9, ["Coventry City", "Coventry City FC"]),
    "Crystal Palace": ("Crystal Palace", "CRY", 31, ["Crystal Palace FC"]),
    "Everton": ("Everton", "EVE", 11, ["Everton FC"]),
    "Fulham": ("Fulham", "FUL", 54, ["Fulham FC"]),
    "Hull": ("Hull City", "HUL", 88, ["Hull City", "Hull City AFC"]),
    "Ipswich": ("Ipswich Town", "IPS", 40, ["Ipswich Town", "Ipswich Town FC"]),
    "Leeds": ("Leeds United", "LEE", 2, ["Leeds United", "Leeds United FC"]),
    "Leicester": ("Leicester City", "LEI", 13, ["Leicester City", "Leicester City FC"]),
    "Liverpool": ("Liverpool", "LIV", 14, ["Liverpool FC"]),
    "Luton": ("Luton Town", "LUT", 102, ["Luton Town", "Luton Town FC"]),
    "Man City": ("Manchester City", "MCI", 43, ["Manchester City", "Manchester City FC"]),
    "Man United": ("Manchester United", "MUN", 1, ["Manchester United", "Manchester United FC", "Man Utd"]),
    "Newcastle": ("Newcastle United", "NEW", 4, ["Newcastle United", "Newcastle United FC"]),
    "Norwich": ("Norwich City", "NOR", 45, ["Norwich City", "Norwich City FC"]),
    "Nott'm Forest": ("Nottingham Forest", "NFO", 17, ["Nottingham Forest", "Nottingham Forest FC", "Nottingham"]),
    "Sheffield United": ("Sheffield United", "SHU", 49, ["Sheffield United FC", "Sheffield Utd"]),
    "Southampton": ("Southampton", "SOU", 20, ["Southampton FC"]),
    "Sunderland": ("Sunderland", "SUN", 56, ["Sunderland AFC"]),
    "Tottenham": ("Tottenham Hotspur", "TOT", 6, ["Tottenham Hotspur", "Tottenham Hotspur FC", "Spurs"]),
    "Watford": ("Watford", "WAT", 57, ["Watford FC"]),
    "West Brom": ("West Bromwich Albion", "WBA", 35, ["West Bromwich Albion", "West Bromwich Albion FC"]),
    "West Ham": ("West Ham United", "WHU", 21, ["West Ham United", "West Ham United FC"]),
    "Wolves": ("Wolverhampton Wanderers", "WOL", 39, ["Wolverhampton Wanderers", "Wolverhampton Wanderers FC"]),
}
_ALIAS = {a: k for k, v in _TEAMS.items() for a in [k, v[0], *v[3]]}
CODE_TO_TEAM = {v[2]: k for k, v in _TEAMS.items()}


def canonical(name: str) -> str:
    name = str(name).replace("_", " ").strip()
    return _ALIAS.get(name, name)


def display(team: str) -> str:
    return _TEAMS[team][0] if team in _TEAMS else team


def short(team: str) -> str:
    return _TEAMS[team][1] if team in _TEAMS else team[:3].upper()
