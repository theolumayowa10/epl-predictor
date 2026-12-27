"""Command line: python -m epl <command>"""
import argparse
import logging
import warnings

import pandas as pd

from . import config as C
from . import pipeline as P
from . import store
from .data import clean, collect

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


def main():
    a = argparse.ArgumentParser(prog="python -m epl", description="Premier League prediction pipeline")
    sub = a.add_subparsers(dest="cmd", required=True)
    for name, h in (("setup", "refresh + backtest + logos + upcoming predictions"), ("refresh", "latest data, refit models, settle predictions"),
                    ("rebuild", "refresh without downloading"), ("backtest", "walk-forward backtest and report"), ("logos", "download club crests")):
        sub.add_parser(name, help=h)
    u = sub.add_parser("upcoming", help="save predictions for upcoming fixtures")
    u.add_argument("--days", type=int, default=10)
    w = sub.add_parser("web", help="write the data file for the browser version")
    w.add_argument("--public", action="store_true", help="leave out injury news, for a copy that anyone can open")
    p = sub.add_parser("predict", help='for example: predict "Arsenal" "Chelsea" 2027-01-10')
    p.add_argument("home"), p.add_argument("away"), p.add_argument("date")
    x = a.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if x.cmd in ("setup", "refresh", "rebuild"):
        r = P.refresh(download=x.cmd != "rebuild")
        print(f"{r['matches']} matches through {r['last_date']}, {r['fixtures_remaining']} fixtures left, {r['settled']} predictions settled")
    if x.cmd in ("setup", "backtest"):
        r = P.backtest()
        print(f"Selected model: {r['champion_name']}")
        print(pd.DataFrame(r["holdout"])[["model", "matches", "accuracy", "log_loss", "brier", "ece"]].round(4).to_string(index=False))
    if x.cmd in ("setup", "logos"):
        m = clean.load_matches()
        print(collect.collect_logos(sorted(m[m.season == m.season.max()].home.unique())), "crests available")
    if x.cmd in ("setup", "upcoming"):
        print(P.predict_upcoming(days=getattr(x, "days", 10)), "upcoming fixtures predicted and stored")
    if x.cmd == "web":
        from . import export_web
        print("Wrote", export_web.write(public=x.public))
    if x.cmd == "predict":
        r = P.load_engine().predict(C.canonical(x.home), C.canonical(x.away), x.date)
        print(f"{C.display(r.home)} v {C.display(r.away)}, {r.date:%d %b %Y} ({r.kind})")
        print("Home {:.1%}  Draw {:.1%}  Away {:.1%}".format(*r.probs))
        print("Expected goals {exp_home:.2f} - {exp_away:.2f}  Over 2.5 {over25:.1%}  BTTS {btts:.1%}".format(**r.goals))
        for e in r.evidence:
            print(f"- {e['topic']}: {e['text']}")


if __name__ == "__main__":
    main()
