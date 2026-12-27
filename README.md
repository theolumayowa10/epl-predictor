# Premier League Match Outcome Prediction System

Forecasts Premier League results and goals from real match data. Five models and an ensemble are compared in a walk-forward backtest, then the best one drives a five-page Streamlit app and a browser version. It needs no API key.

- **Tested on 2,827 unseen matches:** log loss 0.982 against 1.073 for the historical base rate, and 52.7% accuracy against 43.4%.
- **Measured against the market:** Bet365's odds were more accurate, and the project says so.
- **Checked for leakage:** tests rewrite future results and confirm that no earlier feature changes.

![Match Predictor](docs/screenshots/predictor.png)

## Quick start

Needs Python 3.11 or newer. The setup step downloads the match data, fits the models and runs the backtest in about two minutes.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m epl setup
streamlit run streamlit_app.py
```

Match data is not stored in this repository because it belongs to its providers.

| Command | What it does |
|---|---|
| `python -m epl refresh` | Downloads the latest results, xG, fixtures and injuries, refits the models, settles stored predictions |
| `python -m epl upcoming --days 7` | Stores a forecast for every fixture in the next 7 days |
| `python -m epl predict "Arsenal" "Chelsea" 2027-01-20` | Prints one forecast (use teams from that season) |
| `python -m epl backtest` | Re-runs the walk-forward backtest (about a minute) |
| `python scripts/tune.py` | Repeats the hyperparameter search on the development seasons |
| `python -m pytest` | Runs all tests |

### Browser version

`web/` holds a lighter version that runs entirely in the browser, with the same Poisson model written in JavaScript. `python -m epl web` updates its data file, and `tests/test_web.py` checks that both versions give identical numbers for all 380 pairings (needs Node.js). To try it locally: `python -m http.server --directory web`.

To put it online with GitHub Pages, choose **GitHub Actions** under Settings > Pages > Source, then run the "Demo site" workflow. To update that demo, run `python -m epl refresh`, `python -m epl upcoming` and `python -m epl web --public`, commit `web/data.json` and run the workflow again.

### Live forecasts

For a live test, run `refresh` and then `upcoming` before each round. Only forecasts stored before kick-off count in Prediction History.

## Results

Hold-out seasons 2019-20 to 26 December 2026: 2,827 matches that played no part in choosing the model or its settings.

| Model | Log loss | Brier | Accuracy |
|---|---|---|---|
| **Poisson Regression (selected)** | **0.9822** | **0.5847** | **52.7%** |
| Calibrated Ensemble | 0.9840 | 0.5855 | 52.6% |
| Logistic Regression | 0.9882 | 0.5876 | 52.6% |
| Random Forest | 0.9887 | 0.5884 | 52.4% |
| XGBoost | 0.9905 | 0.5893 | 52.1% |
| Elo Rating Model | 0.9918 | 0.5914 | 52.2% |
| Historical base rate (no skill) | 1.0734 | 0.6499 | 43.4% |

- **It is well calibrated.** The average gap between forecast and observed frequency is 1.0 percentage point.
- **The bookmaker is better.** On the 2,587 hold-out matches with Bet365 odds, the bookmaker scored 0.9677 and this model 0.9786. The gap is larger than chance would explain.
- **There is no evidence of a betting profit.** Simulated flat bets returned between -14.4% and +0.4% per bet depending on the edge required, and every 95% interval includes a loss.
- **The ensemble did not win.** It was built and tested, but the simpler Poisson model beat it in both the development and hold-out seasons.
- **No model picks draws.** Draws get realistic probabilities (usually 20-30%), but are almost never the single likeliest result.

These numbers are a snapshot. The Model Performance page always shows the latest backtest.

## Data

| Data | Source | Coverage |
|---|---|---|
| Results, half-time scores, shots, corners | football-data.co.uk, through the daily [datasets/football-datasets](https://github.com/datasets/football-datasets) mirror | 2000-01 onward |
| Measured xG | Understat, through [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League) | 2019-20 to 2021-22 |
| Measured xG | Official FPL (Opta) player totals, same repository | December 2022 to 2023-24 |
| Measured xG, fixtures, cup dates, injury flags | [olbauday/FPL-Core-Insights](https://github.com/olbauday/FPL-Core-Insights) | 2024-25 onward |
| Bet365 odds (benchmark only) | [xgabora/Club-Football-Match-Data](https://github.com/xgabora/Club-Football-Match-Data-2000-2025) | to August 2026 |

**Estimated, not measured:** where no measured xG exists, the system uses a regression on shots and corners, fitted only on earlier seasons and labelled "Estimated from shots" everywhere.

**Not available without a key or licence:** a long history of injuries and suspensions. Current flags are shown next to a forecast, but the models do not use them because they cannot be backtested.

### Optional sources

Copy `.env.example` to `.env`:

| Variable | Effect |
|---|---|
| `FOOTBALL_DATA_ORG_KEY` | Fixtures and results from football-data.org |
| `API_FOOTBALL_KEY` | Extra injury and suspension list |
| `EPL_RESULTS_SOURCE=direct` | Downloads from football-data.co.uk itself |
| `EPL_USE_UNDERSTAT=1` | Adds measured xG for 2014-15 to 2018-19 from Understat |

Test status on 27 December 2026:

- **football-data.co.uk direct** was run live. All 10,040 results matched the default mirror exactly.
- **Understat** was down for maintenance, so its reader is tested on a sample response only. The app detected the outage and carried on with estimates.
- **football-data.org and API-Football** need your keys, so they have not been run live. football-data.org is tested on a sample response.

## How it works

See [docs/METHODOLOGY.md](docs/METHODOLOGY.md) for features, models, backtest design and limits.

```
epl/data/collect.py    data collection          epl/predict.py     prediction engine
epl/data/clean.py      cleaning, validation     epl/explain.py     evidence and model sensitivity
epl/features.py        feature engineering      epl/store.py       prediction storage (SQLite)
epl/models.py          model training           epl/pipeline.py    end-to-end steps
epl/evaluate.py        metrics                  app/, streamlit_app.py   dashboard
epl/backtest.py        walk-forward backtest    tests/             leakage, maths, storage and page tests
```

## Tests

`python -m pytest` runs 33 tests covering leakage, probability maths, storage, every app page and the match between the Python and JavaScript models. Build the data first with `python -m epl setup`. GitHub Actions does both on every push.

## Notes

- Club crests are trademarks of the clubs and are for local display. `setup` downloads them to a git-ignored folder: check your rights before publishing them. Without them the app shows monograms.
- The MIT licence covers the code only, not the match data. football-data.co.uk, the original source of the results and odds, says its data is for private individuals and not for commercial use. Check each source's terms before you reuse its data.
- This is a statistics project, not betting advice. If gambling stops being fun, [GambleAware](https://www.gambleaware.org) offers free help.
