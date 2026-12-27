# Methodology

## Leakage control

`LeagueState` in `epl/features.py` replays history day by day. For each match day it first reads features for every match, then writes the results. The same class produces backtest rows and live forecasts. Tests overwrite future results and check that no earlier feature moves.

- Promoted sides start with a clean record and the average Elo of the sides they replaced.
- The xG estimate for a season is fitted only on the five seasons before it.
- Rest days for a future fixture count league matches scheduled in between.

## Features

71 inputs per match. For each side: rolling goals, xG, shots on target and points (5 and 10 matches), the last ten matches at that venue, win, draw, loss, unbeaten and winless streaks, attack and defence ratings, Elo, average opponent Elo, rest, congestion, league position, points and goal difference per match, and promoted status. For the pair: Elo gap, head-to-head record, the league's current home advantage and expected goals from the ratings.

Attack and defence ratings compare a side's goals and xG with the league average for that venue. Each later match reduces an older match's weight by 2.5%, and small samples shrink toward average.

## Models

| Model | Inputs |
|---|---|
| Logistic Regression | All 71, standardised, strong regularisation |
| Random Forest | All 71, 400 trees, at least 40 matches per leaf |
| XGBoost | All 71, 200 trees of depth 2 |
| Poisson Regression | Goals from ratings, Elo gap and venue, with the Dixon-Coles low-score correction |
| Elo Rating Model | Elo gap only, through an ordered logit |
| Calibrated Ensemble | Weighted average of the five, then temperature scaling |

The Poisson model gives a full grid of scorelines. Every goal market is read from that grid, so all numbers on a match card agree. Half-time uses a second Poisson model fitted to first-half goals.

## Validation

- Walk-forward: every season from 2012-13 is split at 1 January, and all models are refitted before each block on earlier matches only.
- Settings and the selected model come from 2012-13 to 2018-19. Seasons from 2019-20 are the hold-out test.
- Ensemble weights for a season use only out-of-sample forecasts from earlier seasons.
- Selection uses log loss, which rewards honest probabilities. Accuracy ignores confidence.
- A few rating settings (Elo K, decay, shrinkage) were adjusted after a first full backtest had been viewed. The choice used development seasons only, and the hold-out score barely changed (0.9820 before, 0.9822 after).

## Explanations

"What moves the model" resets one input to the league average and shows how the win probability changes. It describes the model and does not show what causes results. The evidence list states facts with their sample sizes, including those that contradict the forecast.

## Known limits

- The model does not know about injuries, suspensions, transfers, manager changes or line-ups.
- Ratings react slowly to sudden change. A strong side in a crisis stays rated above its recent results for a while.
- Measured xG comes from three providers whose definitions differ slightly.
- Cup and European matches appear in the rest-day evidence from 2025-26, but the models count league matches only.
- Odds are Bet365 pre-match prices and are missing for 240 hold-out matches.
