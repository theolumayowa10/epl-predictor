"""Choose hyperparameters on the development seasons only (2012-13 to 2018-19). Hold-out seasons are never loaded."""
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from epl import backtest as B, config as C, evaluate as E, features as F, models as M
from epl.data import clean

m = clean.load_matches()
m = m[m.season < C.FIRST_HOLDOUT_SEASON]
X, _ = F.build(m)
GRID = {"logistic": (M.make_logistic, [{"logistic_alpha": a} for a in (1000.0, 300.0, 100.0, 30.0, 10.0)]),
        "forest": (M.make_forest, [{"forest_leaf": n} for n in (15, 40, 80)]),
        "xgboost": (M.make_xgb, [{"xgb_depth": d, "xgb_rounds": r} for d in (2, 3) for r in (100, 200, 350)])}


def score(make, p):
    ll = []
    for s in range(C.FIRST_BACKTEST_SEASON, C.FIRST_HOLDOUT_SEASON):
        tr, te = (m.season < s) & (m.season >= C.TRAIN_FROM_SEASON), m.season == s
        ll.append(E.log_loss(make({**M.PARAMS, **p}).fit(X[tr], m[tr]).predict_proba(X[te]), M.y_index(m[te])))
    return float(np.mean(ll))


jobs = [(n, mk, p) for n, (mk, ps) in GRID.items() for p in ps]
res = Parallel(n_jobs=-1)(delayed(score)(mk, p) for _, mk, p in jobs)
for (n, _, p), s in sorted(zip(jobs, res), key=lambda t: (t[0][0], t[1])):
    print(f"{n:9s} {s:.5f} {p}")
