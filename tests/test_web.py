"""The browser version must give the same numbers as the Python engine."""
import json
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from epl import config as C, export_web, models as M, pipeline as P


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not installed")
def test_javascript_matches_python(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "DB_PATH", tmp_path / "t.db")
    e = P.load_engine()
    data = export_web.build(e)
    (tmp_path / "d.json").write_text(json.dumps(data))
    pairs = [(h, a) for h in data["teams"] for a in data["teams"] if h != a]
    js = f"""const E=require({json.dumps(str(C.ROOT / 'web' / 'model.js'))}),d=require({json.dumps(str(tmp_path / 'd.json'))});
    console.log(JSON.stringify({json.dumps(pairs)}.map(([h,a])=>{{const r=E.predict(d,h,a);return [...r.p,r.eh,r.ea,r.over,r.btts,r.homeCs,r.awayCs,...r.half,r.scores[0].h,r.scores[0].a]}})))"""
    got = np.array(json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout))
    date = e.data_through + pd.Timedelta(days=1)
    s = e.state(date, e.season)
    X = pd.DataFrame([s.features(h, a, date) for h, a in pairs])
    g = e.bundle.models["poisson"].matrices(X)
    k = M.markets(g)
    want = np.column_stack([M.outcome_probs(g), k[["exp_home", "exp_away", "over25", "btts", "home_cs", "away_cs"]], e.bundle.half.predict_proba(X), k[["score_h", "score_a"]]])
    np.testing.assert_allclose(got, want, atol=1e-9)
    # and the drivers shown for one match
    r = e.predict(*pairs[7], date)
    out = json.loads(subprocess.run(["node", "-e", f"const E=require({json.dumps(str(C.ROOT / 'web' / 'model.js'))}),d=require({json.dumps(str(tmp_path / 'd.json'))});console.log(JSON.stringify(E.predict(d,...{json.dumps(pairs[7])}).drivers.map(x=>x.home)))"],
                                    capture_output=True, text=True, check=True).stdout)
    np.testing.assert_allclose(sorted(out), sorted(r.drivers.home_pp), atol=1e-6)
