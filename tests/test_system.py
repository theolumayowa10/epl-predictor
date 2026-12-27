"""Leakage, probability and storage tests on the real match table (a recent slice keeps them fast)."""
import numpy as np
import pandas as pd
import pytest

from epl import backtest as B, config as C, evaluate as E, features as F, models as M, pipeline as P, store
from epl.data import clean, collect


@pytest.fixture(scope="session")
def matches():
    m = clean.load_matches()
    return m[m.season >= 2021].reset_index(drop=True)


@pytest.fixture(scope="session")
def feats(matches):
    return F.build(matches)[0]


@pytest.fixture(scope="session")
def engine():
    return P.load_engine()


# ---------- leakage ----------
def test_future_results_cannot_change_past_features(matches, feats):
    cut = matches.date.iloc[len(matches) // 2]
    k = matches.date >= cut
    fake = matches.copy()
    for c in ("home_goals", "away_goals", "home_xg", "away_xg", "home_sot", "away_sot"):
        fake.loc[k, c] = 9
    X2, _ = F.build(fake)
    upto = matches.date <= cut                      # includes the match day itself
    pd.testing.assert_frame_equal(feats[upto], X2[upto])
    assert not feats[~upto].equals(X2[~upto])       # the tampering does reach later matches


def test_live_path_matches_training_path(matches, feats):
    """The engine's as-of state gives exactly the features the backtest used."""
    for i in (900, 1500, len(matches) - 5):
        r = matches.loc[i]
        got = F.state_before(matches, r.date, r.season).features(r.home, r.away, r.date)
        np.testing.assert_allclose([got[c] for c in F.FEATURES], feats.loc[i, F.FEATURES].astype(float), rtol=1e-9)


def test_backtest_trains_only_on_earlier_matches():
    bt = pd.read_parquet(P.F_BT)
    assert (pd.to_datetime(bt.trained_through) < bt.date).all()
    assert not bt.index.duplicated().any()


def test_blend_ignores_later_seasons():
    bt = pd.read_parquet(P.F_BT)
    a = B.fit_blend(bt, before_season=2020)
    b = B.fit_blend(bt[bt.season < 2020])
    assert a.weights == b.weights and a.n_fit == (bt.season < 2020).sum()


def test_odds_are_not_model_inputs():
    assert not [f for f in F.FEATURES if "odds" in f or "market" in f]


def test_xg_estimate_uses_only_earlier_seasons(matches):
    fake = matches.copy()
    fake.loc[fake.season == fake.season.max(), ["home_goals", "away_goals"]] = 9
    cols = ["home_xg_est", "away_xg_est"]
    pd.testing.assert_frame_equal(clean.estimate_xg(matches)[cols], clean.estimate_xg(fake)[cols])


# ---------- data ----------
def test_match_table_is_valid():
    assert clean.validate(clean.load_matches()) == []


def test_season_points_are_right():
    """2023-24 final table: City 91, Arsenal 89, Liverpool 82."""
    m = clean.load_matches()
    _, st = F.build(m[m.season == 2023], collect=False)
    t = st.table().set_index("team").points
    assert (t["Man City"], t["Arsenal"], t["Liverpool"]) == (91, 89, 82)


def test_partial_xg_rows_are_rejected():
    m = clean.load_matches().set_index(["season", "home", "away"])
    assert m.loc[(2024, "Liverpool", "Arsenal"), "xg_source"] == "Estimated from shots"


def test_fixtures_are_unplayed():
    f, m = clean.load_fixtures(), clean.load_matches()
    assert not set(map(tuple, f[clean.KEY].values)) & set(map(tuple, m[clean.KEY].values))


# ---------- probabilities ----------
def test_scoreline_maths():
    G = M.score_matrices(np.array([1.6, 0.7]), np.array([1.1, 2.2]), -0.05)
    np.testing.assert_allclose(G.sum(axis=(1, 2)), 1)
    p = np.array([[.5, .3, .2], [.2, .2, .6]])
    np.testing.assert_allclose(M.outcome_probs(M.reconcile(G, p)), p)
    assert (G >= 0).all()


def test_backtest_probabilities_sum_to_one():
    bt = pd.read_parquet(P.F_BT)
    for k in [*M.BASE, "ensemble", "baserate"]:
        np.testing.assert_allclose(B.probs(bt, k).sum(axis=1), 1, atol=1e-6)


def test_metrics_known_values():
    p, y = np.array([[1., 0, 0], [0, 1., 0]]), np.array([0, 1])
    assert E.brier(p, y) == 0 and E.log_loss(p, y) == 0 and E.rps(p, y) == 0
    u = np.full((3, 3), 1 / 3)
    assert E.log_loss(u, np.array([0, 1, 2])) == pytest.approx(np.log(3)) and E.brier(u, np.array([0, 1, 2])) == pytest.approx(2 / 3)


# ---------- engine ----------
def test_live_prediction_is_consistent(engine):
    f = engine.fixtures.iloc[-1]
    r = engine.predict(f.home, f.away, f.kickoff)
    assert r.kind == "live" and r.probs.sum() == pytest.approx(1)
    np.testing.assert_allclose(M.outcome_probs(r.grid[None])[0], r.probs, atol=1e-6)
    g = r.goals
    assert g["over25"] == pytest.approx(r.grid[np.add.outer(range(11), range(11)) >= 3].sum())
    assert r.half.sum() == pytest.approx(1) and len(r.evidence) >= 5 and len(r.drivers) >= 5


def test_retrospective_prediction_matches_no_future(engine):
    r = engine.predict("Liverpool", "Arsenal", "2025-05-11")
    assert r.kind == "retrospective" and r.trained_through < "2025-05-11" and r.data_through < "2025-05-11"


@pytest.mark.parametrize("args", [("Arsenal", "Arsenal", "2027-02-01"), ("Arsenal", "Luton", "2027-02-01"), ("Arsenal", "Chelsea", "2005-02-01")])
def test_bad_requests_are_refused(engine, args):
    with pytest.raises(ValueError):
        engine.predict(*args)


# ---------- storage ----------
def test_store_and_settle(engine, tmp_path, monkeypatch):
    monkeypatch.setattr(C, "DB_PATH", tmp_path / "t.db")
    f = engine.fixtures.iloc[-1]
    r = engine.predict(f.home, f.away, f.kickoff)
    store.save(r, kickoff=f.kickoff, created=f.kickoff - pd.Timedelta(days=1), odds=(2.0, 3.4, 4.0))
    store.save(r, kickoff=f.kickoff, created=f.kickoff + pd.Timedelta(hours=1))      # too late to count
    d = store.load()
    assert set(d.kind) == {"live", "late"} and len(store.scored_live(d)) == 0
    done = pd.DataFrame([{"season": f.season, "home": f.home, "away": f.away, "home_goals": 2, "away_goals": 0}])
    assert store.settle(done) == 2 and store.settle(done) == 0
    s = store.scored_live(store.load())
    assert len(s) == 1 and s.actual.iloc[0] == "H"


# ---------- optional sources (mocked, no network) ----------
class _R:
    def __init__(self, body): self.body = body
    def raise_for_status(self): pass
    def json(self): return self.body


def test_football_data_org_adapter(monkeypatch):
    monkeypatch.setattr(C, "FOOTBALL_DATA_ORG_KEY", "x")
    body = {"matches": [
        {"utcDate": "2026-12-27T14:00:00Z", "status": "FINISHED", "matchday": 17, "homeTeam": {"name": "Coventry City FC"}, "awayTeam": {"name": "Chelsea FC"},
         "score": {"fullTime": {"home": 0, "away": 1}, "halfTime": {"home": 0, "away": 1}}},
        {"utcDate": "2026-12-30T19:30:00Z", "status": "TIMED", "matchday": 18, "homeTeam": {"name": "Fulham FC"}, "awayTeam": {"name": "Arsenal FC"}, "score": {}}]}
    monkeypatch.setattr(collect.requests, "get", lambda *a, **k: _R(body))
    res, fix = clean._live_org_rows(2026)
    assert res.iloc[0][["home", "away", "away_goals"]].tolist() == ["Coventry", "Chelsea", 1] and fix.iloc[0].home == "Fulham"


def test_no_key_means_no_call(monkeypatch):
    monkeypatch.setattr(C, "FOOTBALL_DATA_ORG_KEY", "")
    monkeypatch.setattr(C, "API_FOOTBALL_KEY", "")
    monkeypatch.setattr(collect.requests, "get", lambda *a, **k: pytest.fail("network call without a key"))
    assert collect.fetch_football_data_org(2026) == [] and collect.fetch_api_football_injuries(2026, "2026-12-30") == []


def test_download_falls_back_to_cache(tmp_path, monkeypatch):
    def boom(*a, **k): raise collect.requests.ConnectionError("down")
    monkeypatch.setattr(collect.requests, "get", boom)
    monkeypatch.setattr(collect.time, "sleep", lambda s: None)
    f = tmp_path / "a.csv"
    f.write_text("old")
    assert collect.fetch("http://x", f, force=True).read_text() == "old"
    with pytest.raises(collect.DownloadError):
        collect.fetch("http://x", tmp_path / "b.csv")


def test_models_refit_when_library_versions_change(monkeypatch):
    called = []
    real = P.joblib.load(P.F_BUNDLE)
    monkeypatch.setattr(P.joblib, "load", lambda f: {**real, "versions": {} if not called else P._versions()})
    monkeypatch.setattr(P, "train", lambda: called.append(1))
    assert P.load_bundle() is real["bundle"] and called == [1]


def test_maintenance_page_is_not_cached_as_data(tmp_path, monkeypatch):
    class Page:
        status_code, content = 200, b"<!DOCTYPE html><html>We will come back soon</html>"
        def raise_for_status(self): pass
    monkeypatch.setattr(collect.requests, "get", lambda *a, **k: Page())
    assert collect.fetch("http://x", tmp_path / "a.json", required=False) is None and not (tmp_path / "a.json").exists()


def test_understat_api_adapter(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RAW", tmp_path)
    (tmp_path / "understat_api").mkdir()
    (tmp_path / "understat_api" / "2015.json").write_text(clean.json.dumps({"dates": [
        {"isResult": True, "h": {"title": "Manchester United"}, "a": {"title": "Tottenham"}, "xG": {"h": "0.63", "a": "0.67"}}, {"isResult": False}]}))
    r = clean.load_understat_api().iloc[0]
    assert (r.season, r.home, r.away, r.home_xg) == (2015, "Man United", "Tottenham", 0.63)


def test_rows_with_extra_commas_are_kept(tmp_path):
    f = tmp_path / "2003.csv"
    f.write_text("Date,HomeTeam,AwayTeam,FTHG\n16/08/03,Arsenal,Everton,2\n17/08/03,Leeds,Newcastle,2,,,\n")
    assert clean.read_results_csv(f).HomeTeam.tolist() == ["Arsenal", "Leeds"]
