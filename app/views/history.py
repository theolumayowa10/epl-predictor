import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import data, ui
from epl import config as C, evaluate as E, store

e = data.engine()
store.settle(e.m)
ui.head("Prediction History", "Forecasts you generated, and the full backtest record, against actual results.")
tab_live, tab_bt = st.tabs(["My predictions", "Backtest record"])

with tab_live:
    d = store.load()
    live = store.scored_live(d) if len(d) else d
    waiting = d[(d.kind == "live") & d.actual.isna()].drop_duplicates(["season", "home", "away"]) if len(d) else d
    y = live.actual.map({"H": 0, "D": 1, "A": 2}).to_numpy() if len(live) else None
    p = live[["p_home", "p_draw", "p_away"]].to_numpy() if len(live) else None
    ui.tiles([("Waiting for a result", len(waiting), "Fixtures forecast before kick-off"), ("Settled forecasts", len(live), "Last forecast before kick-off counts"),
              ("Accuracy", f"{live.correct.astype(float).mean():.1%}" if len(live) else "–", "Settled forecasts only"), ("Log loss", f"{E.log_loss(p, y):.3f}" if len(live) else "–", "Lower is better")])
    if len(live) < 50:
        st.caption("A few dozen matches say little about a model. Expect big swings until at least 200 forecasts have settled.")
    if not len(d):
        st.info("No predictions yet. Generate one on the Match Predictor page, or run `python -m epl upcoming`.")
    else:
        kinds = {"live": "Before kick-off", "late": "After kick-off", "retrospective": "Retrospective"}
        sel = st.multiselect("Show", list(kinds), default=list(kinds), format_func=kinds.get)
        x = d[d.kind.isin(sel)]
        t = pd.DataFrame({"Match date": pd.to_datetime(x.match_date), "Home": x.home.map(C.display), "Away": x.away.map(C.display), "Home win": 100 * x.p_home, "Draw": 100 * x.p_draw, "Away win": 100 * x.p_away,
                          "Predicted": x.pick.map(C.OUTCOME_NAMES), "Likeliest score": [f"{a}-{b}" for a, b in zip(x.score_h, x.score_a)],
                          "Actual": ["Pending" if a != a else f"{a:.0f}-{b:.0f}" for a, b in zip(x.actual_h.astype(float), x.actual_a.astype(float))],
                          "Correct": ["" if c is None else "✓" if c else "✗" for c in x.correct], "Type": x.kind.map(kinds), "Made (UTC)": pd.to_datetime(x.created_at)})
        f = st.column_config.NumberColumn(format="%.1f%%")
        st.dataframe(t, hide_index=True, width="stretch", column_config={"Home win": f, "Draw": f, "Away win": f, "Match date": st.column_config.DateColumn(format="DD MMM YYYY"), "Made (UTC)": st.column_config.DatetimeColumn(format="DD MMM, HH:mm")})
        st.download_button("Download as CSV", d.to_csv(index=False), "my_predictions.csv", "text/csv", icon=":material/download:")
        b = d[(d.kind == "live") & d.odds_h.notna()].drop_duplicates(["season", "home", "away"])
        if len(b):
            st.subheader("Paper bets", anchor=False)
            P, O = b[["p_home", "p_draw", "p_away"]].to_numpy(), b[["odds_h", "odds_d", "odds_a"]].to_numpy(float)
            ev = P * O - 1
            k = ev.argmax(axis=1)
            r = np.arange(len(b))
            bet = ev[r, k] > 0
            won = b.actual.to_numpy() == np.array(C.OUTCOMES)[k]
            done = b.actual.notna().to_numpy() & bet
            pl = np.where(won, O[r, k] - 1, -1)
            st.write(f"{bet.sum()} of {len(b)} forecasts with saved odds had a positive model edge. {done.sum()} have settled, for {pl[done].sum():+.2f} units at one unit a bet.")

with tab_bt:
    bt = data.backtest()
    c1, c2 = st.columns(2)
    seas = c1.selectbox("Season", ["All seasons", *[C.season_label(s) for s in sorted(bt.season.unique(), reverse=True)]])
    x = bt if seas == "All seasons" else bt[bt.season == int(seas[:4])]
    team = c2.selectbox("Team", ["All teams", *sorted(set(x.home) | set(x.away))])
    if team != "All teams":
        x = x[(x.home == team) | (x.away == team)]
    x = x.sort_values(["date", "home"])
    y = x.result.map({"H": 0, "D": 1, "A": 2}).to_numpy()
    ui.tiles([("Matches", f"{len(x):,}", "Each forecast before kick-off"), ("Accuracy", f"{x.correct.mean():.1%}", f"{x.correct.sum():,} right"), ("Log loss", f"{E.log_loss(x[['p_home', 'p_draw', 'p_away']].to_numpy(), y):.3f}", "Lower is better"),
              ("Exact score right", f"{((x.score_h == x.home_goals) & (x.score_a == x.away_goals)).mean():.1%}", "Single likeliest score")])
    w = min(100, max(10, len(x) // 4))
    roll, home = x.correct.astype(float).rolling(w).mean(), x.result.eq("H").astype(float).rolling(w).mean()
    st.subheader("Accuracy over time", anchor=False)
    st.caption(f"Share correct over the last {w} matches, against always picking the home side.")
    z = x.assign(r=roll, h=home).dropna(subset=["r"]).groupby("date")[["r", "h"]].last()
    fig = go.Figure()
    fig.add_scatter(x=z.index, y=z.h, mode="lines", name="Always home win", line=dict(color=ui.MUTED, width=2), hovertemplate="%{y:.0%}<extra>Always home win</extra>")
    fig.add_scatter(x=z.index, y=z.r, mode="lines", name="Model", line=dict(color=ui.ACCENT, width=2), hovertemplate="%{y:.0%}<extra>Model</extra>")
    ui.plot(ui.fig_style(fig, 320).update_layout(hovermode="x unified").update_yaxes(tickformat=".0%", range=[0, 1]), "roll")
    v = x.iloc[::-1]
    t = pd.DataFrame({"Date": v.date, "Home": v.home.map(C.display), "Away": v.away.map(C.display), "Home win": 100 * v.p_home, "Draw": 100 * v.p_draw, "Away win": 100 * v.p_away, "Predicted": v.pick.map(C.OUTCOME_NAMES),
                      "Actual": v.result.map(C.OUTCOME_NAMES), "Score": [f"{a:.0f}-{b:.0f}" for a, b in zip(v.home_goals, v.away_goals)], "Correct": np.where(v.correct, "✓", "✗"), "Models trained through": v.trained_through})
    f = st.column_config.NumberColumn(format="%.1f%%")
    st.dataframe(t, hide_index=True, width="stretch", column_config={"Home win": f, "Draw": f, "Away win": f, "Date": st.column_config.DateColumn(format="DD MMM YYYY")})
    st.download_button("Download as CSV", t.to_csv(index=False), "backtest_record.csv", "text/csv", icon=":material/download:")
