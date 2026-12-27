from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import data, ui
from epl import config as C, models as M, store
from epl.data import clean

e = data.engine()
ui.head("Match Predictor", "Pick a scheduled fixture, or any two teams and a date. Past dates rebuild the models as they stood that morning.")

mode = st.segmented_control("Match type", ["Scheduled fixture", "Any two teams and date"], default="Scheduled fixture", label_visibility="collapsed") or "Scheduled fixture"
kickoff = None
if mode == "Scheduled fixture":
    f = e.fixtures.reset_index(drop=True)
    if not len(f):
        st.info("No scheduled fixtures are in the data. Choose any two teams and a date instead.")
        st.stop()
    first = int((f.kickoff > store.now()).to_numpy().argmax())
    i = st.selectbox("Fixture", f.index, index=first, format_func=lambda i: f"{ui.london(f.kickoff[i]):%a %d %b %Y, %H:%M}   {C.display(f.home[i])} v {C.display(f.away[i])}")
    home, away, date, kickoff = f.home[i], f.away[i], f.kickoff[i], f.kickoff[i]
else:
    c1, c2, c3 = st.columns(3)
    nxt = (store.now() + pd.Timedelta(days=1)).date()
    date = c3.date_input("Match date", value=nxt, min_value=pd.Timestamp(C.FIRST_BACKTEST_SEASON, 8, 18).date(), max_value=pd.Timestamp(e.season + 1, 5, 31).date(), format="DD/MM/YYYY")
    teams = sorted(e.teams[min(C.season_of(pd.Timestamp(date)), e.season)])
    home = c1.selectbox("Home team", teams, format_func=C.display)
    away = c2.selectbox("Away team", [t for t in teams if t != home], format_func=C.display)
    k = e.fixtures[(e.fixtures.home == home) & (e.fixtures.away == away) & (e.fixtures.kickoff.dt.date == date)]
    kickoff = k.kickoff.iloc[0] if len(k) else None

if st.button("Generate prediction", type="primary", icon=":material/bolt:"):
    past = pd.Timestamp(date).normalize() <= e.data_through
    try:
        with st.spinner("Refitting the models on matches before this date" if past else "Calculating"):
            r = e.predict(home, away, date)
        store.save(r, kickoff=kickoff)
        st.session_state.pred, st.session_state.kickoff = r, kickoff
    except ValueError as ex:
        st.error(str(ex))
r = st.session_state.get("pred")
if r is None:
    st.caption("Press Generate prediction to see probabilities, scorelines, goal markets and the evidence behind them.")
    st.stop()

H, A, g = C.display(r.home), C.display(r.away), r.goals
pc = ui.whole_pcts(r.probs)
when = ui.london(st.session_state.kickoff).strftime("%A %d %B %Y, %H:%M") if st.session_state.kickoff is not None else f"{r.date:%A %d %B %Y}"
fav = [f"{H} to win", "a draw", f"{A} to win"][int(r.probs.argmax())]
ui.html(f'''<div class="card"><div class="row meta"><span>{when}</span><span>{"Retrospective forecast" if r.kind == "retrospective" else "Forecast"}, data through {pd.Timestamp(r.data_through):%d %b %Y}</span></div>
<div class="hero" style="margin:14px 0 10px"><div>{ui.crest(r.home, 64)}<div class="n">{escape(H)}</div><div class="meta">Expected goals {g["exp_home"]:.2f}</div></div>
<div><div class="meta">Most likely score</div><div class="s">{g["score_h"]:.0f} - {g["score_a"]:.0f}</div><div class="meta">{g["score_p"]:.0%} chance</div></div>
<div>{ui.crest(r.away, 64)}<div class="n">{escape(A)}</div><div class="meta">Expected goals {g["exp_away"]:.2f}</div></div></div>
{ui.prob_bar(r.probs, big=True)}
<div class="pct" style="margin-top:6px"><span><i class="dot" style="background:{ui.HOME}"></i>Home win {pc[0]}%</span><span><i class="dot" style="background:{ui.DRAW}"></i>Draw {pc[1]}%</span><span><i class="dot" style="background:{ui.AWAY}"></i>Away win {pc[2]}%</span></div></div>''')
if g["score_h"] == g["score_a"] and r.pick != "D":
    st.caption(f"The most likely result is {fav}, although {g['score_h']:.0f}-{g['score_a']:.0f} is the single likeliest score. Wins are spread over many scorelines, draws over few.")
for n in r.notes:
    st.info(n, icon=":material/info:")
if r.kind == "retrospective":
    x = e.m[(e.m.home == r.home) & (e.m.away == r.away) & (e.m.date == r.date)]
    if len(x):
        x = x.iloc[0]
        st.success(f"Actual result: {H} {x.home_goals:.0f}-{x.away_goals:.0f} {A}. The model's likeliest result was {'right' if x.result == r.pick else 'wrong'}.", icon=":material/flag:")
    else:
        st.caption("These teams did not meet on this date, so there is no actual result to compare.")

pct = lambda v: f"{v:.0%}"
hn = int(r.half.argmax())
ui.tiles([("Over 2.5 goals", pct(g["over25"]), f"Under 2.5: {1 - g['over25']:.0%}"), ("Both teams to score", pct(g["btts"]), f"No: {1 - g['btts']:.0%}"),
          ("Expected total goals", f"{g['exp_home'] + g['exp_away']:.2f}", "Sum of both sides"), ("Half-time", [f"{r.home} lead", "Level", f"{r.away} lead"][hn], " / ".join(f"{v}%" for v in ui.whole_pcts(r.half)) + " (home, level, away)"),
          (f"{r.home} clean sheet", pct(g["home_cs"]), "No goals conceded"), (f"{r.away} clean sheet", pct(g["away_cs"]), "No goals conceded")])

tab_why, tab_score, tab_models, tab_news, tab_odds = st.tabs(["Why this forecast", "Scorelines", "All models", "Injuries and suspensions", "Compare with odds"])

with tab_why:
    a, b = st.columns(2, gap="medium")
    with a:
        st.subheader("What moves the model", anchor=False)
        st.caption(f"Change in the {H} win chance compared with setting each input to the league average. This describes the model. It does not show what causes results.")
        d = r.drivers.iloc[::-1]
        lab = [f"{v:+.1f}" for v in d.home_pp]
        fig = go.Figure(go.Bar(x=d.home_pp, y=d.factor, orientation="h", marker_color=np.where(d.home_pp >= 0, ui.HOME, ui.AWAY), text=lab, textposition="outside", cliponaxis=False, textfont_color=ui.INK, width=.55,
                               customdata=d[["draw_pp", "away_pp"]], hovertemplate="%{y}<br>Home win %{x:+.1f} points<br>Draw %{customdata[0]:+.1f}<br>Away win %{customdata[1]:+.1f}<extra></extra>"))
        m = max(3, d.home_pp.abs().max() * 1.35)
        ui.plot(ui.fig_style(fig, 60 + 42 * len(d), legend=False).update_xaxes(range=[-m, m], title=f"Points (right favours {r.home})"), "drv")
        st.subheader("Last ten league matches", anchor=False)
        st.caption("Average per match. Runs can span two seasons.")
        cmp = r.comparison.iloc[::-1]
        fig = go.Figure()
        for side, name, col in (("away", A, ui.AWAY), ("home", H, ui.HOME)):
            fig.add_bar(x=cmp[side], y=cmp.index, orientation="h", name=name, marker_color=col, text=[f"{v:.1f}" for v in cmp[side]], textposition="outside", textfont_color=ui.INK, cliponaxis=False,
                        hovertemplate=f"{name}<br>%{{y}}: %{{x:.2f}}<extra></extra>")
        ui.plot(ui.fig_style(fig, 380).update_layout(legend_traceorder="reversed", bargroupgap=.08), "cmp")
    with b:
        st.subheader("Evidence", anchor=False)
        st.caption("Facts from matches before this fixture. The selected model sees them through its ratings, not one by one.")
        tag = {"home": f"Favours {r.home}", "away": f"Favours {r.away}", "even": "Little between them"}
        dot = {"home": ui.HOME, "away": ui.AWAY, "even": ui.DRAW}
        ui.html('<div class="card">' + "".join(f'<div class="ev"><div class="row"><b>{escape(x["topic"])}</b><span class="tag"><i class="dot" style="background:{dot[x["edge"]]}"></i>{escape(tag[x["edge"]])}</span></div>'
                                               f'<div style="margin-top:4px;font-size:.9rem">{escape(x["text"])}</div></div>' for x in r.evidence) + "</div>")

with tab_score:
    a, b = st.columns([1.2, 1], gap="medium")
    with a:
        st.subheader("Chance of each score", anchor=False)
        n = 6
        z = 100 * r.grid[:n, :n].T
        fig = go.Figure(go.Heatmap(z=z, x=[str(i) for i in range(n)], y=[str(i) for i in range(n)], colorscale=[[0, "#14233b"], [.5, "#1b64be"], [1, "#9dc8f7"]], showscale=False, xgap=2, ygap=2,
                                   hovertemplate=f"{r.home} %{{x}}, {r.away} %{{y}}<br>%{{z:.1f}}%<extra></extra>"))
        for y in range(n):
            for x in range(n):
                if z[y, x] >= 1:
                    fig.add_annotation(x=x, y=y, text=f"{z[y, x]:.0f}%", showarrow=False, font=dict(color="#0b0b0b" if z[y, x] > .72 * z.max() else "#ffffff", size=13))
        ui.plot(ui.fig_style(fig, 400, legend=False).update_xaxes(title=f"{H} goals", type="category", showgrid=False).update_yaxes(title=f"{A} goals", type="category", showgrid=False), "grid")
        st.caption(f"Scores above five goals are left out here and make up {1 - r.grid[:n, :n].sum():.1%} of the total.")
    with b:
        st.subheader("Eight likeliest scores", anchor=False)
        t = r.top_scores(8)
        ui.html('<div class="card">' + ui.table([[f"<b>{x.home}-{x.away}</b>", ["Home win", "Draw", "Away win"][0 if x.home > x.away else 1 if x.home == x.away else 2], f"{x.p:.1%}", f"{1 / x.p:.1f}"] for x in t.itertuples()],
                                                [("Score", "t"), ("Result", "t"), ("Chance", ""), ("Fair odds", "")]) + "</div>")
        x = data.report()[0]["extra"]
        st.caption(f"Exact scores are hard. In the hold-out seasons the likeliest score was right {x['exact_score_hit_rate']:.1%} of the time.")

with tab_models:
    st.caption("All five models and the ensemble see the same match. The selected model had the lowest log loss in the development seasons.")
    rows = [[f"{C_name}{' (selected)' if k == r.champion else ''}", *[f"{v:.1%}" for v in r.by_model[k]]] for k in [*M.BASE, "ensemble"] for C_name in [data.model_name(k)]]
    ui.html('<div class="card">' + ui.table(rows, [("Model", "t"), ("Home win", ""), ("Draw", ""), ("Away win", "")], highlight=[[*M.BASE, "ensemble"].index(r.champion)]) + "</div>")
    st.subheader("Second opinion: what moves Logistic Regression", anchor=False)
    st.caption("This model uses form, rest and head-to-head directly. Bars show the change in its home win chance when a whole group of inputs is set to its typical value.")
    d = r.second_opinion.iloc[::-1]
    fig = go.Figure(go.Bar(x=d.home_pp, y=d.factor, orientation="h", marker_color=np.where(d.home_pp >= 0, ui.HOME, ui.AWAY), text=[f"{v:+.1f}" for v in d.home_pp], textposition="outside", cliponaxis=False, textfont_color=ui.INK, width=.55, hovertemplate="%{y}: %{x:+.1f} points<extra></extra>"))
    m = max(3, d.home_pp.abs().max() * 1.35)
    ui.plot(ui.fig_style(fig, 340, legend=False).update_xaxes(range=[-m, m], title=f"Points (right favours {r.home})"), "second")

with tab_news:
    av = clean.load_availability()
    if r.kind == "retrospective":
        st.info("Injury lists are current only. No reliable history is available for past dates.")
    elif not len(av):
        st.info("No availability data. Run an update to fetch the official FPL flags.")
    else:
        st.caption("Official Fantasy Premier League flags at the last update. The models do not use them, because there is no long, reliable injury history to test against. Judge them yourself.")
        for col, t in zip(st.columns(2, gap="medium"), (r.home, r.away)):
            x = av[av.team == t]
            with col:
                st.subheader(C.display(t), anchor=False)
                if not len(x):
                    st.write("No players flagged.")
                else:
                    ui.html('<div class="card">' + ui.table([[f"{escape(str(p.player))}", p.status, f"{p.minutes:.0f}" if p.minutes == p.minutes else "–", f'<span style="white-space:normal">{escape(str(p.news))}</span>'] for p in x.itertuples()],
                                                            [("Player", "t"), ("Status", "t"), ("Mins", ""), ("News", "t")]) + "</div>")

with tab_odds:
    mk = data.report()[0]["market"]
    st.write(f"Enter decimal odds to compare them with the model. Over {mk['matches']:,} hold-out matches the bookmaker's prices were more accurate than this model "
             f"(log loss {mk['market']['log_loss']:.3f} against {mk['model']['log_loss']:.3f}). Where the two disagree, the bookmaker has been the better guide on average.")
    c = st.columns(3)
    o = [c[i].number_input(n, min_value=1.01, value=None, step=.05, format="%.2f", placeholder="e.g. 2.10") for i, n in enumerate((f"{H} win", "Draw", f"{A} win"))]
    if all(o):
        inv = np.array([1 / x for x in o])
        fair, ev = inv / inv.sum(), r.probs * np.array(o) - 1
        if inv.sum() < 1:
            st.warning("These odds add up to less than 100%, which a single bookmaker would not offer. Check them.")
        ui.html('<div class="card">' + ui.table([[n, f"{x:.2f}", f"{q:.1%}", f"{p:.1%}", f"{v:+.1%}"] for n, x, q, p, v in zip((H, "Draw", A), o, fair, r.probs, ev)],
                                                [("Outcome", "t"), ("Odds", ""), ("Bookmaker's chance", ""), ("Model's chance", ""), ("Expected return if the model is right", "")]) + "</div>")
        st.caption(f"Bookmaker margin {inv.sum() - 1:.1%}, removed from the bookmaker's chance column.")
        if r.kind == "live" and st.button("Save these odds with the forecast", icon=":material/bookmark:"):
            store.save(r, kickoff=st.session_state.kickoff, odds=tuple(map(float, o)))
            st.success("Saved. Prediction History will track it as a one-unit paper bet once the match is played.")
