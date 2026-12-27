from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import data, ui
from epl import config as C
from epl.data import clean

e = data.engine()
s = e.state(e.data_through + pd.Timedelta(days=1), e.season)
ui.head("Team Intelligence", "Strength, form and trends for every current Premier League side.")
teams = sorted(s.current)
t = st.selectbox("Team", teams, format_func=C.display)



def label_spots(o: pd.DataFrame) -> list[str]:
    """Place each label on the side with the most room, so close teams stay readable."""
    x, y = (o.attack / np.ptp(o.attack)).to_numpy(), (-o.defence / np.ptp(o.defence)).to_numpy()
    sides = {"top center": (0, .045), "bottom center": (0, -.045), "middle right": (.07, 0), "middle left": (-.07, 0)}
    used, out = list(zip(x, y)), []
    for px, py in zip(x, y):
        def room(s):
            cx, cy = px + sides[s][0], py + sides[s][1]
            return min(max(abs(cx - ux) / .09, abs(cy - uy) / .045) for ux, uy in used if (ux, uy) != (px, py))
        best = next((s for s in sides if room(s) >= 1), max(sides, key=room))
        used.append((px + sides[best][0], py + sides[best][1]))
        out.append(best)
    return out


R = pd.DataFrame({x: {**s.strength(x), "elo": s.teams[x].elo} for x in teams}).T
rank = {"elo": R.elo.rank(ascending=False), "attack": R.attack.rank(ascending=False), "defence": R.defence.rank()}
tb = s.table().set_index("team").loc[t]
log = pd.DataFrame(s.teams[t].log)
cur = log[log.season == e.season]
L = {3: "W", 1: "D", 0: "L"}
ui.html(f'<div class="card row" style="flex-wrap:wrap"><div class="tm" style="font-size:1.3rem">{ui.crest(t, 48)}{escape(C.display(t))}</div><div>{ui.pills([L[p] for p in cur.pts][-10:])}<div class="meta" style="text-align:right">Last {min(len(cur), 10)} league matches, latest right</div></div></div>')
ui.tiles([("League position", str(tb.position), f"{tb.points} points from {tb.played}"), ("Elo rating", f"{R.elo[t]:.0f}", f"Rank {rank['elo'][t]:.0f} of 20"),
          ("Attack rating", f"{R.attack[t]:.2f}", f"Rank {rank['attack'][t]:.0f}. 1.00 is average, higher is better"), ("Defence rating", f"{R.defence[t]:.2f}", f"Rank {rank['defence'][t]:.0f}. 1.00 is average, lower is better"),
          ("Points per match", f"{cur.pts.mean():.2f}", f"Last 5: {cur.pts.tail(5).mean():.2f}")])

a, b = st.columns(2, gap="medium")
with a:
    st.subheader("Attack and defence across the league", anchor=False)
    st.caption("Top right is best: scores more and concedes less than average.")
    o = R.drop(t)
    fig = go.Figure()
    fig.add_scatter(x=o.attack, y=o.defence, mode="markers+text", text=[C.short(x) for x in o.index], textposition=label_spots(o), textfont=dict(color=ui.MUTED, size=11), marker=dict(size=10, color=ui.MUTED, line=dict(color=ui.CARD, width=2)),
                    customdata=[C.display(x) for x in o.index], hovertemplate="%{customdata}<br>Attack %{x:.2f}<br>Defence %{y:.2f}<extra></extra>")
    fig.add_scatter(x=[R.attack[t]], y=[R.defence[t]], mode="markers+text", text=[C.short(t)], textposition="top center", textfont=dict(color=ui.INK, size=13), marker=dict(size=15, color=ui.ACCENT, line=dict(color=ui.CARD, width=2)),
                    hovertemplate=f"{C.display(t)}<br>Attack %{{x:.2f}}<br>Defence %{{y:.2f}}<extra></extra>")
    ui.plot(ui.fig_style(fig, 400, legend=False).update_xaxes(title="Attack rating").update_yaxes(title="Defence rating (lower is better)", autorange="reversed"), "sc")
with b:
    st.subheader("Home and away this season", anchor=False)
    v = cur.groupby("venue").agg(n=("pts", "size"), pts=("pts", "mean"), gf=("gf", "mean"), ga=("ga", "mean"), xgf=("xgf", "mean"), xga=("xga", "mean")).reindex(["H", "A"])
    st.caption(f"Average per match: {v.n.fillna(0)['H']:.0f} at home, {v.n.fillna(0)['A']:.0f} away.")
    names = {"pts": "Points", "gf": "Goals scored", "ga": "Goals conceded", "xgf": "xG created", "xga": "xG conceded"}
    fig = go.Figure()
    for k, n, col in (("A", "Away", ui.AWAY), ("H", "Home", ui.HOME)):
        x = [v.loc[k, c] for c in names][::-1]
        fig.add_bar(x=x, y=list(names.values())[::-1], orientation="h", name=n, marker_color=col, text=[f"{i:.1f}" for i in x], textposition="outside", textfont_color=ui.INK, cliponaxis=False, hovertemplate=n + "<br>%{y}: %{x:.2f}<extra></extra>")
    ui.plot(ui.fig_style(fig, 400).update_layout(legend_traceorder="reversed", bargroupgap=.08), "ha")

h = e.m[(e.m.home == t) | (e.m.away == t)].copy()
at = h.home == t
for k in ("goals", "xg", "xg_est"):
    h[f"{k}_for"], h[f"{k}_against"] = np.where(at, h[f"home_{k}"], h[f"away_{k}"]), np.where(at, h[f"away_{k}"], h[f"home_{k}"])
seasons = sorted(h.season.unique(), reverse=True)[:8]
n = st.segmented_control("Trend period", ["This season", "Last two seasons in the league", "Last five seasons in the league"], default="Last two seasons in the league") or "Last two seasons in the league"
x = h[h.season.isin(seasons[: {"T": 1}.get(n[0], 2 if "two" in n else 5)])].copy()
est = x.xg_source.eq("Estimated from shots")
for k in ("for", "against"):
    x[f"xg_{k}"] = x[f"xg_{k}"].fillna(x[f"xg_est_{k}"])
c1, c2 = st.columns(2, gap="medium")
for col, k, title in ((c1, "for", "Goals scored and xG created"), (c2, "against", "Goals conceded and xG conceded")):
    with col:
        st.subheader(title, anchor=False)
        st.caption("Five-match rolling average, restarted each season.")
        roll = x.groupby("season")[[f"goals_{k}", f"xg_{k}"]].rolling(5, min_periods=3).mean().reset_index(level=0, drop=True)
        fig = go.Figure()
        for c, name, clr in ((f"goals_{k}", "Goals", ui.GOALS), (f"xg_{k}", "xG", ui.XG)):
            for j, ss in enumerate(sorted(x.season.unique())):
                i = x.index[x.season == ss]
                fig.add_scatter(x=x.date[i], y=roll[c][i], mode="lines", name=name, legendgroup=name, showlegend=j == 0, line=dict(color=clr, width=2), hovertemplate=name + " %{y:.2f}<extra></extra>")
        ui.plot(ui.fig_style(fig, 300).update_layout(hovermode="x unified").update_yaxes(rangemode="tozero"), f"tr{k}")
src = x.xg_source.value_counts()
st.caption("xG behind this chart: " + ", ".join(f"{v} matches from {k}" if k != "Estimated from shots" else f"{v} matches estimated from shots" for k, v in src.items()) + ".")

st.subheader("Elo rating over time", anchor=False)
i = h.index[h.season.isin(seasons[:5])]
elo = pd.Series(np.where(e.m.home[i] == t, e.X.h_elo[i], e.X.a_elo[i]), index=i)
fig = go.Figure()
for ss in sorted(h.season[i].unique()):
    j = i[h.season[i] == ss]
    fig.add_scatter(x=h.date[j], y=elo[j], mode="lines", line=dict(color=ui.ACCENT, width=2), hovertemplate="%{x|%d %b %Y}: %{y:.0f}<extra></extra>")
fig.add_hline(y=1500, line=dict(color=ui.MUTED, width=1.5, dash="6px,4px"), annotation_text="Long-run average 1500", annotation_font_color=ui.MUTED)
ui.plot(ui.fig_style(fig, 280, legend=False), "elo")
st.caption("Rating before each match. Gaps are the summer break or seasons outside the Premier League.")

p, q = st.columns([1.2, 1], gap="medium")
with p:
    st.subheader("Last ten matches", anchor=False)
    rows = [[f"{r.date:%d %b}", "H" if r.home == t else "A", f'<div class="tm">{ui.crest(r.away if r.home == t else r.home, 18)}{escape(r.away if r.home == t else r.home)}</div>', ui.pills(["W" if r.goals_for > r.goals_against else "D" if r.goals_for == r.goals_against else "L"]),
             f"<b>{r.goals_for:.0f}-{r.goals_against:.0f}</b>", f"{(r.xg_for if r.xg_for == r.xg_for else r.xg_est_for):.1f}-{(r.xg_against if r.xg_against == r.xg_against else r.xg_est_against):.1f}{'*' if r.xg_source == 'Estimated from shots' else ''}"]
            for r in h.tail(10).iloc[::-1].itertuples()]
    ui.html('<div class="card">' + ui.table(rows, [("Date", "t"), ("", "t"), ("Opponent", "t"), ("", "t"), ("Score", ""), ("xG", "")]) + "</div>")
    st.caption(f"{C.display(t)}'s goals first. An asterisk marks xG estimated from shots.")
with q:
    st.subheader("Unavailable or doubtful", anchor=False)
    av = clean.load_availability()
    av = av[av.team == t] if len(av) else av
    if not len(av):
        st.write("No players flagged at the last update.")
    else:
        ui.html('<div class="card">' + ui.table([[escape(str(r.player)), r.status, f'<span style="white-space:normal">{escape(str(r.news))}</span>'] for r in av.itertuples()], [("Player", "t"), ("Status", "t"), ("News", "t")]) + "</div>")
        st.caption("Source: official Fantasy Premier League flags.")
