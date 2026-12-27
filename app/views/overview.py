from html import escape

import pandas as pd
import streamlit as st

from app import data, ui
from epl import config as C, pipeline as P, store

e = data.engine()
rep, dq = data.report()
hold = {r["model"]: r for r in rep["holdout"]}
champ, base = hold[rep["champion_name"]], hold["Always the historical base rate"]

ui.head("Premier League Predictor", f"{C.season_label(e.season)} season. Results through {e.data_through:%d %B %Y}. Forecasts by the {rep['champion_name']} model.")
mk = rep["market"]
ui.tiles([
    ("Results called correctly", f"{champ['accuracy']:.1%}", f"{champ['matches']:,.0f} unseen matches since {rep['holdout_from']}"),
    ("Always picking a home win", f"{base['accuracy']:.1%}", "Same matches, for comparison"),
    ("Log loss", f"{champ['log_loss']:.3f}", f"Lower is better. No-skill forecast: {base['log_loss']:.3f}"),
    ("Bookmaker log loss", f"{mk['market']['log_loss']:.3f}", f"Model on the same {mk['matches']:,} matches: {mk['model']['log_loss']:.3f}"),
])

now = store.now()
rows = data.upcoming()
live, nxt = [r for r in rows if r["kickoff"] <= now], [r for r in rows if r["kickoff"] > now]


def card(r):
    ko = ui.london(r["kickoff"])
    state = '<span class="tag">Awaiting result</span>' if r["kickoff"] <= now else f'<span class="meta">Likeliest score {r["score"][0]}-{r["score"][1]}</span>'
    team = lambda t: f'<div class="tm">{ui.crest(t)}<span>{escape(t)}</span></div>'
    return (f'<div class="card"><div class="row"><span class="meta">{ko:%a %d %b, %H:%M}</span>{state}</div>'
            f'<div class="row" style="margin-top:8px">{team(r["home"])}{team(r["away"])}</div>{ui.prob_bar(r["p"])}</div>')


st.header("Upcoming matches", anchor=False)
st.caption("Home, draw and away probabilities. Times are UK time.")
ui.html('<div class="fx">' + "".join(card(r) for r in nxt[:9]) + "</div>")
if live:
    st.subheader("Kicked off, result not in the data yet", anchor=False)
    ui.html('<div class="fx">' + "".join(card(r) for r in live) + "</div>")

left, right = st.columns([1.35, 1], gap="medium")
with left:
    st.header("League table", anchor=False)
    s = e.state(e.data_through + pd.Timedelta(days=1), e.season)
    t = s.table()
    letters = {3: "W", 1: "D", 0: "L"}
    form = {x: [letters[r["pts"]] for r in s.teams[x].log if r["season"] == e.season][-5:] for x in t.team}
    ui.html(f'<div class="card">' + ui.table(
        [[r.position, f'<div class="tm">{ui.crest(r.team, 20)}{escape(r.team)}</div>', r.played, r.won, r.drawn, r.lost, f"{r.gd:+d}", f"<b>{r.points}</b>", ui.pills(form[r.team])] for r in t.itertuples()],
        [("#", ""), ("Team", "t"), ("P", ""), ("W", "hide"), ("D", "hide"), ("L", "hide"), ("GD", ""), ("Pts", ""), ("Form (latest right)", "hide")]) + "</div>")
with right:
    st.header("Recent results", anchor=False)
    r = e.m[e.m.season == e.season].sort_values(["date", "home"], ascending=[False, True]).head(12)
    bt = data.backtest()
    out = []
    for i, x in r.iterrows():
        mark = "–"
        if i in bt.index and bt.home[i] == x.home and bt.date[i] == x.date:
            mark = f'{"✓" if bt.correct[i] else "✗"} {C.OUTCOME_NAMES[bt.pick[i]].replace(" win", "")} {bt.confidence[i]:.0%}'
        out.append([f"{x.date:%d %b}", f'<div class="tm">{ui.crest(x.home, 18)}{C.short(x.home)}</div>', f"<b>{x.home_goals:.0f}-{x.away_goals:.0f}</b>",
                    f'<div class="tm">{ui.crest(x.away, 18)}{C.short(x.away)}</div>', mark])
    ui.html('<div class="card">' + ui.table(out, [("Date", "t"), ("Home", "t"), ("", ""), ("Away", "t"), ("Model's pick", "t")]) + "</div>")
    st.caption("Model picks come from the backtest: each was made with training data that ended before the match.")

with st.expander("Full fixture list"):
    f = e.fixtures.copy()
    f["Kick-off (UK)"] = f.kickoff.map(lambda x: ui.london(x).strftime("%a %d %b %Y, %H:%M"))
    st.dataframe(pd.DataFrame({"Kick-off (UK)": f["Kick-off (UK)"], "Gameweek": f.gameweek.astype("Int64"), "Home": f.home.map(C.display), "Away": f.away.map(C.display)}), hide_index=True, width="stretch")

with st.expander("Data freshness and update"):
    st.write(f"Built {pd.Timestamp(dq['built_at']):%d %b %Y, %H:%M} UTC from {dq['matches']:,} matches. An update downloads the latest results and xG, refits the models and settles stored predictions. It takes about a minute.")
    if st.button("Update data now", icon=":material/refresh:"):
        try:
            with st.spinner("Downloading results and refitting the models"):
                r = P.refresh()
            st.success(f"Updated. Results now run through {r['last_date']}.")
            st.rerun()
        except Exception as ex:
            st.error(f"The update failed and the previous data is still in use. Reason: {ex}")
