import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import data, ui
from epl import models as M

rep, dq = data.report()
hold, dev = pd.DataFrame(rep["holdout"]), pd.DataFrame(rep["dev"])
champ = rep["champion_name"]
ch, base = hold.set_index("model").loc[champ], hold.set_index("model").loc["Always the historical base rate"]
ui.head("Model Performance", f"Every number here is out of sample. Models were chosen on 2012-13 to 2018-19 and tested on {rep['holdout_from']} onward ({ch.matches:,.0f} matches).")
mk = rep["market"]
ui.tiles([("Selected model", champ, "Lowest log loss in the development seasons"), ("Accuracy", f"{ch.accuracy:.1%}", f"Always home win: {base.accuracy:.1%}"),
          ("Log loss", f"{ch.log_loss:.3f}", f"No-skill forecast: {base.log_loss:.3f}"), ("Brier score", f"{ch.brier:.3f}", f"No-skill forecast: {base.brier:.3f}"),
          ("Calibration error", f"{ch.ece:.1%}", "Average gap between forecast and reality")])

st.header("Model comparison", anchor=False)
which = st.segmented_control("Seasons", [f"Hold-out ({rep['holdout_from']} onward)", "Development (2012-13 to 2018-19)"], default=f"Hold-out ({rep['holdout_from']} onward)", label_visibility="collapsed")
d = (dev if which and which.startswith("Dev") else hold).sort_values("log_loss").reset_index(drop=True)
ui.html('<div class="card">' + ui.table([[r.model, f"{r.log_loss:.4f}", f"{r.brier:.4f}", f"{r.rps:.4f}", f"{r.ece:.1%}", f"{r.accuracy:.1%}", f"{r.precision:.3f}", f"{r.recall:.3f}", f"{r.f1:.3f}"] for r in d.itertuples()],
                                        [("Model", "t"), ("Log loss", ""), ("Brier", ""), ("RPS", ""), ("Calib. error", ""), ("Accuracy", ""), ("Precision", ""), ("Recall", ""), ("F1", "")], highlight=list(d.index[d.model == champ])) + "</div>")
st.caption("Lower is better for the first four columns. Precision, recall and F1 are averages over home win, draw and away win. They are low because the models rarely or never make a draw the single likeliest result.")
v = rep["champion_vs"]
clear = [k for k, x in v.items() if x["high"] < 0 and k != "Always the historical base rate"]
close = [k for k, x in v.items() if x["low"] <= 0 <= x["high"]]
st.write(f"On the hold-out seasons {champ} has a clearly lower log loss than {', '.join(clear) or 'none of the others'}." + (f" Its gap to the {' and '.join(close)} is within random variation." if close else ""))

a, b = st.columns(2, gap="medium")
keys = [*M.BASE, "ensemble"]
with a:
    st.header("Calibration", anchor=False)
    k = st.selectbox("Model", keys, index=keys.index(rep["champion"]), format_func=data.model_name, key="cal")
    c = pd.DataFrame(rep["calibration"][k])
    c = c[c.n >= 20]
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration", line=dict(color=ui.MUTED, width=1.5, dash="6px,4px"), hoverinfo="skip")
    fig.add_scatter(x=c.forecast, y=c.observed, mode="lines+markers", name=data.model_name(k), line=dict(color=ui.ACCENT, width=2), marker=dict(size=9, line=dict(color=ui.CARD, width=2)),
                    error_y=dict(array=1.96 * c.se, color="#5b6b88", thickness=1.2, width=3), customdata=c.n, hovertemplate="Forecast %{x:.0%}<br>Happened %{y:.0%}<br>%{customdata:,} forecasts<extra></extra>")
    ui.plot(ui.fig_style(fig, 380).update_xaxes(title="Forecast probability", tickformat=".0%", range=[0, 1]).update_yaxes(title="How often it happened", tickformat=".0%", range=[0, 1]), "calib")
    st.caption("Points on the dashed line mean a 60% forecast came true 60% of the time. Bars are 95% intervals.")
with b:
    st.header("Confusion matrix", anchor=False)
    k2 = st.selectbox("Model", keys, index=keys.index(rep["champion"]), format_func=data.model_name, key="cm")
    cm = rep["confusion"][k2]
    n = ["Home win", "Draw", "Away win"]
    tot = [max(sum(r), 1) for r in cm]
    z = [[cm[i][j] / tot[i] for j in range(3)] for i in range(3)]
    fig = go.Figure(go.Heatmap(z=z, x=n, y=n, colorscale=[[0, "#14233b"], [.5, "#1b64be"], [1, "#9dc8f7"]], zmin=0, zmax=1, showscale=False, xgap=2, ygap=2, hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{z:.0%} of actual<extra></extra>"))
    for i in range(3):
        for j in range(3):
            fig.add_annotation(x=n[j], y=n[i], text=f"<b>{cm[i][j]:,}</b><br>{z[i][j]:.0%}", showarrow=False, font=dict(color="#0b0b0b" if z[i][j] > .75 else "#fff"))
    ui.plot(ui.fig_style(fig, 380, legend=False).update_xaxes(title="Predicted", showgrid=False).update_yaxes(title="Actual", autorange="reversed", showgrid=False), "conf")
    st.caption("Percentages are shares of each actual result.")

st.header("Season by season", anchor=False)
s = pd.DataFrame(rep["seasons"])
s["season"] = s.season.str[2:].str.replace("-", "/")
a, b = st.columns(2, gap="medium")
with a:
    fig = go.Figure()
    fig.add_scatter(x=s.season, y=s.base_log_loss, mode="lines+markers", name="No-skill forecast", line=dict(color=ui.MUTED, width=2), marker_size=8, hovertemplate="%{y:.3f}<extra>No-skill forecast</extra>")
    fig.add_scatter(x=s.season, y=s.log_loss, mode="lines+markers", name=champ, line=dict(color=ui.ACCENT, width=2), marker_size=8, hovertemplate="%{y:.3f}<extra>" + champ + "</extra>")
    st.subheader("Log loss (lower is better)", anchor=False)
    ui.plot(ui.fig_style(fig, 320).update_layout(hovermode="x unified"), "sll")
with b:
    st.subheader("Accuracy", anchor=False)
    fig = go.Figure(go.Bar(x=s.season, y=s.accuracy, marker_color=ui.ACCENT, customdata=s.matches, hovertemplate="%{x}: %{y:.1%} of %{customdata} matches<extra></extra>"))
    ui.plot(ui.fig_style(fig, 320, legend=False).update_yaxes(tickformat=".0%", rangemode="tozero"), "sac")
st.caption(f"Season {s.season.iloc[-1]} is in progress ({s.matches.iloc[-1]} matches).")

st.header("Where the model is more and less reliable", anchor=False)
g = pd.DataFrame(rep["segments"])
grp = st.selectbox("Group matches by", list(dict.fromkeys(g.group)))
x = g[g.group == grp]
ui.html('<div class="card">' + ui.table([[r.segment, f"{r.matches:,}", f"{r.accuracy:.1%}", f"{r.log_loss:.3f}", f"{r.base_log_loss:.3f}", f"{1 - r.log_loss / r.base_log_loss:.1%}"] for r in x.itertuples()],
                                        [("Matches", "t"), ("Count", ""), ("Accuracy", ""), ("Log loss", ""), ("No-skill log loss", ""), ("Improvement", "")]) + "</div>")

st.header("Goal markets", anchor=False)
gm = pd.DataFrame(rep["goals"])
ui.html('<div class="card">' + ui.table([[r.market, f"{r.base_rate:.1%}", f"{r.accuracy:.1%}", f"{max(r.base_rate, 1 - r.base_rate):.1%}", f"{r.log_loss:.4f}", f"{r.base_log_loss:.4f}"] for r in gm.itertuples()],
                                        [("Market", "t"), ("How often it happens", ""), ("Model accuracy", ""), ("Always the commoner answer", ""), ("Log loss", ""), ("No-skill log loss", "")]) + "</div>")
ht, ex = rep["extra"]["half_time"], rep["extra"]
st.caption(f"Half-time result: {ht['accuracy']:.1%} accuracy, log loss {ht['log_loss']:.3f} against {ht['base_log_loss']:.3f} with no skill. Exact score: right {ex['exact_score_hit_rate']:.1%} of the time; always guessing 1-1 gives {ex['always_1_1_hit_rate']:.1%}. "
           "Over 2.5 and both teams to score are close to coin flips, and the model adds little there. The no-skill log losses here use the hold-out average itself, which slightly flatters them.")

st.header("Against the bookmaker", anchor=False)
gap = mk["gap"]
st.write(f"Bet365's pre-match prices, with the margin removed, scored a log loss of {mk['market']['log_loss']:.4f} on {mk['matches']:,} hold-out matches. {champ} scored {mk['model']['log_loss']:.4f}. "
         + ("The bookmaker was more accurate, and the gap is larger than chance would explain." if gap["low"] > 0 else "The gap is within random variation." if gap["high"] > 0 else "The model was more accurate."))
sim = mk["simulations"]
ui.html('<div class="card">' + ui.table([[f"Over {float(k):.0%}", f"{x['bets']:,}", f"{x['avg_odds']:.2f}", f"{x['win_rate']:.1%}", f"{x['profit_units']:+.1f}", f"{x['roi']:+.1%}", f"{x['roi_low']:+.1%} to {x['roi_high']:+.1%}"] for k, x in sim.items()],
                                        [("Model's edge", "t"), ("Bets", ""), ("Average odds", ""), ("Won", ""), ("Profit (units)", ""), ("Return per bet", ""), ("95% interval", "")]) + "</div>")
if all(x["roi_low"] < 0 for x in sim.values()):
    st.warning("Simulated one-unit bets at historical odds. Every interval includes a loss, so this backtest gives no evidence that betting on the model makes money. Do not stake money you cannot lose.", icon=":material/warning:")
st.caption(f"The average bookmaker margin was {mk['margin']:.1%}. Backing every favourite returned {mk['favourite_roi']:+.1%} per bet. Odds are a benchmark only and never enter the models.")

with st.expander("How the backtest avoids leakage"):
    st.markdown("""- Each season is split into two blocks, one from August and one from 1 January. The models are refitted before each block on earlier matches only.
- Every feature is calculated from matches on earlier days. Matches on the same day never inform each other.
- Settings and the selected model were chosen on 2012-13 to 2018-19. The later seasons were used only for testing.
- Ensemble weights for a season come from out-of-sample forecasts of earlier seasons.
- Automated tests change future results and confirm that earlier features stay the same.""")
with st.expander("Data quality"):
    x = dq.get("score_cross_check", {})
    st.write(f"{dq['matches']:,} matches from {dq['first_date']} to {dq['last_date']}. Two sources were compared on {x.get('matches_compared', 0)} scores; {x.get('disagreements', 0)} differed because one source had stored the match while it was still being played. "
             f"The verified full-time score is used, and {dq.get('xg_rows_rejected', 0)} incomplete xG rows were replaced with shot-based estimates. {dq['half_time_missing']} recent matches have no half-time score yet.")
    cov = pd.DataFrame(dq["xg_coverage"]).T.fillna(0).astype(int)
    cov.index.name = "Season"
    st.dataframe(cov.iloc[::-1], width="stretch")
    st.caption("Number of matches by xG source. \"Estimated from shots\" is a regression on shots and corners fitted on earlier seasons. It is not measured xG.")
