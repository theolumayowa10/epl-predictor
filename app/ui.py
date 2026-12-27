"""Shared look: colours, cards, crests and chart defaults."""
from __future__ import annotations

import base64
from functools import lru_cache
from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from epl import config as C

BG, CARD, LINE, INK, MUTED = "#0b1220", "#121b2d", "#22304a", "#f2f5fa", "#a3b0c6"
HOME, DRAW, AWAY, ACCENT = "#0aac23", "#5a6780", "#338ced", "#0aac23"
GOALS, XG = "#338ced", "#e76624"
OUT_COL = {"H": HOME, "D": DRAW, "A": AWAY}
FONT = "system-ui,-apple-system,'Segoe UI',sans-serif"

CSS = f"""<style>
.block-container{{padding-top:4.2rem;max-width:1240px}}
h1{{font-size:1.9rem!important;letter-spacing:-.02em;padding-bottom:.1rem!important}} h2{{font-size:1.25rem!important}} h3{{font-size:1.05rem!important}}
.sub{{color:{MUTED};margin:0 0 1rem 0}}
.card{{background:{CARD};border:1px solid {LINE};border-radius:12px;padding:14px 16px;margin-bottom:10px;color:{INK};font-family:{FONT}}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-bottom:10px;font-family:{FONT}}}
.tile{{background:{CARD};border:1px solid {LINE};border-radius:12px;padding:12px 14px;color:{INK}}}
.tile .l{{color:{MUTED};font-size:.8rem}} .tile .v{{font-size:1.55rem;font-weight:650;line-height:1.3}} .tile .d{{color:{MUTED};font-size:.78rem}}
.fx{{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:10px;font-family:{FONT}}}
.fx .card{{margin:0}} .row{{display:flex;align-items:center;gap:8px;justify-content:space-between}}
.tm{{display:flex;align-items:center;gap:8px;font-weight:600;min-width:0}} .meta{{color:{MUTED};font-size:.78rem}}
.bar{{display:flex;gap:2px;margin:8px 0 4px}} .bar div{{height:8px;min-width:2px}} .bar div:first-child{{border-radius:4px 0 0 4px}} .bar div:last-child{{border-radius:0 4px 4px 0}}
.big div{{height:28px;border-radius:4px!important;color:#fff;font-weight:650;font-size:.85rem;display:flex;align-items:center;padding-left:8px;overflow:visible;white-space:nowrap}}
.pct{{display:flex;justify-content:space-between;font-size:.8rem;color:{INK};font-variant-numeric:tabular-nums}}
.dot{{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px}}
.tbl{{width:100%;border-collapse:collapse;font-size:.86rem;font-variant-numeric:tabular-nums}} .tbl th{{color:{MUTED};font-weight:500;text-align:right;padding:6px 7px;border-bottom:1px solid {LINE};white-space:nowrap}}
.tbl td{{text-align:right;padding:6px 7px;border-bottom:1px solid #1a2539;white-space:nowrap}} .tbl .t{{text-align:left}} .tbl tr.hl td{{background:#15301f}} .scroll{{overflow-x:auto}}
.pill{{display:inline-flex;align-items:center;justify-content:center;width:19px;height:19px;border-radius:5px;font-size:.68rem;font-weight:700;color:#fff;margin-left:2px}}
.W{{background:#07801a}} .D{{background:#56627a}} .L{{background:#b52f30}}
.tag{{border:1px solid {LINE};border-radius:999px;padding:1px 9px;font-size:.74rem;color:{INK};white-space:nowrap}}
.hero{{display:grid;grid-template-columns:1fr auto 1fr;align-items:center;gap:12px;text-align:center}} .hero .n{{font-size:1.25rem;font-weight:650;margin-top:6px}} .hero .s{{font-size:2.6rem;font-weight:700;letter-spacing:-.02em;white-space:nowrap}}
.ev{{padding:9px 0;border-bottom:1px solid #1a2539}} .ev:last-child{{border:0}}
@media(max-width:640px){{.hero .n{{font-size:1rem}} .hero .s{{font-size:1.9rem}} .hide{{display:none}} .block-container{{padding-left:.8rem;padding-right:.8rem}}}}
</style>"""


@lru_cache(maxsize=128)
def crest(team: str, size: int = 24) -> str:
    """Local club crest, or a neutral monogram when there is none."""
    f = C.LOGOS / f"{C.short(team)}.png"
    # Navy crests vanish on the dark theme without a light outline.
    glow = ";filter:drop-shadow(0 0 1px #fff) drop-shadow(0 0 1px #fff)" if team == "Tottenham" else ""
    if f.exists():
        return f'<img src="data:image/png;base64,{base64.b64encode(f.read_bytes()).decode()}" alt="" style="height:{size}px;width:{size}px;object-fit:contain;flex:none{glow}">'
    return (f'<span style="display:inline-flex;flex:none;width:{size}px;height:{size}px;border-radius:50%;background:#22304a;color:{INK};align-items:center;'
            f'justify-content:center;font-weight:700;font-size:{max(size * .34, 8):.0f}px">{escape(C.short(team))}</span>')


def html(s: str):
    st.html(s)


def tiles(items: list[tuple]):
    html('<div class="tiles">' + "".join(f'<div class="tile"><div class="l">{escape(l)}</div><div class="v">{escape(str(v))}</div><div class="d">{escape(d)}</div></div>' for l, v, d in items) + "</div>")


def whole_pcts(p) -> list[int]:
    """Round to whole percentages that still add up to 100."""
    x = [100 * float(v) for v in p]
    out = [int(v) for v in x]
    for i in sorted(range(len(x)), key=lambda i: out[i] - x[i])[: 100 - sum(out)]:
        out[i] += 1
    return out


def prob_bar(p, big=False) -> str:
    pc = whole_pcts(p)
    names = ["Home", "Draw", "Away"]
    seg = "".join(f'<div title="{n} {v}%" style="flex:{max(v, 1)} 1 0;background:{c}">{(str(v) + "%") if big and v >= 9 else ""}</div>' for n, v, c in zip(names, pc, (HOME, DRAW, AWAY)))
    if big:
        return f'<div class="bar big">{seg}</div>'
    return f'<div class="bar">{seg}</div><div class="pct"><span>{pc[0]}%</span><span class="meta">Draw {pc[1]}%</span><span>{pc[2]}%</span></div>'


def pills(results: list[str]) -> str:
    return "".join(f'<span class="pill {r}">{r}</span>' for r in results)


def london(ts) -> pd.Timestamp:
    return pd.Timestamp(ts).tz_localize("UTC").tz_convert("Europe/London")


def fig_style(fig: go.Figure, height=320, legend=True, **kw) -> go.Figure:
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(family=FONT, color=INK, size=13), margin=dict(l=8, r=16, t=30 if legend else 10, b=8),
                      hoverlabel=dict(bgcolor="#1b2740", bordercolor=LINE, font_color=INK), showlegend=legend, legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font_color=MUTED),
                      bargap=.35, barcornerradius=4, **kw)
    fig.update_xaxes(gridcolor="#1d2a42", zerolinecolor="#3a4a68", tickfont_color=MUTED, title_font=dict(color=MUTED, size=12), automargin=True, fixedrange=True)
    fig.update_yaxes(gridcolor="#1d2a42", zerolinecolor="#3a4a68", tickfont_color=MUTED, title_font=dict(color=MUTED, size=12), automargin=True, fixedrange=True)
    return fig


def plot(fig, key=None):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=key, theme=None)


def table(rows: list[list], heads: list[tuple[str, str]], highlight=()) -> str:
    """HTML table. heads: (label, css class). Cells must already be safe HTML."""
    th = "".join(f'<th class="{c}">{escape(l)}</th>' for l, c in heads)
    tr = "".join(f'<tr class="{"hl" if i in highlight else ""}">' + "".join(f'<td class="{c}">{v}</td>' for v, (_, c) in zip(r, heads)) + "</tr>" for i, r in enumerate(rows))
    return f'<div class="scroll"><table class="tbl"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def head(title: str, sub: str):
    st.title(title, anchor=False)
    html(f'<p class="sub" style="font-family:{FONT}">{escape(sub)}</p>')
