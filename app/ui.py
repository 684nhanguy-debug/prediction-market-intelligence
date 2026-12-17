"""Visual layer for the dashboard: theme CSS and HTML card builders.

Design: dark, restrained "glass" cards (soft translucent fill, hairline border, large radius),
one accent color per role, big tabular numbers for the headline figure on each card.
Colors come from the dark-mode steps of the validated categorical palette:
    mine  = blue   #338ced      market = orange #e76624      stats-only = aqua #00a888
"""
from __future__ import annotations

import html
import re

import pandas as pd

MINE, MARKET, STATS = "#338ced", "#e76624", "#00a888"
GOOD, BAD, MUTED = "#0aac23", "#eb6263", "#8b93a1"

# Primary team colors, used only as a thin accent on each team chip.
TEAM_COLORS = {
    "nba": {"ATL": "#E03A3E", "BOS": "#007A33", "BKN": "#777D84", "CHA": "#1D1160", "CHI": "#CE1141",
            "CLE": "#860038", "DAL": "#00538C", "DEN": "#FEC524", "DET": "#C8102E", "GS": "#1D428A",
            "HOU": "#CE1141", "IND": "#FDBB30", "LAC": "#C8102E", "LAL": "#552583", "MEM": "#5D76A9",
            "MIA": "#98002E", "MIL": "#00471B", "MIN": "#236192", "NO": "#85714D", "NY": "#F58426",
            "OKC": "#007AC1", "ORL": "#0077C0", "PHI": "#006BB6", "PHX": "#E56020", "POR": "#E03A3E",
            "SAC": "#5A2D81", "SA": "#C4CED4", "TOR": "#CE1141", "UTAH": "#753BBD", "WSH": "#E31837"},
    "nfl": {"ARI": "#97233F", "ATL": "#A71930", "BAL": "#241773", "BUF": "#00338D", "CAR": "#0085CA",
            "CHI": "#C83803", "CIN": "#FB4F14", "CLE": "#FF3C00", "DAL": "#003594", "DEN": "#FB4F14",
            "DET": "#0076B6", "GB": "#203731", "HOU": "#A71930", "IND": "#002C5F", "JAX": "#006778",
            "KC": "#E31837", "LAC": "#0080C6", "LAR": "#003594", "LV": "#A5ACAF", "MIA": "#008E97",
            "MIN": "#4F2683", "NE": "#C60C30", "NO": "#D3BC8D", "NYG": "#0B2265", "NYJ": "#125740",
            "PHI": "#004C54", "PIT": "#FFB612", "SEA": "#69BE28", "SF": "#AA0000", "TB": "#D50A0A",
            "TEN": "#4B92DB", "WSH": "#5A1414"},
}

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
.stApp {
  background:
    radial-gradient(900px 500px at 8% -8%, rgba(51,140,237,0.16), transparent 60%),
    radial-gradient(800px 480px at 100% 0%, rgba(231,102,36,0.10), transparent 60%),
    #090b0f;
}
.stApp, .stApp p, .stApp li, .stApp label, .stMarkdown, .stApp h1, .stApp h2, .stApp h3, .pmi {
  font-family: 'Inter', system-ui, -apple-system, sans-serif;
}
.block-container { padding-top: 2.2rem; max-width: 1320px; }
.stApp h1, .stApp h2, .stApp h3 { letter-spacing: -0.02em; }
[data-testid="stTabs"] [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid rgba(255,255,255,0.08); }
[data-testid="stTabs"] [data-baseweb="tab"] {
  height: 40px; padding: 0 16px; border-radius: 12px 12px 0 0; color: #9aa3b2; font-weight: 500;
}
[data-testid="stTabs"] [aria-selected="true"] { color: #f2f4f7; }
[data-testid="stExpander"] details, [data-testid="stDataFrame"] {
  border-radius: 16px; border: 1px solid rgba(255,255,255,0.08);
}
[data-testid="stMetric"] {
  background: linear-gradient(160deg, rgba(255,255,255,0.06), rgba(255,255,255,0.015));
  border: 1px solid rgba(255,255,255,0.09); border-radius: 18px; padding: 14px 16px;
}

/* ---------- cards ---------- */
.pmi { color: #e9ecf1; }
.pmi-hero { display:flex; align-items:flex-end; justify-content:space-between; gap:24px; margin: 4px 0 18px; }
.pmi-hero h1 { font-size: 30px; font-weight: 700; margin: 0; color:#f4f6f9; letter-spacing:-0.025em; }
.pmi-hero p { margin: 6px 0 0; color: #9aa3b2; font-size: 14px; }
.pmi-badge { font-size: 12px; color:#c9d1dc; padding: 6px 12px; border-radius: 999px;
  border: 1px solid rgba(255,255,255,0.12); background: rgba(255,255,255,0.04); white-space: nowrap; }
.pmi-badge .dot { display:inline-block; width:7px; height:7px; border-radius:50%; background:#0aac23;
  margin-right:7px; box-shadow: 0 0 10px #0aac23; }

.pmi-grid { display:grid; grid-template-columns: repeat(auto-fill, minmax(270px, 1fr)); gap: 14px; }
.pmi-kpis { display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 14px; margin-bottom: 8px; }
@media (max-width: 900px) { .pmi-kpis { grid-template-columns: repeat(2, minmax(0,1fr)); } }
.pmi-card {
  position: relative; overflow: hidden;
  background: linear-gradient(160deg, rgba(255,255,255,0.065), rgba(255,255,255,0.018));
  border: 1px solid rgba(255,255,255,0.09); border-radius: 22px; padding: 16px 18px;
  box-shadow: 0 10px 30px rgba(0,0,0,0.28), inset 0 1px 0 rgba(255,255,255,0.05);
  transition: transform .15s ease, border-color .15s ease;
}
.pmi-card:hover { transform: translateY(-2px); border-color: rgba(255,255,255,0.18); }
.pmi-card.accent::before { content:""; position:absolute; inset:0; pointer-events:none;
  background: radial-gradient(420px 180px at 0% 0%, var(--acc, rgba(51,140,237,0.30)), transparent 70%); }
.pmi-eyebrow { font-size: 11px; letter-spacing: .08em; text-transform: uppercase; color: #8b93a1; font-weight: 600; }
.pmi-title { font-size: 15px; font-weight: 600; color: #f1f3f6; margin-top: 4px; line-height: 1.3; }
.pmi-big { font-size: 40px; font-weight: 700; letter-spacing: -0.03em; color: #f6f8fa;
  font-variant-numeric: tabular-nums; line-height: 1.05; margin: 10px 0 2px; }
.pmi-sub { font-size: 12.5px; color: #9aa3b2; }
.pmi-row { display:flex; align-items:center; justify-content:space-between; gap:10px; }
.pmi-pill { font-size: 11.5px; font-weight: 600; padding: 4px 9px; border-radius: 999px;
  border: 1px solid rgba(255,255,255,0.12); color: #dfe4ea; background: rgba(255,255,255,0.05);
  font-variant-numeric: tabular-nums; white-space: nowrap; }
.pmi-pill.pos { color: #b9f3c3; border-color: rgba(10,172,35,0.45); background: rgba(10,172,35,0.12); }
.pmi-pill.neg { color: #ffc9c9; border-color: rgba(235,98,99,0.45); background: rgba(235,98,99,0.12); }
.pmi-team { display:flex; align-items:center; gap:10px; padding: 8px 10px; border-radius: 14px;
  background: rgba(255,255,255,0.035); border: 1px solid rgba(255,255,255,0.07); margin-top: 8px; }
.pmi-chip { width: 34px; height: 34px; border-radius: 11px; display:flex; align-items:center; justify-content:center;
  font-size: 11px; font-weight: 700; color: #fff; letter-spacing: .02em; flex: none;
  box-shadow: inset 0 0 0 1px rgba(255,255,255,0.18); }
.pmi-team .name { font-size: 13.5px; font-weight: 600; color:#eef1f5; }
.pmi-team .meta { font-size: 11.5px; color:#8b93a1; }
.pmi-team .pct { margin-left:auto; font-weight: 700; font-variant-numeric: tabular-nums; color:#f2f4f7; }
.pmi-bars { margin-top: 12px; display:grid; gap: 7px; }
.pmi-bar { display:grid; grid-template-columns: 52px 1fr 42px; align-items:center; gap: 8px; font-size: 12px; color:#aab2bf; }
.pmi-track { height: 6px; border-radius: 999px; background: rgba(255,255,255,0.08); overflow:hidden; }
.pmi-fill { height: 100%; border-radius: 999px; }
.pmi-bar b { color:#eef1f5; font-weight:600; text-align:right; font-variant-numeric: tabular-nums; }
.pmi-foot { margin-top: 12px; padding-top: 10px; border-top: 1px solid rgba(255,255,255,0.07);
  display:flex; flex-wrap:wrap; gap:6px; }
.pmi-tag { font-size: 11px; color:#b8c0cc; padding: 3px 8px; border-radius: 8px; background: rgba(255,255,255,0.05); }
.pmi-ladder { margin-top: 12px; display:grid; gap: 8px; }
.pmi-step { display:grid; grid-template-columns: 88px 1fr 74px; align-items:center; gap: 10px; font-size: 12px; }
.pmi-step .lbl { color:#dfe4ea; font-weight:500; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.pmi-step .nums { text-align:right; color:#aab2bf; font-variant-numeric: tabular-nums; }
.pmi-step .nums b { color:#eef1f5; }
.pmi-dual { position:relative; height: 6px; border-radius:999px; background: rgba(255,255,255,0.08); }
.pmi-dual .m { position:absolute; left:0; top:0; bottom:0; border-radius:999px; background:#e76624; opacity:.85; }
.pmi-dual .y { position:absolute; top:-3px; width:3px; height:12px; border-radius:2px; background:#338ced;
  box-shadow: 0 0 0 2px #0d1016; }
.pmi-legend { display:flex; gap:16px; font-size:12px; color:#9aa3b2; margin: 2px 0 12px; }
.pmi-legend i { display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:6px; vertical-align:-1px; }
.pmi-empty { color:#8b93a1; font-size: 13px; padding: 18px; border: 1px dashed rgba(255,255,255,0.12); border-radius: 18px; }
.pmi-section { font-size: 13px; font-weight: 600; color:#c9d1dc; margin: 22px 0 10px; letter-spacing: .01em; }
"""


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def pct(p: float, digits: int = 0) -> str:
    return "–" if p is None or pd.isna(p) else f"{p * 100:.{digits}f}%"


def edge_pill(edge: float, threshold: float) -> str:
    if edge is None or pd.isna(edge):
        return ""
    cls = ("pos" if edge > 0 else "neg") if abs(edge) > threshold else ""
    label = f"{edge * 100:+.1f} pts" if abs(edge) >= 0.001 else "at market"
    return f'<span class="pmi-pill {cls}">{label}</span>'


def hero(title: str, subtitle: str, status: str) -> str:
    return (f'<div class="pmi pmi-hero"><div><h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>'
            f'<span class="pmi-badge"><span class="dot"></span>{esc(status)}</span></div>')


def kpi(label: str, value: str, sub: str = "", accent: str | None = None) -> str:
    acc = f' accent" style="--acc:{accent}' if accent else ""
    return (f'<div class="pmi-card{acc}"><div class="pmi-eyebrow">{esc(label)}</div>'
            f'<div class="pmi-big">{esc(value)}</div><div class="pmi-sub">{esc(sub)}</div></div>')


def kpi_row(items: list[str]) -> str:
    return f'<div class="pmi pmi-kpis">{"".join(items)}</div>'


def grid(cards: list[str], empty: str = "Nothing to show right now.") -> str:
    if not cards:
        return f'<div class="pmi pmi-empty">{esc(empty)}</div>'
    return f'<div class="pmi pmi-grid">{"".join(cards)}</div>'


def legend() -> str:
    return (f'<div class="pmi pmi-legend"><span><i style="background:{MINE}"></i>My probability</span>'
            f'<span><i style="background:{MARKET}"></i>Market price</span></div>')


def _bar(label: str, p: float, color: str) -> str:
    w = 0 if p is None or pd.isna(p) else max(0.0, min(1.0, p)) * 100
    return (f'<div class="pmi-bar"><span>{esc(label)}</span><div class="pmi-track">'
            f'<div class="pmi-fill" style="width:{w:.1f}%;background:{color}"></div></div><b>{pct(p)}</b></div>')


def _chip(league: str, abbr: str) -> str:
    color = TEAM_COLORS.get(league, {}).get(abbr, "#3a4150")
    return f'<div class="pmi-chip" style="background:{color}">{esc(abbr)}</div>'


def sports_card(r: dict, threshold: float) -> str:
    """r: league, start (Timestamp), home/away abbr + names, model_prob/market_prob (home wins),
    edge, factors (list), home_ctx/away_ctx dicts."""
    lg = r["league"].lower()
    flagged = abs(r["edge"]) > threshold
    acc = TEAM_COLORS.get(lg, {}).get(r["home"] if r["edge"] > 0 else r["away"], "#338ced")
    cls = f' accent" style="--acc:{acc}55' if flagged else ""
    when = r["start"].tz_convert("America/New_York").strftime("%a %b %-d · %-I:%M %p ET")

    def team(abbr, name, p, ctx, where):
        inj = ctx.get("injuries_out", 0) if ctx else 0
        meta = f"{where}" + (f" · {inj} out" if inj else "")
        return (f'<div class="pmi-team">{_chip(lg, abbr)}<div><div class="name">{esc(name)}</div>'
                f'<div class="meta">{esc(meta)}</div></div><div class="pct">{pct(p)}</div></div>')

    tags = "".join(f'<span class="pmi-tag">{"▲" if f["impact"] > 0 else "▼"} {esc(f["factor"])}</span>'
                   for f in r["factors"][:2])
    return (f'<div class="pmi-card{cls}"><div class="pmi-row"><span class="pmi-eyebrow">{esc(lg.upper())} · {esc(when)}</span>'
            f'{edge_pill(r["edge"], threshold)}</div>'
            f'{team(r["away"], r["away_name"], 1 - r["model_prob"], r.get("away_ctx"), "Away")}'
            f'{team(r["home"], r["home_name"], r["model_prob"], r.get("home_ctx"), "Home")}'
            f'<div class="pmi-bars">{_bar("Mine", r["model_prob"], MINE)}{_bar("Market", r["market_prob"], MARKET)}'
            f'<div class="pmi-sub" style="margin-top:2px">Home win probability</div></div>'
            f'<div class="pmi-foot">{tags}</div></div>')


def _fmt_value(kind_label: str, v: float) -> str:
    if v is None or pd.isna(v):
        return "–"
    if "°F" in kind_label:
        return f"{v:.0f}°"
    if "payroll" in kind_label.lower():
        return f"{v / 1000:+,.0f}K"
    if "approval" in kind_label.lower():
        return f"{v:.1f}"
    return f"{v:.2f}%" if abs(v) < 1.5 else f"{v:.1f}%"


def _short_label(sub_title: str) -> str:
    s = sub_title or ""
    s = s.replace(" or above", "+").replace(" or below", "−").replace("Above ", "> ").replace("Below ", "< ")
    return re.sub(r"\s+to\s+", "–", s)


def threshold_card(event: dict, threshold: float) -> str:
    """event: label, date_label, mu, sigma, extra (str), rows: list of dicts (label, mine, market, edge)."""
    best = max((abs(x["edge"]) for x in event["rows"]), default=0)
    cls = ' accent" style="--acc:rgba(51,140,237,0.28)' if best > threshold else ""
    steps = []
    for x in event["rows"]:
        m = max(0.0, min(1.0, x["market"])) * 100
        y = max(0.0, min(1.0, x["mine"])) * 100
        steps.append(f'<div class="pmi-step"><span class="lbl">{esc(_short_label(x["label"]))}</span>'
                     f'<div class="pmi-dual"><div class="m" style="width:{m:.1f}%"></div>'
                     f'<div class="y" style="left:calc({y:.1f}% - 1.5px)"></div></div>'
                     f'<span class="nums"><b>{pct(x["mine"])}</b> / {pct(x["market"])}</span></div>')
    sigma = _fmt_value(event["label"], event["sigma"]).lstrip("+")
    return (f'<div class="pmi-card{cls}"><div class="pmi-row"><span class="pmi-eyebrow">{esc(event["date_label"])}</span>'
            f'{edge_pill(max((x["edge"] for x in event["rows"]), key=abs, default=float("nan")), threshold)}</div>'
            f'<div class="pmi-title">{esc(event["label"])}</div>'
            f'<div class="pmi-big">{esc(_fmt_value(event["label"], event["mu"]))}</div>'
            f'<div class="pmi-sub">forecast ± {esc(sigma)}{(" · " + esc(event["extra"])) if event.get("extra") else ""}</div>'
            f'<div class="pmi-ladder">{"".join(steps)}</div>'
            f'<div class="pmi-foot"><span class="pmi-tag">bar = market · tick = mine</span></div></div>')


def position_card(r: dict) -> str:
    side_cls = "pos" if r["side"] == "yes" else "neg"
    return (f'<div class="pmi-card"><div class="pmi-row"><span class="pmi-eyebrow">{esc(r["category"])}</span>'
            f'<span class="pmi-pill {side_cls}">BUY {esc(r["side"].upper())} @ {r["price"] * 100:.0f}¢</span></div>'
            f'<div class="pmi-title">{esc(r["title"])}</div>'
            f'<div class="pmi-row" style="margin-top:12px"><div><div class="pmi-eyebrow">Stake</div>'
            f'<div class="pmi-title">${r["cost"]:,.0f}</div></div><div><div class="pmi-eyebrow">Contracts</div>'
            f'<div class="pmi-title">{int(r["contracts"]):,}</div></div><div><div class="pmi-eyebrow">Edge</div>'
            f'<div class="pmi-title">{r["edge"] * 100:+.1f} pts</div></div></div></div>')


def strategy_card(name: str, blurb: str, stats: dict, color: str) -> str:
    """stats: total_return, trades, win_rate, sharpe, max_drawdown, roi_low, roi_high, verdict (0/1/2)."""
    v = stats.get("verdict")
    vtxt, vcls = {2: ("Real edge", "pos"), 1: ("Inconclusive", ""), 0: ("No edge", "neg")}.get(v, ("No trades", ""))
    tr = stats.get("total_return")
    big = "–" if tr is None or pd.isna(tr) else f"{tr * 100:+.1f}%"

    def stat(label, val):
        return f'<div><div class="pmi-eyebrow">{esc(label)}</div><div class="pmi-title">{esc(val)}</div></div>'

    def fmt(x, f):
        return "–" if x is None or pd.isna(x) else f.format(x)

    rng = ("–" if pd.isna(stats.get("roi_low", float("nan")))
           else f"{stats['roi_low'] * 100:+.1f}% to {stats['roi_high'] * 100:+.1f}%")
    return (f'<div class="pmi-card accent" style="--acc:{color}40"><div class="pmi-row">'
            f'<span class="pmi-eyebrow">{esc(name)}</span><span class="pmi-pill {vcls}">{vtxt}</span></div>'
            f'<div class="pmi-big">{big}</div><div class="pmi-sub">{esc(blurb)}</div>'
            f'<div class="pmi-row" style="margin-top:14px">{stat("Trades", fmt(stats.get("trades"), "{:,.0f}"))}'
            f'{stat("Win rate", fmt(stats.get("win_rate"), "{:.0%}"))}{stat("Sharpe", fmt(stats.get("sharpe"), "{:.2f}"))}'
            f'{stat("Max DD", fmt(stats.get("max_drawdown"), "{:.1%}"))}</div>'
            f'<div class="pmi-foot"><span class="pmi-tag">ROI per $ · 95% range {esc(rng)}</span></div></div>')
