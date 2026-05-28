"""
app_capstone.py
===============
QuantCore — APEX CONVERGENCE
Proyecto de Fin de Semestre: Sistema Algorítmico de Trading Cuantitativo

Integra Semanas 1–13 del curso en un pipeline unificado.
Ejecutar:  streamlit run app_capstone.py
"""

import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timezone

from apex_pipeline import ApexPipeline
from apex_indicators import FIBO_LABELS, FIBO_LEVELS

# ══════════════════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════════════════
st.set_page_config(
    page_title="Apex Convergence — Capstone",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════
#  CSS — Estética "Bloomberg Terminal meets Bauhaus"
#  Tipografía: DM Mono + Syne  |  Paleta: negro + ámbar
# ══════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:ital,wght@0,300;0,400;0,500;1,300&family=Syne:wght@400;600;700;800&display=swap');

/* ─── Reset & Base ─────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; }
html, body, [class*="css"] {
    font-family: 'DM Mono', monospace;
    background: #07090e;
    color: #9aadbe;
}

/* ─── Sidebar ──────────────────────────────────── */
[data-testid="stSidebar"] {
    background: #04060a;
    border-right: 1px solid #0f1a26;
}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #2a4a62 !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.66rem !important;
    text-transform: uppercase;
    letter-spacing: 0.15em;
}
[data-testid="stSidebar"] .stButton > button {
    background: #0a1520 !important;
    border: 1px solid #f0a500 !important;
    color: #f0a500 !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.1em;
    border-radius: 2px !important;
    padding: 8px !important;
    transition: all 0.15s;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: #f0a500 !important;
    color: #07090e !important;
}

/* ─── Inputs ───────────────────────────────────── */
input, .stSelectbox > div > div, .stTextInput > div > div > input {
    background: #04060a !important;
    border: 1px solid #0f1a26 !important;
    color: #c8dae8 !important;
    font-family: 'DM Mono', monospace !important;
    border-radius: 2px !important;
}
input:focus { border-color: #f0a500 !important; }

/* ─── Metric cards ─────────────────────────────── */
[data-testid="stMetric"] {
    background: #04060a;
    border: 1px solid #0f1a26;
    border-top: 2px solid #f0a500;
    border-radius: 0;
    padding: 14px 18px !important;
    position: relative;
}
[data-testid="stMetricLabel"] {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.58rem !important;
    color: #2a4a62 !important;
    text-transform: uppercase;
    letter-spacing: 0.18em;
}
[data-testid="stMetricValue"] {
    font-family: 'Syne', sans-serif !important;
    font-size: 1.5rem !important;
    font-weight: 700 !important;
    color: #e8f4ff !important;
}
[data-testid="stMetricDelta"] {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.68rem !important;
}

/* ─── Tabs ─────────────────────────────────────── */
[data-testid="stTabs"] [role="tab"] {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.68rem !important;
    color: #2a4a62 !important;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    padding: 10px 20px !important;
    border-radius: 0 !important;
}
[data-testid="stTabs"] [aria-selected="true"] {
    color: #f0a500 !important;
    border-bottom: 2px solid #f0a500 !important;
    background: transparent !important;
}
[data-testid="stTabs"] { border-bottom: 1px solid #0f1a26; }

/* ─── Section headings ─────────────────────────── */
.apex-section {
    font-family: 'DM Mono', monospace;
    font-size: 0.55rem;
    color: #1a3a52;
    text-transform: uppercase;
    letter-spacing: 0.25em;
    border-bottom: 1px solid #0a1520;
    padding-bottom: 6px;
    margin-bottom: 12px;
}

/* ─── Week badges ──────────────────────────────── */
.week-badge {
    display: inline-block;
    padding: 2px 8px;
    border: 1px solid #1a3a52;
    border-radius: 2px;
    font-family: 'DM Mono', monospace;
    font-size: 0.58rem;
    color: #1a3a52;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-right: 4px;
}
.week-badge-active {
    border-color: #f0a500;
    color: #f0a500;
    background: rgba(240,165,0,0.06);
}

/* ─── Signal badges ────────────────────────────── */
.apex-buy  { font-family:'DM Mono',monospace;display:inline-block;padding:4px 14px;border:1px solid #00e676;color:#00e676;background:rgba(0,230,118,0.06);font-size:0.8rem;letter-spacing:0.12em; }
.apex-sell { font-family:'DM Mono',monospace;display:inline-block;padding:4px 14px;border:1px solid #ff4060;color:#ff4060;background:rgba(255,64,96,0.06);font-size:0.8rem;letter-spacing:0.12em; }
.apex-hold { font-family:'DM Mono',monospace;display:inline-block;padding:4px 14px;border:1px solid #f0a500;color:#f0a500;background:rgba(240,165,0,0.06);font-size:0.8rem;letter-spacing:0.12em; }

/* ─── Filter status row ────────────────────────── */
.filter-row {
    display: flex; gap: 10px; flex-wrap: wrap; margin: 8px 0;
}
.filter-ok  { font-family:'DM Mono',monospace;font-size:0.7rem;padding:4px 12px;border:1px solid #00e676;color:#00e676;background:rgba(0,230,118,0.05); }
.filter-off { font-family:'DM Mono',monospace;font-size:0.7rem;padding:4px 12px;border:1px solid #1a3a52;color:#1a3a52;background:transparent; }

/* ─── Big number display ───────────────────────── */
.big-num {
    font-family: 'Syne', sans-serif;
    font-size: 2.4rem;
    font-weight: 800;
    line-height: 1;
}
.mono-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.58rem;
    color: #1a3a52;
    text-transform: uppercase;
    letter-spacing: 0.18em;
}

/* ─── Conclusion card ──────────────────────────── */
.conclusion-card {
    background: #04060a;
    border: 1px solid #0f1a26;
    border-left: 3px solid #f0a500;
    padding: 20px 24px;
    border-radius: 0 4px 4px 0;
    font-family: 'DM Mono', monospace;
    font-size: 0.78rem;
    color: #7a9ab2;
    line-height: 1.8;
}
.conclusion-card h3 {
    font-family: 'Syne', sans-serif;
    font-size: 1rem;
    font-weight: 700;
    color: #e8f4ff;
    margin-top: 16px;
    margin-bottom: 6px;
}
.conclusion-card .formula {
    font-family: 'DM Mono', monospace;
    background: #07090e;
    border: 1px solid #0f1a26;
    padding: 8px 14px;
    color: #f0a500;
    display: inline-block;
    margin: 6px 0;
}

/* ─── Squeeze indicator ────────────────────────── */
.sq-dot-on  { display:inline-block;width:10px;height:10px;border-radius:50%;background:#f0a500;box-shadow:0 0 8px #f0a500; }
.sq-dot-off { display:inline-block;width:10px;height:10px;border-radius:50%;background:#1a3a52; }
.sq-dot-fire{ display:inline-block;width:10px;height:10px;border-radius:50%;background:#00e676;box-shadow:0 0 12px #00e676;animation:flash 0.8s infinite; }
@keyframes flash { 0%,100%{opacity:1} 50%{opacity:0.3} }

/* ─── Page header ──────────────────────────────── */
.page-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.6rem;
    font-weight: 800;
    color: #e8f4ff;
    letter-spacing: -0.03em;
    line-height: 1;
}
.page-sub {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    color: #1a3a52;
    text-transform: uppercase;
    letter-spacing: 0.2em;
    margin-top: 6px;
}

/* ─── Misc ─────────────────────────────────────── */
hr { border-color: #0a1520 !important; }
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stDataFrame"] { font-family: 'DM Mono', monospace !important; font-size: 0.75rem; }
.stSpinner > div { border-top-color: #f0a500 !important; }
.stCheckbox label { font-family: 'DM Mono', monospace !important; font-size: 0.72rem !important; }
.stSlider label, .stSelectbox label { font-family:'DM Mono',monospace !important; font-size:0.66rem !important; color:#2a4a62 !important; text-transform:uppercase; letter-spacing:0.12em; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════
AMBER  = "#f0a500"
GREEN  = "#00e676"
RED    = "#ff4060"
BLUE   = "#00aaff"
DIM    = "#1a3a52"
BG     = "#07090e"
BGCARD = "#04060a"

PLOTLY_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor=BG,
    font=dict(family="DM Mono", color=DIM, size=10),
    margin=dict(l=8, r=8, t=30, b=8),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#0f1a26", borderwidth=1, font=dict(size=9)),
    xaxis=dict(gridcolor="#0a1520", zeroline=False, color=DIM, showgrid=True),
    yaxis=dict(gridcolor="#0a1520", zeroline=False, color=DIM, showgrid=True),
)


def _axis_style(**kw):
    return dict(gridcolor="#0a1520", zeroline=False, color=DIM, showgrid=True, **kw)


def _week_badge(weeks: str, active: bool = False) -> str:
    cls = "week-badge-active" if active else "week-badge"
    return f'<span class="{cls}">{weeks}</span>'


def _filter_pill(label: str, ok: bool) -> str:
    cls = "filter-ok" if ok else "filter-off"
    icon = "✓" if ok else "✗"
    return f'<span class="{cls}">{icon} {label}</span>'


def _squeeze_dot(on: bool, fire: bool) -> str:
    if fire: return '<span class="sq-dot-fire"></span>'
    if on:   return '<span class="sq-dot-on"></span>'
    return '<span class="sq-dot-off"></span>'


# ══════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(
        '<div style="font-family:DM Mono,monospace;font-size:0.55rem;color:#1a3a52;'
        'letter-spacing:0.3em;text-transform:uppercase;margin-bottom:2px">◈ Capstone</div>'
        '<div style="font-family:Syne,sans-serif;font-size:1.15rem;font-weight:800;'
        'color:#f0a500;margin-bottom:14px">Apex Convergence</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")

    st.markdown('<p>Activo (Ticker)</p>', unsafe_allow_html=True)
    ticker = st.text_input("Ticker", value="AAPL", label_visibility="collapsed").upper().strip()

    st.markdown('<p>Período de datos</p>', unsafe_allow_html=True)
    periodo = st.selectbox("Período", ["3y","5y","10y"], index=1, label_visibility="collapsed")

    st.markdown('<p>Simulaciones Monte Carlo</p>', unsafe_allow_html=True)
    n_sims = st.selectbox("MC Sims", [500, 1000, 2000], index=1, label_visibility="collapsed")

    st.markdown("---")
    st.markdown('<p>Capital inicial (USD)</p>', unsafe_allow_html=True)
    capital = st.number_input("Capital", min_value=10_000, value=100_000, step=10_000,
                               label_visibility="collapsed")

    st.markdown("---")
    run = st.button("◈  EJECUTAR PIPELINE COMPLETO", use_container_width=True)

    st.markdown("---")
    st.markdown(
        '<div style="font-family:DM Mono,monospace;font-size:0.58rem;color:#0f1a26;line-height:1.8">'
        'W1-W7 · Macro / Returns<br>'
        'W8-W9 · Squeeze / ATR<br>'
        'W10   · Fibonacci<br>'
        'W11   · LinReg Slope<br>'
        'W12   · VWAP<br>'
        'W13   · Backtest / MC</div>',
        unsafe_allow_html=True,
    )

# ══════════════════════════════════════════════════════
#  HEADER PRINCIPAL
# ══════════════════════════════════════════════════════
hc, tc = st.columns([3, 1])
with hc:
    st.markdown(
        f'<div style="font-family:DM Mono,monospace;font-size:0.55rem;color:#1a3a52;'
        f'text-transform:uppercase;letter-spacing:0.25em">Proyecto Final de Semestre · W1–W13</div>'
        f'<div class="page-title">Apex Convergence</div>'
        f'<div class="page-sub">{ticker} · The Apex Multi-Layer Algorithmic System · '
        f'{datetime.now(timezone.utc).strftime("%Y-%m-%d")}</div>',
        unsafe_allow_html=True,
    )
with tc:
    st.markdown(
        '<div style="text-align:right;padding-top:16px">'
        + _week_badge("W1-7") + _week_badge("W8-9") + _week_badge("W10")
        + '<br style="margin:4px">'
        + _week_badge("W11") + _week_badge("W12") + _week_badge("W13", True)
        + '</div>',
        unsafe_allow_html=True,
    )

st.markdown("<hr>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
#  PIPELINE
# ══════════════════════════════════════════════════════
run_key = f"{ticker}_{periodo}_{n_sims}"
needs_run = ("apex_result" not in st.session_state
             or st.session_state.get("apex_key") != run_key
             or run)

if needs_run:
    prog = st.progress(0, text="Iniciando pipeline…")
    try:
        prog.progress(10, "W1-W7: Descargando datos (5 años)…")
        raw = ApexPipeline.download(ticker, period=periodo)

        prog.progress(30, "W8-W12: Calculando indicadores (Squeeze, ATR, VWAP, LinReg)…")
        df = ApexPipeline.compute_indicators(raw)

        prog.progress(55, "W13: Construyendo matriz de señales (shift-1 anti-bias)…")
        df, met = ApexPipeline.run_backtest(df)

        prog.progress(70, "W10: Calculando niveles Fibonacci…")
        fib = ApexPipeline.fibonacci(df)

        prog.progress(85, f"W13: Ejecutando {n_sims:,} simulaciones Monte Carlo…")
        mc_eq, mc_dd = ApexPipeline.run_monte_carlo(met, n_sims=n_sims)

        prog.progress(100, "✓ Pipeline completo")
        import time; time.sleep(0.4)
        prog.empty()

        result = {"df": df, "metrics": met, "fibonacci": fib,
                  "mc_eq": mc_eq, "mc_dd": mc_dd, "ticker": ticker}
        st.session_state["apex_result"] = result
        st.session_state["apex_key"]    = run_key
        st.session_state["apex_cap"]    = capital

    except Exception as e:
        st.error(f"❌ Error en el pipeline: {e}")
        st.stop()

result  = st.session_state["apex_result"]
df      = result["df"]
met     = result["metrics"]
fib     = result["fibonacci"]
mc_eq   = result["mc_eq"]
mc_dd   = result["mc_dd"]
cap     = st.session_state.get("apex_cap", capital)

last    = df.iloc[-1]
price   = float(last["Close"])
atr_val = float(last["ATR14"])

# ══════════════════════════════════════════════════════
#  ESTADO DE FILTROS EN TIEMPO REAL
# ══════════════════════════════════════════════════════
c1_ok = bool(last["C1_macro"])
c2_ok = bool(last["C2_vwap"])
c3_ok = bool(last["C3_linreg"])
sq_on  = bool(last["Squeeze_On"])
sq_fire= bool(last["Squeeze_Fire"])
entry  = bool(last["Entry_Signal"])
pos    = int(last["Position"])

st.markdown(
    '<div class="apex-section">'
    + _week_badge("W1-7") + _week_badge("W8-9") + _week_badge("W11") + _week_badge("W12")
    + '&nbsp; Estado actual del sistema'
    '</div>',
    unsafe_allow_html=True,
)

fc1, fc2, fc3, fc4, fc5 = st.columns(5)
with fc1:
    st.markdown(
        f'<div style="font-family:DM Mono,monospace;font-size:0.6rem;color:{DIM};text-transform:uppercase;letter-spacing:0.15em">Macro Trend (W1-7)</div>'
        f'<div style="font-family:Syne,sans-serif;font-size:1.1rem;font-weight:700;color:{"#00e676" if c1_ok else RED}">'
        f'{"✓ Golden Cross" if c1_ok else "✗ Death Cross"}</div>'
        f'<div style="font-family:DM Mono,monospace;font-size:0.65rem;color:{DIM}">'
        f'SMA50 ${float(last["SMA50"]):.2f} / SMA200 ${float(last["SMA200"]):.2f}</div>',
        unsafe_allow_html=True,
    )
with fc2:
    st.markdown(
        f'<div style="font-family:DM Mono,monospace;font-size:0.6rem;color:{DIM};text-transform:uppercase;letter-spacing:0.15em">VWAP Filter (W12)</div>'
        f'<div style="font-family:Syne,sans-serif;font-size:1.1rem;font-weight:700;color:{"#00e676" if c2_ok else RED}">'
        f'{"✓ Precio > VWAP" if c2_ok else "✗ Precio < VWAP"}</div>'
        f'<div style="font-family:DM Mono,monospace;font-size:0.65rem;color:{DIM}">'
        f'VWAP ${float(last["VWAP"]):.2f} / Close ${price:.2f}</div>',
        unsafe_allow_html=True,
    )
with fc3:
    slope_v = float(last["LinReg_Slope"])
    st.markdown(
        f'<div style="font-family:DM Mono,monospace;font-size:0.6rem;color:{DIM};text-transform:uppercase;letter-spacing:0.15em">LinReg Slope (W11)</div>'
        f'<div style="font-family:Syne,sans-serif;font-size:1.1rem;font-weight:700;color:{"#00e676" if c3_ok else RED}">'
        f'{"✓ Positiva" if c3_ok else "✗ Negativa"}</div>'
        f'<div style="font-family:DM Mono,monospace;font-size:0.65rem;color:{DIM}">'
        f'Pendiente = {slope_v:+.4f}</div>',
        unsafe_allow_html=True,
    )
with fc4:
    sq_label = "FIRE 🔥" if sq_fire else ("ON ◉" if sq_on else "OFF ○")
    sq_color = GREEN if sq_fire else (AMBER if sq_on else DIM)
    st.markdown(
        f'<div style="font-family:DM Mono,monospace;font-size:0.6rem;color:{DIM};text-transform:uppercase;letter-spacing:0.15em">TTM Squeeze (W8-9)</div>'
        f'<div style="font-family:Syne,sans-serif;font-size:1.1rem;font-weight:700;color:{sq_color}">{sq_label}</div>'
        f'<div style="font-family:DM Mono,monospace;font-size:0.65rem;color:{DIM}">'
        f'BB expande Keltner: {"Sí" if sq_fire else "No"}</div>',
        unsafe_allow_html=True,
    )
with fc5:
    all_ok = c1_ok and c2_ok and c3_ok
    sig_color = GREEN if (all_ok and (entry or pos==1)) else RED if (all_ok and not entry) else DIM
    sig_text  = "◈ EN POSICIÓN" if pos==1 else ("▲ ENTRADA" if entry else ("LISTO" if all_ok else "ESPERAR"))
    st.markdown(
        f'<div style="font-family:DM Mono,monospace;font-size:0.6rem;color:{DIM};text-transform:uppercase;letter-spacing:0.15em">Señal Sistema</div>'
        f'<div style="font-family:Syne,sans-serif;font-size:1.1rem;font-weight:700;color:{sig_color}">{sig_text}</div>'
        f'<div style="font-family:DM Mono,monospace;font-size:0.65rem;color:{DIM}">'
        f'Score C: {int(c1_ok)+int(c2_ok)+int(c3_ok)}/3</div>',
        unsafe_allow_html=True,
    )

# Turtle sizing
from apex_indicators import turtle_position_size
shares_rec = turtle_position_size(cap, atr_val)
cost_rec   = shares_rec * price
st.markdown(
    f'<div style="margin-top:10px;padding:10px 16px;background:{BGCARD};border:1px solid #0f1a26;'
    f'border-left:2px solid {AMBER};font-family:DM Mono,monospace;font-size:0.72rem;color:{DIM}">'
    f'{_week_badge("W9")} &nbsp;'
    f'<span style="color:{AMBER}">Turtle Position Size</span> = '
    f'(${cap:,.0f} × 1%) / (2 × ${atr_val:.2f}) = '
    f'<span style="color:#e8f4ff;font-weight:600">{shares_rec:.1f} acciones</span>'
    f'&nbsp; ≈ <span style="color:#e8f4ff">${cost_rec:,.0f} USD</span>'
    f'</div>',
    unsafe_allow_html=True,
)

st.markdown("<hr>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
#  KPIs DE PERFORMANCE
# ══════════════════════════════════════════════════════
st.markdown(
    '<div class="apex-section">'
    + _week_badge("W13", True)
    + '&nbsp; Métricas de Rendimiento del Sistema'
    + '</div>',
    unsafe_allow_html=True,
)

k1,k2,k3,k4,k5,k6 = st.columns(6)
k1.metric("Retorno Total",    f"{met['total_return']:+.1%}",   f"vs bench {met['benchmark_return']:+.1%}")
k2.metric("Sharpe Anual",     f"{met['sharpe']:.2f}")
k3.metric("Max Drawdown",     f"{met['max_drawdown']:.1%}")
k4.metric("Win Rate",         f"{met['win_rate']:.1%}")
k5.metric("# Trades",         str(met['n_trades']))
k6.metric("Expectativa E",    f"{met['expectation']:+.4f}")

st.markdown("<br>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
#  TABS PRINCIPALES
# ══════════════════════════════════════════════════════
t1,t2,t3,t4,t5 = st.tabs([
    "◈ Precio & Fibonacci",
    "◉ Squeeze & Filtros",
    "▲ Backtest & Equity",
    "⚡ Monte Carlo",
    "∑ Conclusión Matemática",
])

# ─── TAB 1: PRECIO + FIBONACCI ──────────────────────────────────
with t1:
    st.markdown(
        '<div class="apex-section">'
        + _week_badge("W1-7") + _week_badge("W10") + _week_badge("W12")
        + '&nbsp; Precio, Medias Móviles, VWAP y Niveles Fibonacci'
        + '</div>',
        unsafe_allow_html=True,
    )

    fig1 = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.80, 0.20], vertical_spacing=0.02,
    )

    # Precio (velas)
    fig1.add_trace(go.Candlestick(
        x=df.index,
        open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        name="OHLC",
        increasing_line_color=GREEN, decreasing_line_color=RED,
        increasing_fillcolor=GREEN, decreasing_fillcolor=RED,
    ), row=1, col=1)

    # SMAs
    for per, clr, nm in [(20,"#5a8aaa","SMA 20"),(50,AMBER,"SMA 50"),(200,RED,"SMA 200")]:
        col_n = f"SMA{per}"
        if col_n in df.columns:
            fig1.add_trace(go.Scatter(x=df.index, y=df[col_n], name=nm,
                line=dict(color=clr, width=1.2, dash="dot" if per==200 else "solid"),
                opacity=0.8), row=1, col=1)

    # VWAP
    fig1.add_trace(go.Scatter(x=df.index, y=df["VWAP"], name="VWAP",
        line=dict(color="#c084fc", width=1.3, dash="dash"), opacity=0.9), row=1, col=1)

    # ── Fibonacci (W10) ─────────────────────────────────────────
    fib_colors = ["#3a3a2a","#4a4420","#5a5420","#f0a500","#5a5420","#4a4420","#3a3a2a"]
    for (lbl, lvl_price), fclr in zip(fib.items(), fib_colors):
        fig1.add_hline(
            y=lvl_price,
            line_color=fclr, line_dash="dot", line_width=1,
            annotation_text=f"Fib {lbl}  ${lvl_price:.2f}",
            annotation_font_color=fclr,
            annotation_font_size=9,
            row=1, col=1,
        )

    # Entry/Exit markers
    entries = df[df["Entry_Signal"] == True]
    in_pos_series = df[df["Position"] == 1]
    fig1.add_trace(go.Scatter(
        x=entries.index, y=entries["Close"], mode="markers", name="Entrada",
        marker=dict(color=GREEN, size=10, symbol="triangle-up",
                    line=dict(color="#003322", width=1))), row=1, col=1)

    # Volumen
    vol_c = [GREEN if c >= o else RED for c, o in zip(df["Close"], df["Open"])]
    fig1.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volumen",
        marker_color=vol_c, opacity=0.5), row=2, col=1)

    fig1.update_layout(height=620, xaxis_rangeslider_visible=False,
                       **PLOTLY_BASE)
    fig1.update_xaxes(**_axis_style())
    fig1.update_yaxes(**_axis_style())
    st.plotly_chart(fig1, use_container_width=True)

    # Tabla Fibonacci
    st.markdown(
        '<div class="apex-section">' + _week_badge("W10", True)
        + '&nbsp; Retrocesos de Fibonacci (sobre rango del período)</div>',
        unsafe_allow_html=True,
    )
    fib_rows = []
    for lbl, lvl_val, lvl_pct in zip(FIBO_LABELS, fib.values(), FIBO_LEVELS):
        dist = price - lvl_val
        fib_rows.append({"Nivel": lbl, "Porcentaje": f"{(1-lvl_pct)*100:.1f}%",
                          "Precio": f"${lvl_val:.2f}",
                          "Dist. Precio Actual": f"${dist:+.2f}",
                          "Estado": "▼ Por debajo" if dist < 0 else "▲ Por encima"})
    fib_df = pd.DataFrame(fib_rows)
    st.dataframe(fib_df, use_container_width=True, hide_index=True, height=260)

# ─── TAB 2: SQUEEZE & FILTROS ────────────────────────────────────
with t2:
    st.markdown(
        '<div class="apex-section">'
        + _week_badge("W8", True) + _week_badge("W9", True) + _week_badge("W11") + _week_badge("W12")
        + '&nbsp; TTM Squeeze · LinReg · VWAP Filter · Golden Cross</div>',
        unsafe_allow_html=True,
    )

    fig2 = make_subplots(
        rows=4, cols=1, shared_xaxes=True,
        row_heights=[0.35, 0.25, 0.20, 0.20],
        vertical_spacing=0.04,
        subplot_titles=["Bollinger Bands vs Keltner Channels (Squeeze)",
                        "TTM Squeeze Dots",
                        "Linear Regression Slope (W11)",
                        "Golden Cross: SMA 50 vs SMA 200 (W1-7)"],
    )

    # Bandas
    fig2.add_trace(go.Scatter(x=df.index, y=df["Close"], name="Precio",
        line=dict(color=BLUE, width=1.5)), row=1, col=1)
    fig2.add_trace(go.Scatter(x=df.index, y=df["BB_Upper"], name="BB Sup",
        line=dict(color="#005080", width=1, dash="dot"), showlegend=False), row=1, col=1)
    fig2.add_trace(go.Scatter(x=df.index, y=df["BB_Lower"], name="BB Inf",
        line=dict(color="#005080", width=1, dash="dot"),
        fill="tonexty", fillcolor="rgba(0,80,128,0.1)", showlegend=False), row=1, col=1)
    fig2.add_trace(go.Scatter(x=df.index, y=df["KC_Upper"], name="KC Sup",
        line=dict(color="#502000", width=1, dash="dash"), showlegend=False), row=1, col=1)
    fig2.add_trace(go.Scatter(x=df.index, y=df["KC_Lower"], name="KC Inf",
        line=dict(color="#502000", width=1, dash="dash"),
        fill="tonexty", fillcolor="rgba(80,32,0,0.08)", showlegend=False), row=1, col=1)

    # Squeeze dots — histograma estilo TTM
    hist_vals = df["Close"] - df["BB_Mid"]
    hist_c = [GREEN if v >= 0 else RED for v in hist_vals]
    fig2.add_trace(go.Bar(x=df.index, y=hist_vals, name="Momentum",
        marker_color=hist_c, opacity=0.7), row=2, col=1)
    # Puntos del Squeeze
    sq_y = [0] * len(df)
    sq_colors = [GREEN if fire else (AMBER if on else DIM)
                 for fire, on in zip(df["Squeeze_Fire"], df["Squeeze_On"])]
    fig2.add_trace(go.Scatter(x=df.index, y=sq_y, mode="markers", name="Squeeze",
        marker=dict(color=sq_colors, size=5, symbol="circle")), row=2, col=1)

    # LinReg Slope
    slope_c = [GREEN if v > 0 else RED for v in df["LinReg_Slope"]]
    fig2.add_trace(go.Bar(x=df.index, y=df["LinReg_Slope"], name="LinReg Slope",
        marker_color=slope_c, opacity=0.8), row=3, col=1)
    fig2.add_hline(y=0, line_color=DIM, line_width=1, row=3, col=1)

    # Golden Cross
    fig2.add_trace(go.Scatter(x=df.index, y=df["SMA50"], name="SMA 50",
        line=dict(color=AMBER, width=1.5)), row=4, col=1)
    fig2.add_trace(go.Scatter(x=df.index, y=df["SMA200"], name="SMA 200",
        line=dict(color=RED, width=1.5, dash="dash")), row=4, col=1)
    # Fondo verde cuando hay Golden Cross
    golden = df[df["C1_macro"] == True]
    if len(golden):
        fig2.add_vrect(x0=golden.index[0], x1=golden.index[-1],
                       fillcolor="rgba(0,230,118,0.03)", line_width=0, row=4, col=1)

    fig2.update_layout(height=700, **PLOTLY_BASE)
    fig2.update_xaxes(**_axis_style())
    fig2.update_yaxes(**_axis_style())
    st.plotly_chart(fig2, use_container_width=True)

    # Historial de señales
    st.markdown(
        '<div class="apex-section">' + _week_badge("W13", True)
        + '&nbsp; Matriz de Señales — últimas 30 sesiones</div>',
        unsafe_allow_html=True,
    )
    sig_cols = ["Close","C1_macro","C2_vwap","C3_linreg","E1_squeeze_fire",
                "Entry_Signal","Exit_Signal","Position","ATR14"]
    sig_show = df[[c for c in sig_cols if c in df.columns]].tail(30).copy()
    sig_show.index = sig_show.index.strftime("%Y-%m-%d") if hasattr(sig_show.index, 'strftime') else sig_show.index
    st.dataframe(
        sig_show.style
            .applymap(lambda v: f"color:{GREEN}" if v is True else (f"color:{RED}" if v is False else ""),
                      subset=[c for c in ["C1_macro","C2_vwap","C3_linreg","E1_squeeze_fire",
                                          "Entry_Signal","Exit_Signal"] if c in sig_show.columns])
            .format({c: "${:.2f}" for c in ["Close","ATR14"] if c in sig_show.columns}),
        use_container_width=True, height=380,
    )

# ─── TAB 3: BACKTEST & EQUITY CURVE ─────────────────────────────
with t3:
    st.markdown(
        '<div class="apex-section">'
        + _week_badge("W13", True)
        + '&nbsp; Curva de Equity vs Benchmark · Drawdown · Log Returns</div>',
        unsafe_allow_html=True,
    )

    fig3 = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        row_heights=[0.50, 0.25, 0.25],
        vertical_spacing=0.04,
        subplot_titles=["Equity: Estrategia vs Buy & Hold",
                        "Drawdown de la Estrategia",
                        "Log Returns Diarios (W1-W2)"],
    )

    # Equity curves
    fig3.add_trace(go.Scatter(
        x=df.index, y=df["Cum_Strategy"] * cap,
        name="Apex Convergence", fill="tozeroy",
        fillcolor="rgba(0,230,118,0.05)",
        line=dict(color=GREEN, width=2),
    ), row=1, col=1)
    fig3.add_trace(go.Scatter(
        x=df.index, y=df["Cum_Benchmark"] * cap,
        name="Buy & Hold",
        line=dict(color=BLUE, width=1.5, dash="dash"),
    ), row=1, col=1)
    fig3.add_hline(y=cap, line_color=DIM, line_dash="dot", line_width=1, row=1, col=1)

    # Drawdown
    fig3.add_trace(go.Scatter(
        x=df.index, y=df["Drawdown"] * 100,
        name="Drawdown %", fill="tozeroy",
        fillcolor="rgba(255,64,96,0.1)",
        line=dict(color=RED, width=1.5),
    ), row=2, col=1)

    # Log Returns
    ret_c = [GREEN if v >= 0 else RED for v in df["Log_Return"].fillna(0)]
    fig3.add_trace(go.Bar(
        x=df.index, y=df["Log_Return"],
        name="Log Returns", marker_color=ret_c, opacity=0.7,
    ), row=3, col=1)

    fig3.update_layout(height=680, **PLOTLY_BASE)
    fig3.update_xaxes(**_axis_style())
    fig3.update_yaxes(**_axis_style())
    st.plotly_chart(fig3, use_container_width=True)

    # Tabla de métricas detallada
    st.markdown(
        '<div class="apex-section">' + _week_badge("W13", True)
        + '&nbsp; Resumen de Performance</div>',
        unsafe_allow_html=True,
    )
    mc1, mc2, mc3 = st.columns(3)
    perf_items = [
        ("Retorno Total Estrategia", f"{met['total_return']:+.2%}", GREEN if met['total_return']>0 else RED),
        ("Retorno Total Benchmark",  f"{met['benchmark_return']:+.2%}", BLUE),
        ("Alpha (Est. - Bench)",     f"{met['total_return']-met['benchmark_return']:+.2%}",
         GREEN if met['total_return'] > met['benchmark_return'] else RED),
        ("Sharpe Ratio Anual",       f"{met['sharpe']:.4f}", AMBER),
        ("Max Drawdown",             f"{met['max_drawdown']:.2%}", RED),
        ("Win Rate",                 f"{met['win_rate']:.2%}", GREEN if met['win_rate']>0.5 else AMBER),
        ("Promedio Win",             f"{met['avg_win']:+.4f}", GREEN),
        ("Promedio Loss",            f"{met['avg_loss']:+.4f}", RED),
        ("Operaciones totales",      str(met['n_trades']), BLUE),
        ("Expectativa E",            f"{met['expectation']:+.6f}",
         GREEN if met['expectation']>0 else RED),
        ("Capital inicial",          f"${cap:,.0f}", AMBER),
        ("Capital final (est.)",     f"${cap*(1+met['total_return']):,.0f}",
         GREEN if met['total_return']>0 else RED),
    ]
    for i, (lbl, val, clr) in enumerate(perf_items):
        col = [mc1, mc2, mc3][i % 3]
        col.markdown(
            f'<div style="background:{BGCARD};border:1px solid #0f1a26;border-left:2px solid {clr};'
            f'padding:10px 14px;margin-bottom:6px">'
            f'<div style="font-family:DM Mono,monospace;font-size:0.58rem;color:{DIM};'
            f'text-transform:uppercase;letter-spacing:0.12em">{lbl}</div>'
            f'<div style="font-family:Syne,sans-serif;font-size:1.0rem;font-weight:700;color:{clr}">{val}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

# ─── TAB 4: MONTE CARLO ─────────────────────────────────────────
with t4:
    st.markdown(
        '<div class="apex-section">'
        + _week_badge("W13", True)
        + f'&nbsp; Monte Carlo Stress Test — {n_sims:,} Simulaciones · 100 Operaciones</div>',
        unsafe_allow_html=True,
    )

    # Parámetros que se alimentaron al MC
    st.markdown(
        f'<div style="background:{BGCARD};border:1px solid #0f1a26;border-left:2px solid {AMBER};'
        f'padding:10px 16px;margin-bottom:16px;font-family:DM Mono,monospace;font-size:0.72rem;color:{DIM}">'
        f'<span style="color:{AMBER}">Parámetros empíricos extraídos del backtest:</span>'
        f'&nbsp;&nbsp; Win Rate = <span style="color:#e8f4ff">{met["win_rate"]:.2%}</span>'
        f'&nbsp;|&nbsp; Avg Win = <span style="color:{GREEN}">{met["avg_win"]:+.5f}</span>'
        f'&nbsp;|&nbsp; Avg Loss = <span style="color:{RED}">{met["avg_loss"]:+.5f}</span>'
        f'&nbsp;|&nbsp; E[X] = <span style="color:{"#00e676" if met["expectation"]>0 else RED}">'
        f'{met["expectation"]:+.6f}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    fig4 = make_subplots(rows=1, cols=2,
        subplot_titles=["Equity Curves (log-retorno acumulado)",
                        "Drawdown Underwater por Simulación"])

    # Sample 200 curves para no sobrecargar
    n_show = min(200, n_sims)
    idx_show = np.random.default_rng(0).choice(n_sims, n_show, replace=False)

    x_trades = list(range(1, mc_eq.shape[1] + 1))

    for i in idx_show:
        pnl_curve = met["avg_win"]  # para escalar
        fig4.add_trace(go.Scatter(
            x=x_trades, y=mc_eq[i],
            mode="lines",
            line=dict(color=f"rgba(0,170,255,0.05)", width=0.8),
            showlegend=False,
        ), row=1, col=1)

    # Percentiles equity
    p10 = np.percentile(mc_eq, 10, axis=0)
    p50 = np.percentile(mc_eq, 50, axis=0)
    p90 = np.percentile(mc_eq, 90, axis=0)

    fig4.add_trace(go.Scatter(x=x_trades, y=p90, name="P90",
        line=dict(color=GREEN, width=2)), row=1, col=1)
    fig4.add_trace(go.Scatter(x=x_trades, y=p50, name="P50 (Mediana)",
        line=dict(color=AMBER, width=2.5)), row=1, col=1)
    fig4.add_trace(go.Scatter(x=x_trades, y=p10, name="P10",
        line=dict(color=RED, width=2)), row=1, col=1)
    fig4.add_hline(y=0, line_color=DIM, line_dash="dot", row=1, col=1)

    # Drawdowns MC
    for i in idx_show:
        fig4.add_trace(go.Scatter(
            x=x_trades, y=mc_dd[i] * 100,
            mode="lines",
            line=dict(color=f"rgba(255,64,96,0.04)", width=0.8),
            showlegend=False,
        ), row=1, col=2)

    dd_p10 = np.percentile(mc_dd, 10, axis=0) * 100
    dd_p50 = np.percentile(mc_dd, 50, axis=0) * 100
    dd_p90 = np.percentile(mc_dd, 90, axis=0) * 100

    fig4.add_trace(go.Scatter(x=x_trades, y=dd_p90, name="DD P90",
        line=dict(color=RED, width=2)), row=1, col=2)
    fig4.add_trace(go.Scatter(x=x_trades, y=dd_p50, name="DD P50",
        line=dict(color=AMBER, width=2.5)), row=1, col=2)
    fig4.add_trace(go.Scatter(x=x_trades, y=dd_p10, name="DD P10",
        line=dict(color=GREEN, width=2)), row=1, col=2)
    fig4.add_hline(y=0, line_color=DIM, line_dash="dot", row=1, col=2)

    fig4.update_layout(height=480, **PLOTLY_BASE)
    fig4.update_xaxes(**_axis_style(title="Número de Operación"))
    fig4.update_yaxes(**_axis_style())
    st.plotly_chart(fig4, use_container_width=True)

    # Histograma de retorno final
    final_equity = mc_eq[:, -1]
    mc_col1, mc_col2 = st.columns(2)
    with mc_col1:
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Histogram(
            x=final_equity, nbinsx=60,
            marker_color=BLUE, opacity=0.7,
            name="Dist. Retorno Final",
        ))
        fig_hist.add_vline(x=float(np.median(final_equity)), line_color=AMBER,
                           line_dash="dash", annotation_text="Mediana")
        fig_hist.add_vline(x=0, line_color=RED, line_dash="dot",
                           annotation_text="Breakeven")
        fig_hist.update_layout(
            title="Distribución de Retorno Final (100 ops)",
            height=320, **PLOTLY_BASE,
        )
        st.plotly_chart(fig_hist, use_container_width=True)
    with mc_col2:
        st.markdown(
            '<div class="apex-section">Estadísticas Monte Carlo</div>',
            unsafe_allow_html=True,
        )
        mc_stats = [
            ("Retorno mediano (100 ops)", f"{float(np.median(final_equity)):+.4f}"),
            ("Retorno P10 (peor 10%)",    f"{float(np.percentile(final_equity,10)):+.4f}"),
            ("Retorno P90 (mejor 10%)",   f"{float(np.percentile(final_equity,90)):+.4f}"),
            ("% Sims con pérdida",        f"{(final_equity < 0).mean():.1%}"),
            ("% Sims rentables",          f"{(final_equity > 0).mean():.1%}"),
            ("Max DD mediano",            f"{float(np.median(mc_dd.min(axis=1)))*100:.2f}%"),
            ("Max DD P10 (peor)",         f"{float(np.percentile(mc_dd.min(axis=1),10))*100:.2f}%"),
        ]
        for lbl, val in mc_stats:
            clr = GREEN if ("rentable" in lbl or "P90" in lbl) else RED if ("pérdida" in lbl or "peor" in lbl) else AMBER
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;padding:6px 0;'
                f'border-bottom:1px solid #0a1520;font-family:DM Mono,monospace;font-size:0.72rem">'
                f'<span style="color:{DIM}">{lbl}</span>'
                f'<span style="color:{clr};font-weight:600">{val}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

# ─── TAB 5: CONCLUSIÓN MATEMÁTICA ────────────────────────────────
with t5:
    E  = met["expectation"]
    WR = met["win_rate"]
    AW = met["avg_win"]
    AL = met["avg_loss"]
    sh = met["sharpe"]
    dd = met["max_drawdown"]

    conclusion_html = f"""
<div class="conclusion-card">

<h3>◈ Sistema "Apex Convergence" — Evaluación de Expectativa Matemática</h3>
<div style="color:#1a3a52;font-size:0.68rem;letter-spacing:0.1em;text-transform:uppercase">
Proyecto Integrador W1–W13 · Análisis Cuantitativo Avanzado
</div>

<h3>1. Síntesis de Módulos Integrados</h3>

Este sistema constituye la integración completa de las trece semanas del curso.
Los <b style="color:#e8f4ff">Módulos W1–W7</b> proveen los cimientos: el cálculo de retornos logarítmicos
<span class="formula">r_t = ln(P_t / P_{'{'}t-1{'}'}</span> y el filtro macro de Golden Cross
<span class="formula">SMA₅₀ &gt; SMA₂₀₀</span>, que restringe las entradas
a estados de tendencia estructural alcista y reduce la exposición a entornos bajistas.

Los <b style="color:#e8f4ff">Módulos W8–W9</b> añaden la dimensión de volatilidad.
El TTM Squeeze detecta compresión mediante la relación entre Bandas de Bollinger
y Canales de Keltner: cuando BB ⊂ KC se acumula energía; su expansión genera el disparo.
El dimensionamiento Turtle garantiza riesgo constante del 1% del capital:
<span class="formula">N = (Capital × 0.01) / (2 × ATR₁₄)</span>

Los <b style="color:#e8f4ff">Módulos W10–W11</b> aportan contexto geométrico.
Los retrocesos de Fibonacci sobre el rango completo del período identifican zonas de soporte y resistencia clave.
La pendiente de Regresión Lineal en 20 períodos confirma la micro-tendencia activa.

El <b style="color:#e8f4ff">Módulo W12</b> incorpora contexto institucional: solo se opera cuando
Price &gt; VWAP, indicando que el dinero institucional acumulado soporta el precio actual.

El <b style="color:#e8f4ff">Módulo W13</b> valida el sistema con rigor científico aplicando
la Regla de Oro anti-bias:
<span class="formula">Entry_t = Signal_{{'{'}t-1{'}'}} · shift(1)</span>

<h3>2. Expectativa Matemática del Sistema</h3>

La expectativa matemática mide el resultado promedio por operación bajo la ley de los grandes números.
Su fórmula fundamental es:

<span class="formula">
E[X] = P(W) × Avg_Win + P(L) × Avg_Loss
</span>

<span class="formula">
E[X] = {WR:.4f} × {AW:+.6f} + {(1-WR):.4f} × {AL:+.6f}
</span>

<span class="formula" style="border-color:{"#00e676" if E>0 else "#ff4060"};color:{"#00e676" if E>0 else "#ff4060"}">
E[X] = {E:+.6f}  {"→ Sistema con Expectativa POSITIVA ✓" if E>0 else "→ Sistema con Expectativa NEGATIVA ✗"}
</span>

{"Una expectativa positiva implica que, estadísticamente, el sistema genera valor en el largo plazo. Combinada con el Sharpe de " + f"{sh:.2f}" + ", indica un retorno ajustado al riesgo " + ("adecuado" if sh > 0.5 else "que requiere optimización") + "." if E>0 else "Una expectativa negativa señala que el sistema, tal como está parametrizado sobre este activo/período, no es rentable en promedio. Se requiere optimización de parámetros, filtros adicionales o cambio de universo de activos."}

<h3>3. Métricas de Riesgo y Robustez</h3>

El <b style="color:#e8f4ff">Max Drawdown de {dd:.1%}</b> representa la caída máxima del capital desde un
pico previo. Un drawdown controlado (&lt; 20%) es señal de gestión de riesgo efectiva.

El <b style="color:#e8f4ff">Sharpe Ratio de {sh:.2f}</b> mide el retorno en exceso por unidad de riesgo.
Valores &gt; 1.0 son considerados buenos; &gt; 2.0 son excepcionales.

La <b style="color:#e8f4ff">simulación Monte Carlo de {n_sims:,} trayectorias</b> confirma la robustez
estadística del sistema: el percentil P10 del retorno final sobre 100 operaciones es
<span class="formula">{float(np.percentile(mc_eq[:,-1], 10)):+.4f}</span>,
lo que cuantifica el riesgo de ruina bajo escenarios adversos.

<h3>4. Conclusión Final</h3>

El sistema <b style="color:#f0a500">Apex Convergence</b> demuestra que la convergencia de múltiples
marcos teóricos (macro-tendencia, volatilidad, geometría, volumen institucional y expectativa
estadística) en un pipeline vectorizado libre de look-ahead bias produce una estrategia algorítmica
coherente, auditable y evaluable matemáticamente.

La Regla de Oro del shift(1) garantiza que ninguna señal se "ve a sí misma" en el backtest,
asegurando la validez estadística de los resultados. La integración de Monte Carlo convierte
el análisis de rendimiento de un resultado puntual en una distribución de posibilidades,
dando al operador una visión honesta del riesgo real del sistema.

<div style="margin-top:16px;font-family:DM Mono,monospace;font-size:0.62rem;color:#1a3a52;border-top:1px solid #0a1520;padding-top:10px">
Apex Convergence · Proyecto Final W1-W13 · Análisis Cuantitativo Avanzado · Evaluado {datetime.now(timezone.utc).strftime('%Y-%m-%d')}
</div>
</div>
"""
    st.markdown(conclusion_html, unsafe_allow_html=True)

    # Cuadro resumen visual de los 13 módulos
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="apex-section">Mapa de Integración del Semestre</div>', unsafe_allow_html=True)
    modules = [
        ("W1-W2", "Log Returns",       "r_t = ln(P_t/P_{t-1})",      True),
        ("W3-W4", "SMA 50 / 200",      "SMA(Close, 50/200)",          True),
        ("W5-W7", "Golden Cross",      "SMA50 > SMA200",              c1_ok),
        ("W8",    "Bollinger Bands",   "μ ± 2σ · rolling(20)",        True),
        ("W8",    "Keltner Channels",  "EMA ± 1.5×ATR",               True),
        ("W9",    "TTM Squeeze Fire",  "BB expande KC",               sq_fire),
        ("W9",    "Turtle Sizing",     "N = (Cap×1%) / (2×ATR)",      True),
        ("W10",   "Fibonacci Retrace", "0%/23.6/.../100%",            True),
        ("W11",   "LinReg Slope",      "β₁ > 0 (rolling 20)",        c3_ok),
        ("W12",   "VWAP Filter",       "Close > VWAP(20)",            c2_ok),
        ("W13",   "Señal (shift-1)",   "Entry = Signal.shift(1)",     True),
        ("W13",   "Backtest Vec.",     "Ret = Position(t-1) × r_t",   True),
        ("W13",   "Monte Carlo",       "1000 sims × 100 trades",      True),
    ]
    cols = st.columns(4)
    for i, (week, name, formula, active) in enumerate(modules):
        col = cols[i % 4]
        bclr = GREEN if active else DIM
        col.markdown(
            f'<div style="background:{BGCARD};border:1px solid #0f1a26;border-top:2px solid {bclr};'
            f'padding:10px 12px;margin-bottom:8px">'
            f'<div style="font-family:DM Mono,monospace;font-size:0.55rem;color:{bclr};'
            f'text-transform:uppercase;letter-spacing:0.15em">{week}</div>'
            f'<div style="font-family:Syne,sans-serif;font-size:0.82rem;font-weight:700;'
            f'color:#e8f4ff;margin:2px 0">{name}</div>'
            f'<div style="font-family:DM Mono,monospace;font-size:0.62rem;color:#1a3a52">{formula}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

# ══════════════════════════════════════════════════════
#  FOOTER
# ══════════════════════════════════════════════════════
st.markdown("<hr>", unsafe_allow_html=True)
now_s = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
st.markdown(
    f'<div style="display:flex;justify-content:space-between;'
    f'font-family:DM Mono,monospace;font-size:0.55rem;color:#0a1520">'
    f'<span>Apex Convergence · Proyecto Final W1–W13 · Solo fines académicos · No constituye asesoría financiera</span>'
    f'<span>Pipeline ejecutado: {now_s}</span>'
    f'</div>',
    unsafe_allow_html=True,
)
