"""
apex_indicators.py
==================
Módulo de indicadores para el sistema "Apex Convergence".
Implementa TODOS los módulos del semestre (W1-W13):

  W1-W7   : Log Returns, SMA 50/200 (Golden Cross)
  W8-W9   : TTM Squeeze (Bollinger + Keltner), ATR, Turtle Sizing
  W10-W11 : Fibonacci Retracements, Linear Regression Slope
  W12     : VWAP institucional
  W13     : Backtesting vectorizado (shift-1), Monte Carlo
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats


# ══════════════════════════════════════════════════════════════════════
#  W1–W7 : FUNDAMENTOS — RETURNS Y MEDIAS MÓVILES
# ══════════════════════════════════════════════════════════════════════

def compute_log_returns(close: pd.Series) -> pd.Series:
    """Retornos logarítmicos diarios (W1-W2)."""
    return np.log(close / close.shift(1))


def compute_sma(close: pd.Series, period: int) -> pd.Series:
    """Media Móvil Simple genérica."""
    return close.rolling(window=period, min_periods=period).mean()


def golden_cross_filter(sma50: pd.Series, sma200: pd.Series) -> pd.Series:
    """
    Filtro de macro-tendencia (W1-W7).
    True si SMA50 > SMA200 (estado Golden Cross).
    """
    return sma50 > sma200


# ══════════════════════════════════════════════════════════════════════
#  W8–W9 : VOLATILIDAD — TTM SQUEEZE + ATR + TURTLE SIZING
# ══════════════════════════════════════════════════════════════════════

def compute_bollinger_bands(close: pd.Series, period: int = 20, mult: float = 2.0):
    """Bandas de Bollinger (W8)."""
    mid  = close.rolling(period).mean()
    std  = close.rolling(period).std()
    upper = mid + mult * std
    lower = mid - mult * std
    return upper, mid, lower


def compute_keltner_channels(
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    period: int = 20,
    atr_mult: float = 1.5,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Canales de Keltner (W8).
    Keltner Mid = EMA(Close, period)
    Keltner Band = ATR(period) × atr_mult
    """
    ema   = close.ewm(span=period, adjust=False).mean()
    atr   = compute_atr(close, high, low, period)
    upper = ema + atr_mult * atr
    lower = ema - atr_mult * atr
    return upper, ema, lower


def compute_ttm_squeeze(
    bb_upper: pd.Series,
    bb_lower: pd.Series,
    kc_upper: pd.Series,
    kc_lower: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """
    TTM Squeeze (W8-W9).
    squeeze_on  : True cuando BB está DENTRO de Keltner (compresión).
    squeeze_fire: True en la barra en que BB SALE de Keltner (expansión).
    """
    squeeze_on   = (bb_upper < kc_upper) & (bb_lower > kc_lower)
    squeeze_fire = squeeze_on.shift(1).fillna(False) & ~squeeze_on
    return squeeze_on.astype(bool), squeeze_fire.astype(bool)


def compute_atr(
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Average True Range — Wilder EWM (W9)."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low,
         (high - prev_close).abs(),
         (low  - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False).mean()


def turtle_position_size(
    capital: float,
    atr: float,
    risk_pct: float = 0.01,
) -> float:
    """
    Dimensionamiento Turtle (W9).
    Shares = (Capital × risk_pct) / (2 × ATR_14)
    """
    denominator = 2.0 * atr
    if denominator <= 0:
        return 0.0
    return (capital * risk_pct) / denominator


# ══════════════════════════════════════════════════════════════════════
#  W10–W11 : GEOMETRÍA — FIBONACCI + REGRESIÓN LINEAL
# ══════════════════════════════════════════════════════════════════════

FIBO_LEVELS = [0.0, 0.236, 0.382, 0.500, 0.618, 0.786, 1.0]
FIBO_LABELS = ["0%", "23.6%", "38.2%", "50%", "61.8%", "78.6%", "100%"]


def compute_fibonacci_levels(
    high: float, low: float
) -> dict[str, float]:
    """
    Niveles de retroceso de Fibonacci (W10).
    Se calculan sobre el rango [low, high] del período analizado.
    """
    span = high - low
    return {lbl: high - span * lvl for lvl, lbl in zip(FIBO_LEVELS, FIBO_LABELS)}


def compute_linreg_slope(close: pd.Series, period: int = 20) -> pd.Series:
    """
    Pendiente de Regresión Lineal en ventana rodante (W11).
    Positiva → micro-tendencia alcista.
    """
    def _slope(arr: np.ndarray) -> float:
        x = np.arange(len(arr))
        slope, *_ = scipy_stats.linregress(x, arr)
        return float(slope)

    return close.rolling(window=period, min_periods=period).apply(_slope, raw=True)


# ══════════════════════════════════════════════════════════════════════
#  W12 : VOLUMEN — VWAP INSTITUCIONAL
# ══════════════════════════════════════════════════════════════════════

def compute_vwap_rolling(
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    volume: pd.Series,
    period: int = 20,
) -> pd.Series:
    """
    VWAP en ventana rodante (W12).
    VWAP_t = Σ(TP × V, window) / Σ(V, window)
    donde TP = (High + Low + Close) / 3
    """
    tp = (high + low + close) / 3.0
    tp_vol = tp * volume
    return (
        tp_vol.rolling(window=period, min_periods=period).sum()
        / volume.rolling(window=period, min_periods=period).sum()
    )


# ══════════════════════════════════════════════════════════════════════
#  W13 : EXPECTATIVA — BACKTEST VECTORIZADO + MONTE CARLO
# ══════════════════════════════════════════════════════════════════════

def build_signal_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Construye la matriz de señales booleanas (W13 — sin look-ahead).

    Filtros de contexto (AND):
        C1 macro_trend  : SMA50 > SMA200
        C2 vwap_filter  : Close > VWAP
        C3 linreg_filter: LinReg slope > 0

    Disparador de entrada:
        E1 squeeze_fire : BB expande fuera de Keltner

    Salida:
        X1 exit_signal  : Close < SMA20

    Anti-look-ahead (The Golden Rule):
        raw_entry = C1 & C2 & C3 & E1   ← generado en t
        entry     = raw_entry.shift(1)   ← ejecutado en t+1
    """
    df = df.copy()

    # Contexto
    df["C1_macro"]  = golden_cross_filter(df["SMA50"], df["SMA200"])
    df["C2_vwap"]   = df["Close"] > df["VWAP"]
    df["C3_linreg"] = df["LinReg_Slope"] > 0

    # Entrada y salida
    df["E1_squeeze_fire"] = df["Squeeze_Fire"]
    df["X1_exit"]         = df["Close"] < df["SMA20"]

    # Señal bruta (generada en t)
    raw_entry = df["C1_macro"] & df["C2_vwap"] & df["C3_linreg"] & df["E1_squeeze_fire"]

    # ── THE GOLDEN RULE: shift(1) evita look-ahead bias ──
    df["Entry_Signal"] = raw_entry.shift(1).fillna(False).astype(bool)
    df["Exit_Signal"]  = df["X1_exit"]

    # Estado de posición vectorial (1 = in, 0 = out)
    position = np.zeros(len(df), dtype=int)
    in_trade = False
    for i in range(1, len(df)):
        if not in_trade and df["Entry_Signal"].iloc[i]:
            in_trade = True
        if in_trade and df["Exit_Signal"].iloc[i]:
            in_trade = False
        position[i] = int(in_trade)

    df["Position"] = position
    return df


def compute_backtest(df: pd.DataFrame) -> pd.DataFrame:
    """
    Motor de backtest vectorizado (W13).
    Strategy_Return = Position(t-1) × Log_Return(t)
    """
    df = df.copy()
    df["Strategy_Return"]  = df["Position"].shift(1).fillna(0) * df["Log_Return"]
    df["Benchmark_Return"] = df["Log_Return"]

    df["Cum_Strategy"]  = df["Strategy_Return"].cumsum().apply(np.exp)
    df["Cum_Benchmark"] = df["Benchmark_Return"].cumsum().apply(np.exp)

    # Drawdown de la estrategia
    roll_max = df["Cum_Strategy"].cummax()
    df["Drawdown"] = (df["Cum_Strategy"] - roll_max) / roll_max

    return df


def compute_performance_metrics(df: pd.DataFrame) -> dict:
    """Calcula Sharpe, Max Drawdown, Retorno total, Win Rate, E."""
    rets = df["Strategy_Return"].dropna()
    trading_days = 252

    total_ret  = float(df["Cum_Strategy"].iloc[-1] - 1) if len(df) else 0.0
    sharpe     = float((rets.mean() / (rets.std() + 1e-10)) * np.sqrt(trading_days))
    max_dd     = float(df["Drawdown"].min()) if "Drawdown" in df.columns else 0.0
    bench_ret  = float(df["Cum_Benchmark"].iloc[-1] - 1) if len(df) else 0.0

    # Trades individuales: detectar entrada/salida
    pos = df["Position"].values
    in_trade, entry_ret = False, 0.0
    trade_returns = []
    for i in range(len(df)):
        r = float(df["Strategy_Return"].iloc[i])
        if pos[i] == 1:
            in_trade = True
            entry_ret += r
        elif in_trade:
            trade_returns.append(entry_ret)
            in_trade, entry_ret = False, 0.0
    if in_trade:
        trade_returns.append(entry_ret)

    if trade_returns:
        wins   = [x for x in trade_returns if x > 0]
        losses = [x for x in trade_returns if x <= 0]
        win_rate   = len(wins) / len(trade_returns)
        avg_win    = float(np.mean(wins))    if wins   else 0.0
        avg_loss   = float(np.mean(losses))  if losses else 0.0
        expectation = win_rate * avg_win + (1 - win_rate) * avg_loss
    else:
        win_rate = avg_win = avg_loss = expectation = 0.0

    return {
        "total_return":   total_ret,
        "benchmark_return": bench_ret,
        "sharpe":         sharpe,
        "max_drawdown":   max_dd,
        "win_rate":       win_rate,
        "avg_win":        avg_win,
        "avg_loss":       avg_loss,
        "expectation":    expectation,
        "n_trades":       len(trade_returns),
    }


def monte_carlo_simulation(
    win_rate: float,
    avg_win: float,
    avg_loss: float,
    n_trades: int = 100,
    n_simulations: int = 1_000,
    seed: int = 42,
) -> np.ndarray:
    """
    Simulación Monte Carlo de drawdown (W13).
    Genera n_simulations trayectorias de n_trades operaciones cada una.
    Retorna array (n_simulations, n_trades) con curvas de equity acumulada.
    """
    rng = np.random.default_rng(seed)
    outcomes = rng.random((n_simulations, n_trades))
    pnl_matrix = np.where(outcomes < win_rate, avg_win, avg_loss)

    # Curvas de equity acumulada (partiendo de 0)
    equity_curves = np.cumsum(pnl_matrix, axis=1)

    return equity_curves


def compute_mc_drawdowns(equity_curves: np.ndarray) -> np.ndarray:
    """Calcula el drawdown máximo underwater por simulación."""
    running_max = np.maximum.accumulate(equity_curves, axis=1)
    # Donde el running_max es 0 evitamos división
    safe_max = np.where(running_max == 0, 1e-10, running_max)
    drawdown_curves = (equity_curves - running_max) / safe_max
    return drawdown_curves
