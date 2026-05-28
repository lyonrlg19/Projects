"""
apex_pipeline.py
================
Pipeline de ingeniería de datos completo para el sistema Apex Convergence.
Descarga 5 años de datos, computa TODOS los indicadores requeridos (W1-W13)
y devuelve el DataFrame listo para señales y backtest.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st

from data_engine import DataEngine
from apex_indicators import (
    compute_log_returns,
    compute_sma,
    compute_bollinger_bands,
    compute_keltner_channels,
    compute_ttm_squeeze,
    compute_atr,
    compute_vwap_rolling,
    compute_linreg_slope,
    compute_fibonacci_levels,
    build_signal_matrix,
    compute_backtest,
    compute_performance_metrics,
    monte_carlo_simulation,
    compute_mc_drawdowns,
    FIBO_LEVELS,
    FIBO_LABELS,
)


class ApexPipeline:
    """
    Orquesta la descarga, cálculo de indicadores, señales y backtest.
    Todo cacheable por session_state de Streamlit.
    """

    # ── 1. Descarga ────────────────────────────────────────────────
    @staticmethod
    def download(ticker: str, period: str = "5y", interval: str = "1d") -> pd.DataFrame:
        return DataEngine.fetch_historical_data(ticker, period=period, interval=interval)

    # ── 2. Indicadores completos ───────────────────────────────────
    @staticmethod
    def compute_indicators(raw: pd.DataFrame) -> pd.DataFrame:
        df = raw.copy()

        # W1-W2: Log Returns
        df["Log_Return"] = compute_log_returns(df["Close"])

        # W1-W7: SMAs y Golden Cross
        df["SMA20"]  = compute_sma(df["Close"], 20)
        df["SMA50"]  = compute_sma(df["Close"], 50)
        df["SMA200"] = compute_sma(df["Close"], 200)

        # W8: Bollinger Bands (20, 2σ)
        df["BB_Upper"], df["BB_Mid"], df["BB_Lower"] = compute_bollinger_bands(
            df["Close"], period=20, mult=2.0
        )[:3]

        # W8: Keltner Channels (20, 1.5 × ATR)
        df["KC_Upper"], df["KC_Mid"], df["KC_Lower"] = compute_keltner_channels(
            df["Close"], df["High"], df["Low"], period=20, atr_mult=1.5
        )

        # W8-W9: TTM Squeeze
        df["Squeeze_On"], df["Squeeze_Fire"] = compute_ttm_squeeze(
            df["BB_Upper"], df["BB_Lower"],
            df["KC_Upper"], df["KC_Lower"],
        )

        # W9: ATR 14
        df["ATR14"] = compute_atr(df["Close"], df["High"], df["Low"], period=14)

        # W11: Linear Regression Slope (20 períodos)
        df["LinReg_Slope"] = compute_linreg_slope(df["Close"], period=20)

        # W12: VWAP rolling 20
        df["VWAP"] = compute_vwap_rolling(
            df["Close"], df["High"], df["Low"], df["Volume"], period=20
        )

        # Eliminar NaN iniciales
        df.dropna(
            subset=["SMA200", "LinReg_Slope", "VWAP", "ATR14", "Squeeze_On"],
            inplace=True,
        )
        df.reset_index(drop=False, inplace=True)

        # Preservar el índice de fecha
        if "Date" in df.columns:
            df = df.set_index("Date")
        elif "Datetime" in df.columns:
            df = df.set_index("Datetime")

        return df

    # ── 3. Señales + Backtest ──────────────────────────────────────
    @staticmethod
    def run_backtest(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        df = build_signal_matrix(df)
        df = compute_backtest(df)
        metrics = compute_performance_metrics(df)
        return df, metrics

    # ── 4. Fibonacci ───────────────────────────────────────────────
    @staticmethod
    def fibonacci(df: pd.DataFrame) -> dict[str, float]:
        high = float(df["Close"].max())
        low  = float(df["Close"].min())
        return compute_fibonacci_levels(high, low)

    # ── 5. Monte Carlo ─────────────────────────────────────────────
    @staticmethod
    def run_monte_carlo(
        metrics: dict,
        n_trades: int = 100,
        n_sims: int = 1_000,
    ) -> tuple[np.ndarray, np.ndarray]:
        curves = monte_carlo_simulation(
            win_rate   = max(metrics["win_rate"], 0.01),
            avg_win    = metrics["avg_win"]  if metrics["avg_win"]  != 0 else 0.01,
            avg_loss   = metrics["avg_loss"] if metrics["avg_loss"] != 0 else -0.01,
            n_trades   = n_trades,
            n_simulations = n_sims,
        )
        drawdowns = compute_mc_drawdowns(curves)
        return curves, drawdowns

    # ── 6. Pipeline completo (one-shot) ───────────────────────────
    @staticmethod
    def full_run(
        ticker: str,
        period: str = "5y",
        n_mc_sims: int = 1_000,
    ) -> dict:
        raw     = ApexPipeline.download(ticker, period=period)
        df      = ApexPipeline.compute_indicators(raw)
        df, met = ApexPipeline.run_backtest(df)
        fib     = ApexPipeline.fibonacci(df)
        eq_curves, dd_curves = ApexPipeline.run_monte_carlo(met, n_sims=n_mc_sims)

        return {
            "df":        df,
            "metrics":   met,
            "fibonacci": fib,
            "mc_equity": eq_curves,
            "mc_dd":     dd_curves,
            "ticker":    ticker,
        }
