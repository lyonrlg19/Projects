import os
import sys
import certifi
import pandas as pd
import numpy as np
import yfinance as yf
import streamlit as st
import time
import logging
from functools import wraps

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── FIX SSL: rutas con caracteres no-ASCII en Windows (ej: "León") ──────────
# curl/libcurl no tolera acentos en la ruta del CA bundle.
# Copiamos el cacert.pem a un directorio temporal sin acentos y
# apuntamos las variables de entorno a esa copia.
def _patch_ssl_certifi():
    ca_src = certifi.where()
    # Si la ruta no tiene caracteres especiales, no hace falta parchar.
    try:
        ca_src.encode("ascii")
        return  # ruta limpia, todo bien
    except UnicodeEncodeError:
        pass

    import shutil, tempfile
    tmp_dir = tempfile.mkdtemp(prefix="certifi_fix_")
    ca_dst = os.path.join(tmp_dir, "cacert.pem")
    shutil.copy2(ca_src, ca_dst)
    os.environ["SSL_CERT_FILE"] = ca_dst
    os.environ["REQUESTS_CA_BUNDLE"] = ca_dst
    os.environ["CURL_CA_BUNDLE"] = ca_dst
    logger.info(f"SSL fix aplicado: CA bundle copiado a {ca_dst}")

_patch_ssl_certifi()

# --- Rate Limiter simple para no saturar Yahoo Finance ---
_last_request_time: float = 0.0
_MIN_INTERVAL: float = 2.0  # segundos mínimos entre llamadas a la API

def _rate_limit():
    global _last_request_time
    elapsed = time.time() - _last_request_time
    if elapsed < _MIN_INTERVAL:
        time.sleep(_MIN_INTERVAL - elapsed)
    _last_request_time = time.time()

def _retry(max_attempts: int = 3, delay: float = 5.0):
    """Decorador que reintenta la función en caso de error de red."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    msg = str(e).lower()
                    is_rate_limit = any(k in msg for k in ["too many requests", "429", "rate limit"])
                    is_ssl = "ssl" in msg or "certificate" in msg
                    logger.warning(f"Intento {attempt}/{max_attempts} falló: {e}")
                    if attempt < max_attempts:
                        wait = delay * attempt * (2 if is_rate_limit else 1)
                        logger.info(f"Esperando {wait}s antes de reintentar...")
                        time.sleep(wait)
                    else:
                        raise
        return wrapper
    return decorator


class DataEngine:
    """Motor de datos con caché, rate-limiting y retry automático."""

    @staticmethod
    @st.cache_data(ttl=600, show_spinner=False)
    def fetch_historical_data(ticker: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
        """
        Descarga datos históricos de Yahoo Finance con:
        - Caché de 10 minutos (ttl=600) para no repetir llamadas idénticas.
        - Rate limiting para respetar los límites de la API.
        - Reintento automático con backoff exponencial.
        """
        return DataEngine._download(ticker, period, interval)

    @staticmethod
    @_retry(max_attempts=3, delay=5.0)
    def _download(ticker: str, period: str, interval: str) -> pd.DataFrame:
        _rate_limit()

        ticker_obj = yf.Ticker(ticker)
        df = ticker_obj.history(period=period, interval=interval, auto_adjust=True)

        if df.empty:
            raise ValueError(
                f"No se encontraron datos para '{ticker}'. "
                "Verifica que el ticker sea correcto y que tengas conexión a internet."
            )

        # Normalizar columnas si viene MultiIndex
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # Limpiar columnas innecesarias
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.dropna(subset=["Close"], inplace=True)
        return df

    @staticmethod
    def compute_log_returns(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["Log_Returns"] = np.log(df["Close"] / df["Close"].shift(1))
        return df