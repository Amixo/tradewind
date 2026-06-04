"""Hand-rolled technical indicators (pandas/numpy only).

Self-contained on purpose: avoids the pandas-ta / numpy>=2 (`numpy.NaN`) breakage
and keeps full control over smoothing conventions. Every function takes pandas
Series/DataFrame and returns Series/DataFrame aligned to the input index.

Wilder-smoothed indicators (RSI/ATR/ADX) use `rma` (alpha = 1/period).
All functions are NaN-safe at the head (insufficient lookback -> NaN, never a
forward-filled lie that would create look-ahead bias).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Moving averages
# --------------------------------------------------------------------------- #
def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def rma(series: pd.Series, period: int) -> pd.Series:
    """Wilder's smoothing (RMA): alpha = 1/period."""
    return series.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def wma(series: pd.Series, period: int) -> pd.Series:
    weights = np.arange(1, period + 1, dtype=float)
    return series.rolling(period).apply(
        lambda x: np.dot(x, weights) / weights.sum(), raw=True
    )


# --------------------------------------------------------------------------- #
# Momentum / oscillators
# --------------------------------------------------------------------------- #
def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = rma(gain, period)
    avg_loss = rma(loss, period)
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    # when avg_loss == 0 and avg_gain > 0 -> RSI 100; both 0 -> 50 (flat)
    out = out.where(avg_loss != 0, 100.0)
    out = out.where(~((avg_loss == 0) & (avg_gain == 0)), 50.0)
    return out


def macd(
    series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.DataFrame:
    macd_line = ema(series, fast) - ema(series, slow)
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return pd.DataFrame(
        {"macd": macd_line, "signal": signal_line, "hist": hist}, index=series.index
    )


def stochastic(
    high: pd.Series, low: pd.Series, close: pd.Series, k_period: int = 14, d_period: int = 3
) -> pd.DataFrame:
    lowest = low.rolling(k_period, min_periods=k_period).min()
    highest = high.rolling(k_period, min_periods=k_period).max()
    rng = (highest - lowest).replace(0.0, np.nan)
    k = 100.0 * (close - lowest) / rng
    d = k.rolling(d_period, min_periods=d_period).mean()
    return pd.DataFrame({"k": k, "d": d}, index=close.index)


def stoch_rsi(
    series: pd.Series,
    rsi_period: int = 14,
    stoch_period: int = 14,
    k: int = 3,
    d: int = 3,
) -> pd.DataFrame:
    r = rsi(series, rsi_period)
    lo = r.rolling(stoch_period, min_periods=stoch_period).min()
    hi = r.rolling(stoch_period, min_periods=stoch_period).max()
    rng = (hi - lo).replace(0.0, np.nan)
    stoch = 100.0 * (r - lo) / rng
    k_line = stoch.rolling(k, min_periods=k).mean()
    d_line = k_line.rolling(d, min_periods=d).mean()
    return pd.DataFrame({"k": k_line, "d": d_line}, index=series.index)


def roc(series: pd.Series, period: int = 10) -> pd.Series:
    return series.pct_change(period) * 100.0


def momentum(series: pd.Series, period: int = 10) -> pd.Series:
    return series.diff(period)


# --------------------------------------------------------------------------- #
# Volatility / channels
# --------------------------------------------------------------------------- #
def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    return rma(true_range(high, low, close), period)


def bollinger(series: pd.Series, period: int = 20, std: float = 2.0) -> pd.DataFrame:
    mid = sma(series, period)
    sd = series.rolling(period, min_periods=period).std(ddof=0)
    upper = mid + std * sd
    lower = mid - std * sd
    width = (upper - lower) / mid.replace(0.0, np.nan)
    pct_b = (series - lower) / (upper - lower).replace(0.0, np.nan)
    return pd.DataFrame(
        {"mid": mid, "upper": upper, "lower": lower, "width": width, "pct_b": pct_b},
        index=series.index,
    )


def keltner(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    ema_period: int = 20,
    atr_period: int = 10,
    mult: float = 2.0,
) -> pd.DataFrame:
    mid = ema(close, ema_period)
    a = atr(high, low, close, atr_period)
    return pd.DataFrame(
        {"mid": mid, "upper": mid + mult * a, "lower": mid - mult * a}, index=close.index
    )


def donchian(high: pd.Series, low: pd.Series, period: int = 20) -> pd.DataFrame:
    upper = high.rolling(period, min_periods=period).max()
    lower = low.rolling(period, min_periods=period).min()
    mid = (upper + lower) / 2.0
    return pd.DataFrame({"upper": upper, "lower": lower, "mid": mid}, index=high.index)


def realized_vol(series: pd.Series, period: int = 20) -> pd.Series:
    """Rolling std of log returns (per-bar volatility)."""
    logret = np.log(series / series.shift(1))
    return logret.rolling(period, min_periods=period).std(ddof=0)


def zscore(series: pd.Series, period: int = 20) -> pd.Series:
    mean = series.rolling(period, min_periods=period).mean()
    sd = series.rolling(period, min_periods=period).std(ddof=0).replace(0.0, np.nan)
    return (series - mean) / sd


# --------------------------------------------------------------------------- #
# Trend
# --------------------------------------------------------------------------- #
def adx(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14
) -> pd.DataFrame:
    up = high.diff()
    down = -low.diff()
    plus_dm = ((up > down) & (up > 0)) * up
    minus_dm = ((down > up) & (down > 0)) * down
    tr = true_range(high, low, close)
    atr_ = rma(tr, period)
    plus_di = 100.0 * rma(plus_dm, period) / atr_.replace(0.0, np.nan)
    minus_di = 100.0 * rma(minus_dm, period) / atr_.replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    adx_ = rma(dx, period)
    return pd.DataFrame(
        {"adx": adx_, "plus_di": plus_di, "minus_di": minus_di}, index=close.index
    )


def supertrend(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 10,
    multiplier: float = 3.0,
) -> pd.DataFrame:
    """SuperTrend. Returns columns: supertrend (line), direction (+1 up / -1 down)."""
    a = atr(high, low, close, period)
    hl2 = (high + low) / 2.0
    upper_basic = hl2 + multiplier * a
    lower_basic = hl2 - multiplier * a

    n = len(close)
    final_upper = np.full(n, np.nan)
    final_lower = np.full(n, np.nan)
    st = np.full(n, np.nan)
    direction = np.full(n, 1.0)

    c = close.to_numpy(dtype=float)
    ub = upper_basic.to_numpy(dtype=float)
    lb = lower_basic.to_numpy(dtype=float)

    for i in range(n):
        if i == 0 or np.isnan(ub[i]) or np.isnan(lb[i]):
            final_upper[i] = ub[i]
            final_lower[i] = lb[i]
            st[i] = ub[i]
            direction[i] = 1.0
            continue
        # Final bands carry forward unless price breaks them
        final_upper[i] = (
            ub[i]
            if (ub[i] < final_upper[i - 1] or c[i - 1] > final_upper[i - 1])
            else final_upper[i - 1]
        )
        final_lower[i] = (
            lb[i]
            if (lb[i] > final_lower[i - 1] or c[i - 1] < final_lower[i - 1])
            else final_lower[i - 1]
        )
        # Direction flip logic
        prev_st = st[i - 1]
        if prev_st == final_upper[i - 1]:
            direction[i] = -1.0 if c[i] <= final_upper[i] else 1.0
        else:
            direction[i] = 1.0 if c[i] >= final_lower[i] else -1.0
        st[i] = final_lower[i] if direction[i] == 1.0 else final_upper[i]

    return pd.DataFrame(
        {"supertrend": st, "direction": direction}, index=close.index
    )


# --------------------------------------------------------------------------- #
# Volume
# --------------------------------------------------------------------------- #
def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    sign = np.sign(close.diff()).fillna(0.0)
    return (sign * volume).cumsum()


def vwap(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    period: int | None = 20,
) -> pd.Series:
    """Rolling VWAP over `period` bars (period=None -> cumulative VWAP).

    Rolling is the sensible choice for 24/7 crypto scalping (no daily session reset).
    """
    typical = (high + low + close) / 3.0
    pv = typical * volume
    if period is None:
        return pv.cumsum() / volume.cumsum().replace(0.0, np.nan)
    return (
        pv.rolling(period, min_periods=period).sum()
        / volume.rolling(period, min_periods=period).sum().replace(0.0, np.nan)
    )


# --------------------------------------------------------------------------- #
# Cross helpers
# --------------------------------------------------------------------------- #
def cross_up(a: pd.Series, b: pd.Series) -> pd.Series:
    """True on bars where `a` crosses above `b`."""
    a_prev, b_prev = a.shift(1), b.shift(1)
    return (a_prev <= b_prev) & (a > b)


def cross_down(a: pd.Series, b: pd.Series) -> pd.Series:
    """True on bars where `a` crosses below `b`."""
    a_prev, b_prev = a.shift(1), b.shift(1)
    return (a_prev >= b_prev) & (a < b)


def slope(series: pd.Series, period: int = 5) -> pd.Series:
    """Normalized linear-regression slope over `period` bars (per-bar % change)."""
    def _slp(x: np.ndarray) -> float:
        idx = np.arange(len(x))
        m = np.polyfit(idx, x, 1)[0]
        denom = x[-1] if x[-1] != 0 else np.nan
        return m / denom
    return series.rolling(period, min_periods=period).apply(_slp, raw=True)
