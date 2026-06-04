"""Kaufman Adaptive Moving Average (KAMA) trend follower (4h swing).

KAMA adapts its smoothing speed to market efficiency: it tracks price closely
during strong trends and flattens during choppy ranges, which makes it a clean
trend filter for swing trading.

It is computed strictly causally:
    ER  = |close - close.shift(n)| / sum(|close.diff()|, n)   # efficiency ratio
    SC  = (ER * (2/(fast+1) - 2/(slow+1)) + 2/(slow+1)) ** 2   # smoothing constant
    KAMA[i] = KAMA[i-1] + SC[i] * (close[i] - KAMA[i-1])       # recursive

so the value at bar i depends only on data up to and including bar i.

Go long when price is above a *rising* KAMA, short when price is below a
*falling* KAMA. Requiring the slope to agree with the price/KAMA relationship
filters out whipsaws when KAMA is flat in a range, yielding relatively few,
high-quality swing signals. Position flips on the opposite entry; it also exits
to flat when KAMA's slope reverses against the open trade.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Strategy, build_position, register


def _kama(close: pd.Series, n: int, fast: int, slow: int) -> pd.Series:
    """Causal Kaufman Adaptive Moving Average."""
    c = close.to_numpy(dtype=float)
    length = len(c)

    fast_sc = 2.0 / (fast + 1.0)
    slow_sc = 2.0 / (slow + 1.0)

    out = np.full(length, np.nan, dtype=float)
    if length == 0:
        return pd.Series(out, index=close.index, name="kama")

    # Efficiency ratio components (causal): change over n bars / sum of |diff| over n.
    abs_diff = np.abs(np.diff(c, prepend=c[0]))  # |close.diff()|, first = 0
    # rolling sum of abs_diff over the last n bars
    volatility = pd.Series(abs_diff).rolling(n, min_periods=n).sum().to_numpy()
    change = np.abs(c - np.concatenate([np.full(n, np.nan), c[:-n]])) if n < length else np.full(length, np.nan)

    # Seed KAMA at the first bar where ER is defined (needs n prior bars).
    seed = n
    if seed >= length:
        return pd.Series(out, index=close.index, name="kama")

    out[seed] = c[seed]
    for i in range(seed + 1, length):
        vol = volatility[i]
        er = (change[i] / vol) if (vol is not None and vol > 0) else 0.0
        sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
        out[i] = out[i - 1] + sc * (c[i] - out[i - 1])

    return pd.Series(out, index=close.index, name="kama")


@register
class KamaTrend(Strategy):
    name = "kama_trend"
    default_params = {"n": 10, "fast": 2, "slow": 30, "slope_lookback": 3}

    def generate(self, df: pd.DataFrame) -> pd.Series:
        p = self.params
        n = int(p["n"])
        fast = int(p["fast"])
        slow = int(p["slow"])
        lb = int(p["slope_lookback"])

        close = df["close"]
        kama = _kama(close, n, fast, slow)

        # KAMA rising / falling over the slope lookback (causal: compares to past).
        rising = kama > kama.shift(lb)
        falling = kama < kama.shift(lb)

        above = close > kama
        below = close < kama

        long_entry = (above & rising).fillna(False)
        short_entry = (below & falling).fillna(False)
        # Pure trend-follower: stay in the trade until the opposite, slope-confirmed
        # signal fires. No price-cross exit, so a merely flat KAMA in a range does
        # not flush the position -> long holds, few transitions.
        return build_position(df.index, long_entry, short_entry)

    @classmethod
    def param_grid(cls):
        return {
            "n": [8, 10, 14, 20],
            "fast": [2, 3],
            "slow": [20, 30, 40],
            "slope_lookback": [1, 2, 3],
        }
