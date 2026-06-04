"""Chandelier-exit trend follower.

Trend is gauged by the slope of an EMA of close (rising EMA => uptrend bias,
falling EMA => downtrend bias). A volatility-scaled *chandelier* stop trails the
extreme of the recent range:

    long_stop  = highest_high(N) - mult * ATR(atr_len)
    short_stop = lowest_low(N)  + mult * ATR(atr_len)

We go (and stay) LONG while the EMA is rising and close holds above the long
chandelier stop; we go (and stay) SHORT while the EMA is falling and close holds
below the short chandelier stop. A held position is exited the moment price
closes through its own chandelier stop. Everything is built causally with rolling
max/min and Wilder ATR — bar i uses only data up to and including bar i.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from tradewind import indicators as ta
from .base import Strategy, register, LONG, FLAT, SHORT


@register
class ChandelierTrend(Strategy):
    name = "chandelier_trend"
    default_params = {
        "trend_len": 50,   # EMA length for the trend-direction filter
        "ch_len": 22,      # lookback for the chandelier high/low extremes
        "atr_len": 22,     # ATR length for the chandelier offset
        "mult": 3.0,       # ATR multiplier (chandelier distance)
        "slope_len": 5,    # bars for the EMA slope estimate
    }

    def generate(self, df: pd.DataFrame) -> pd.Series:
        p = self.params
        trend_len = int(p["trend_len"])
        ch_len = int(p["ch_len"])
        atr_len = int(p["atr_len"])
        mult = float(p["mult"])
        slope_len = int(p["slope_len"])

        high = df["high"]
        low = df["low"]
        close = df["close"]

        # --- trend direction from EMA slope (causal) ---------------------- #
        ema = ta.ema(close, trend_len)
        ema_slope = ta.slope(ema, slope_len)
        up_trend = ema_slope > 0.0
        down_trend = ema_slope < 0.0

        # --- chandelier stops (causal rolling extremes + Wilder ATR) ------ #
        a = ta.atr(high, low, close, atr_len)
        hh = high.rolling(ch_len, min_periods=ch_len).max()
        ll = low.rolling(ch_len, min_periods=ch_len).min()
        long_stop = hh - mult * a
        short_stop = ll + mult * a

        # Pre-extract to numpy for a clean, explicit state machine.
        cu = up_trend.to_numpy()
        cd = down_trend.to_numpy()
        c = close.to_numpy()
        ls = long_stop.to_numpy()
        ss = short_stop.to_numpy()

        n = len(df)
        pos = np.zeros(n, dtype=np.int8)
        cur = FLAT
        for i in range(n):
            ls_i = ls[i]
            ss_i = ss[i]
            c_i = c[i]

            if cur == LONG:
                # exit long when price closes back through its chandelier stop
                if not (np.isfinite(ls_i) and c_i > ls_i):
                    cur = FLAT
            elif cur == SHORT:
                if not (np.isfinite(ss_i) and c_i < ss_i):
                    cur = FLAT

            # (re)entry / reversal: uptrend + above long stop -> long, etc.
            if cur == FLAT:
                if cu[i] and np.isfinite(ls_i) and c_i > ls_i:
                    cur = LONG
                elif cd[i] and np.isfinite(ss_i) and c_i < ss_i:
                    cur = SHORT

            pos[i] = cur

        return pd.Series(pos, index=df.index, name="signal")

    @classmethod
    def param_grid(cls):
        return {
            "trend_len": [50, 100, 150],
            "ch_len": [14, 22, 30],
            "atr_len": [14, 22],
            "mult": [2.0, 3.0, 4.0],
            "slope_len": [3, 5, 8],
        }
