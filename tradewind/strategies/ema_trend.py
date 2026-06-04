"""EMA trend-following: fast/slow EMA cross, filtered by a long-period trend EMA.

Reference implementation — shows the strategy contract (causal target-position
series in {-1,0,1}) and use of build_position + the indicators library.
"""
from __future__ import annotations

import pandas as pd

from tradewind import indicators as ta
from .base import Strategy, build_position, register


@register
class EmaTrend(Strategy):
    name = "ema_trend"
    default_params = {"fast": 9, "slow": 21, "trend_ema": 200, "adx_min": 0.0}

    def generate(self, df: pd.DataFrame) -> pd.Series:
        p = self.params
        close = df["close"]
        fast = ta.ema(close, int(p["fast"]))
        slow = ta.ema(close, int(p["slow"]))
        trend = ta.ema(close, int(p["trend_ema"]))
        adx = ta.adx(df["high"], df["low"], close)["adx"]
        strong = adx >= float(p["adx_min"])

        long_entry = ta.cross_up(fast, slow) & (close > trend) & strong
        short_entry = ta.cross_down(fast, slow) & (close < trend) & strong
        # exit a trend as soon as the cross reverses (even if filter blocks re-entry)
        long_exit = ta.cross_down(fast, slow)
        short_exit = ta.cross_up(fast, slow)

        return build_position(
            df.index, long_entry, short_entry, long_exit, short_exit
        )

    @classmethod
    def param_grid(cls):
        return {
            "fast": [5, 9, 12],
            "slow": [21, 26, 34],
            "trend_ema": [100, 200],
            "adx_min": [0.0, 18.0, 22.0],
        }
