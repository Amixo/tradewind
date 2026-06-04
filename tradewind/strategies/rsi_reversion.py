"""RSI mean-reversion: fade exhaustion, exit back toward the midline.

Reference implementation of a counter-trend scalp using explicit exits.
"""
from __future__ import annotations

import pandas as pd

from tradewind import indicators as ta
from .base import Strategy, build_position, register


@register
class RsiReversion(Strategy):
    name = "rsi_reversion"
    default_params = {"period": 14, "oversold": 30, "overbought": 70, "exit_mid": 50}

    def generate(self, df: pd.DataFrame) -> pd.Series:
        p = self.params
        close = df["close"]
        rsi = ta.rsi(close, int(p["period"]))
        os_, ob = float(p["oversold"]), float(p["overbought"])
        mid = float(p["exit_mid"])

        # enter as RSI curls back up from oversold / down from overbought
        long_entry = ta.cross_up(rsi, pd.Series(os_, index=df.index))
        short_entry = ta.cross_down(rsi, pd.Series(ob, index=df.index))
        # take the reversion: exit once RSI reaches the midline
        long_exit = rsi >= mid
        short_exit = rsi <= mid

        return build_position(
            df.index, long_entry, short_entry, long_exit, short_exit
        )

    @classmethod
    def param_grid(cls):
        return {
            "period": [7, 14, 21],
            "oversold": [20, 25, 30],
            "overbought": [70, 75, 80],
            "exit_mid": [45, 50, 55],
        }
