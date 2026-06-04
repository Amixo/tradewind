"""Stochastic-RSI cross: oscillator reversal scalp.

Long when %K crosses above %D from oversold; short when %K crosses below %D
from overbought. Exit at the 50 midline. Mean-reversion style, so exits are
explicit (not flip-on-opposite-entry).
"""
from __future__ import annotations

import pandas as pd

from tradewind import indicators as ta
from .base import Strategy, build_position, register


@register
class StochRsi(Strategy):
    name = "stoch_rsi"
    default_params = {
        "rsi_period": 14,
        "stoch_period": 14,
        "k": 3,
        "d": 3,
        "oversold": 20.0,
        "overbought": 80.0,
    }

    def generate(self, df: pd.DataFrame) -> pd.Series:
        p = self.params
        sr = ta.stoch_rsi(
            df["close"],
            int(p["rsi_period"]),
            int(p["stoch_period"]),
            int(p["k"]),
            int(p["d"]),
        )
        k = sr["k"]
        d = sr["d"]
        os = float(p["oversold"])
        ob = float(p["overbought"])

        long_entry = ta.cross_up(k, d) & (k < os)
        short_entry = ta.cross_down(k, d) & (k > ob)
        long_exit = k >= 50.0
        short_exit = k <= 50.0

        return build_position(
            df.index, long_entry, short_entry, long_exit, short_exit
        )

    @classmethod
    def param_grid(cls):
        return {
            "rsi_period": [14, 21],
            "stoch_period": [14, 21],
            "k": [3, 5],
            "d": [3, 5],
            "oversold": [15.0, 20.0, 25.0],
            "overbought": [75.0, 80.0, 85.0],
        }
