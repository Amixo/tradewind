"""SuperTrend flip follower: hold the SuperTrend direction, flip on reversal.

Pure trend-follow — go long when the SuperTrend direction flips from -1 to +1
and short when it flips from +1 to -1. build_position then holds the position
until the opposite flip reverses it.
"""
from __future__ import annotations

import pandas as pd

from tradewind import indicators as ta
from .base import Strategy, build_position, register


@register
class SuperTrend(Strategy):
    name = "supertrend"
    default_params = {"period": 10, "multiplier": 3.0}

    def generate(self, df: pd.DataFrame) -> pd.Series:
        p = self.params
        st = ta.supertrend(
            df["high"], df["low"], df["close"],
            int(p["period"]), float(p["multiplier"]),
        )
        direction = st["direction"]
        zero = pd.Series(0.0, index=df.index)

        # direction crossing above 0 == flip -1 -> +1 ; below 0 == flip +1 -> -1
        long_entry = ta.cross_up(direction, zero)
        short_entry = ta.cross_down(direction, zero)

        # trend-follow: only entries — build_position flips on the opposite entry
        return build_position(df.index, long_entry, short_entry)

    @classmethod
    def param_grid(cls):
        return {
            "period": [7, 10, 14, 20],
            "multiplier": [2.0, 3.0, 4.0],
        }
