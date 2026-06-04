"""Z-score mean reversion: fade extremes once the z-score turns back toward 0.

Statistical mean-reversion regime. We standardise close into a rolling z-score and
enter against a stretched move only once it starts curling back (z turning up from
oversold for longs, down from overbought for shorts). We exit when price has
reverted close to the mean (|z| <= exit_z).
"""
from __future__ import annotations

import pandas as pd

from tradewind import indicators as ta
from .base import Strategy, build_position, register


@register
class ZScoreReversion(Strategy):
    name = "zscore_reversion"
    default_params = {"period": 20, "entry_z": 2.0, "exit_z": 0.5}

    def generate(self, df: pd.DataFrame) -> pd.Series:
        p = self.params
        close = df["close"]
        entry_z = float(p["entry_z"])
        exit_z = float(p["exit_z"])

        z = ta.zscore(close, int(p["period"]))
        z_prev = z.shift(1)

        # Fade the extreme only once z is curling back toward the mean.
        long_entry = (z < -entry_z) & (z > z_prev)
        short_entry = (z > entry_z) & (z < z_prev)

        # Exit once reverted toward the mean (|z| <= exit_z).
        long_exit = z >= -exit_z
        short_exit = z <= exit_z

        return build_position(
            df.index, long_entry, short_entry, long_exit, short_exit
        )

    @classmethod
    def param_grid(cls):
        return {
            "period": [14, 20, 30],
            "entry_z": [1.5, 2.0, 2.5],
            "exit_z": [0.0, 0.5, 1.0],
        }
