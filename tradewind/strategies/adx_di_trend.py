"""ADX / Directional-Movement trend follower.

Enters on a +DI / -DI cross while ADX confirms a strong-enough trend, and exits
on the opposite DI cross. Pure directional-intent (causal target-position) series.
"""
from __future__ import annotations

import pandas as pd

from tradewind import indicators as ta
from .base import Strategy, build_position, register


@register
class AdxDiTrend(Strategy):
    name = "adx_di_trend"
    default_params = {"period": 14, "adx_min": 20.0}

    def generate(self, df: pd.DataFrame) -> pd.Series:
        p = self.params
        adf = ta.adx(df["high"], df["low"], df["close"], int(p["period"]))
        adx = adf["adx"]
        pdi = adf["plus_di"]
        mdi = adf["minus_di"]
        strong = adx >= float(p["adx_min"])

        long_entry = ta.cross_up(pdi, mdi) & strong
        short_entry = ta.cross_down(pdi, mdi) & strong
        # exit the trend as soon as the DI cross reverses (even if ADX blocks re-entry)
        long_exit = ta.cross_down(pdi, mdi)
        short_exit = ta.cross_up(pdi, mdi)

        return build_position(
            df.index, long_entry, short_entry, long_exit, short_exit
        )

    @classmethod
    def param_grid(cls):
        return {
            "period": [10, 14, 20],
            "adx_min": [15.0, 20.0, 25.0],
        }
