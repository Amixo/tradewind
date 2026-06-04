"""Rolling-VWAP mean reversion: fade stretches away from VWAP, exit back at VWAP.

Counter-trend scalp. Measures the relative deviation of price from a rolling
VWAP and fades extreme stretches once they begin to revert, taking profit when
price crosses back through VWAP.
"""
from __future__ import annotations

import pandas as pd

from tradewind import indicators as ta
from .base import Strategy, build_position, register


@register
class VwapReversion(Strategy):
    name = "vwap_reversion"
    default_params = {"period": 20, "band_std": 2.0}

    def generate(self, df: pd.DataFrame) -> pd.Series:
        p = self.params
        close = df["close"]
        period = int(p["period"])

        vwap = ta.vwap(df["high"], df["low"], close, df["volume"], period)
        dev = (close - vwap) / close
        band = float(p["band_std"]) * dev.rolling(period, min_periods=period).std()

        # fade the stretch only once it starts reverting (dev curling back)
        turning_up = dev > dev.shift(1)
        turning_down = dev < dev.shift(1)
        long_entry = (dev < -band) & turning_up
        short_entry = (dev > band) & turning_down
        # take the reversion: exit when price crosses back through VWAP
        long_exit = close >= vwap
        short_exit = close <= vwap

        return build_position(
            df.index, long_entry, short_entry, long_exit, short_exit
        )

    @classmethod
    def param_grid(cls):
        return {
            "period": [14, 20, 30, 50],
            "band_std": [1.5, 2.0, 2.5],
        }
