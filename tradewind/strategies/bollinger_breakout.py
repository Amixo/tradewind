"""Bollinger band breakout with a squeeze pre-condition (volatility breakout).

Wait for a low-volatility "squeeze" (band width in its lower rolling quantile),
then trade the breakout: long when close crosses above the upper band, short when
close crosses below the lower band. Exit on mean reversion back to the mid band.
All decisions use only data up to and including the current bar (causal).
"""
from __future__ import annotations

import pandas as pd

from tradewind import indicators as ta
from .base import Strategy, build_position, register


@register
class BollingerBreakout(Strategy):
    name = "bollinger_breakout"
    default_params = {
        "period": 20,
        "std": 2.0,
        "squeeze_lookback": 100,
        "squeeze_q": 0.25,
        "recent": 6,
    }

    def generate(self, df: pd.DataFrame) -> pd.Series:
        p = self.params
        close = df["close"]
        bb = ta.bollinger(close, int(p["period"]), float(p["std"]))
        upper, lower, mid, width = bb["upper"], bb["lower"], bb["mid"], bb["width"]

        # Squeeze: band width sits in the lower quantile of its recent history.
        lookback = int(p["squeeze_lookback"])
        thresh = width.rolling(lookback, min_periods=lookback).quantile(
            float(p["squeeze_q"])
        )
        squeeze = width <= thresh
        # A breakout qualifies if a squeeze occurred within the last `recent` bars.
        recent_squeeze = (
            squeeze.rolling(int(p["recent"]), min_periods=1).max().fillna(0).astype(bool)
        )

        long_entry = recent_squeeze & ta.cross_up(close, upper)
        short_entry = recent_squeeze & ta.cross_down(close, lower)
        # Exit on mean reversion back through the mid band.
        long_exit = close < mid
        short_exit = close > mid

        return build_position(
            df.index, long_entry, short_entry, long_exit, short_exit
        )

    @classmethod
    def param_grid(cls):
        return {
            "period": [20, 26, 34],
            "std": [2.0, 2.5],
            "squeeze_lookback": [60, 100, 150],
            "squeeze_q": [0.2, 0.25, 0.35],
            "recent": [3, 6, 10],
        }
