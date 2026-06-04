"""EMA ribbon: hold a position while a stack of EMAs is monotonically aligned.

Trend-alignment regime. Compute EMAs of periods [e1..e5] (fast->slow). When they
fan out bullishly (e1>e2>e3>e4>e5) and price leads above the fastest, target long;
when they fan out bearishly (e1<e2<e3<e4<e5) and price is below the fastest, target
short; otherwise flat. The position is held for the whole duration of the stack.
"""
from __future__ import annotations

import pandas as pd

from tradewind import indicators as ta
from .base import Strategy, clean_signal, register


@register
class EmaRibbon(Strategy):
    name = "ema_ribbon"
    default_params = {"e1": 8, "e2": 13, "e3": 21, "e4": 34, "e5": 55}

    def generate(self, df: pd.DataFrame) -> pd.Series:
        p = self.params
        close = df["close"]
        e1 = ta.ema(close, int(p["e1"]))
        e2 = ta.ema(close, int(p["e2"]))
        e3 = ta.ema(close, int(p["e3"]))
        e4 = ta.ema(close, int(p["e4"]))
        e5 = ta.ema(close, int(p["e5"]))

        bull = (e1 > e2) & (e2 > e3) & (e3 > e4) & (e4 > e5) & (close > e1)
        bear = (e1 < e2) & (e2 < e3) & (e3 < e4) & (e4 < e5) & (close < e1)

        sig = bull.astype(int) - bear.astype(int)
        return clean_signal(sig, df.index)

    @classmethod
    def param_grid(cls):
        return {
            "e1": [5, 8, 10],
            "e2": [13, 15],
            "e3": [21, 25],
            "e4": [34, 40],
            "e5": [55, 65],
        }
