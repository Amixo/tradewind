"""Donchian channel breakout: enter on a break of the prior-bar channel.

Breakout regime. The channel is computed from past highs/lows and shifted by one
bar (`upper_prev`/`lower_prev`) so the breakout level a bar reacts to is fully
known before that bar — causal, no look-ahead. A faster exit channel trails the
position out symmetrically.
"""
from __future__ import annotations

import pandas as pd

from tradewind import indicators as ta
from .base import Strategy, build_position, register


@register
class DonchianBreakout(Strategy):
    name = "donchian_breakout"
    default_params = {"period": 20, "exit_period": 10}

    def generate(self, df: pd.DataFrame) -> pd.Series:
        p = self.params
        high, low, close = df["high"], df["low"], df["close"]

        dc = ta.donchian(high, low, int(p["period"]))
        upper_prev = dc["upper"].shift(1)
        lower_prev = dc["lower"].shift(1)

        ex = ta.donchian(high, low, int(p["exit_period"]))
        exit_upper_prev = ex["upper"].shift(1)
        exit_lower_prev = ex["lower"].shift(1)

        long_entry = close > upper_prev
        short_entry = close < lower_prev
        long_exit = close < exit_lower_prev
        short_exit = close > exit_upper_prev

        return build_position(
            df.index, long_entry, short_entry, long_exit, short_exit
        )

    @classmethod
    def param_grid(cls):
        return {
            "period": [20, 30, 55],
            "exit_period": [5, 10, 20],
        }
