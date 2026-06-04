"""Turtle / Donchian breakout system (classic 55/20 channels).

The original Turtle trading system: enter on a break of the long entry channel
and trail out on the opposite side of a shorter exit channel. All channels are
computed from past bars and shifted by one (`.shift(1)`) so the breakout/exit
level a bar reacts to is fully known before that bar opens — causal, no
look-ahead. Distinct from `donchian_breakout` (20/10) by using the longer
55-bar entry channel and a 20-bar exit channel for slower, higher-quality
4h swing signals.
"""
from __future__ import annotations

import pandas as pd

from tradewind import indicators as ta
from .base import Strategy, build_position, register


@register
class Turtle(Strategy):
    name = "turtle"
    default_params = {"entry_period": 55, "exit_period": 20}

    def generate(self, df: pd.DataFrame) -> pd.Series:
        p = self.params
        high, low, close = df["high"], df["low"], df["close"]

        # Long entry channel (slow, e.g. 55 bars) — prior-bar bands only.
        entry = ta.donchian(high, low, int(p["entry_period"]))
        entry_upper_prev = entry["upper"].shift(1)
        entry_lower_prev = entry["lower"].shift(1)

        # Faster exit channel (e.g. 20 bars) — opposite band trails us out.
        ex = ta.donchian(high, low, int(p["exit_period"]))
        exit_upper_prev = ex["upper"].shift(1)
        exit_lower_prev = ex["lower"].shift(1)

        long_entry = close > entry_upper_prev
        short_entry = close < entry_lower_prev
        # Exit a long when price breaks the shorter channel's lower band;
        # exit a short when it breaks the shorter channel's upper band.
        long_exit = close < exit_lower_prev
        short_exit = close > exit_upper_prev

        return build_position(
            df.index, long_entry, short_entry, long_exit, short_exit
        )

    @classmethod
    def param_grid(cls):
        return {
            "entry_period": [40, 55, 70],
            "exit_period": [15, 20, 25],
        }
