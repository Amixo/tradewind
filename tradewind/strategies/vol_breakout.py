"""Volatility (ATR) breakout trend follower.

Goes long when price breaks out above the prior close by a multiple of ATR and
short on the symmetric downside break. The breakout level is built from the
prior bar's close and prior bar's ATR (`.shift(1)`), so the trigger a bar reacts
to is fully known before that bar opens — causal, no look-ahead. The position is
held and simply flips on the opposite breakout (a reversal implicitly closes the
prior trade, mimicking a chandelier/ATR reversal stop), favouring few, high-
quality swing signals on the 4h timeframe.
"""
from __future__ import annotations

import pandas as pd

from tradewind import indicators as ta
from .base import Strategy, build_position, register


@register
class VolBreakout(Strategy):
    name = "vol_breakout"
    default_params = {"atr_period": 14, "k": 1.2}

    def generate(self, df: pd.DataFrame) -> pd.Series:
        p = self.params
        high, low, close = df["high"], df["low"], df["close"]

        atr = ta.atr(high, low, close, int(p["atr_period"]))
        prev_close = close.shift(1)
        prev_atr = atr.shift(1)
        band = float(p["k"]) * prev_atr

        # Breakout levels are entirely known before the current bar (all shifted).
        long_entry = close > (prev_close + band)
        short_entry = close < (prev_close - band)

        # Pure trend-follow: no separate exits — the held position flips on the
        # opposite breakout (reversal acts as the ATR/chandelier stop).
        return build_position(df.index, long_entry, short_entry)

    @classmethod
    def param_grid(cls):
        return {
            "atr_period": [10, 14, 20],
            "k": [1.0, 1.2, 1.5],
        }
