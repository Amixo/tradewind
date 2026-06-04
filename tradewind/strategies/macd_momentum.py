"""MACD momentum continuation: trade the histogram's zero-line crossings.

Go long when the MACD histogram crosses above zero while the MACD line leads its
signal (momentum turning up); go short on the mirror condition. An optional filter
requires the MACD line itself to sit on the correct side of zero. Positions are
exited on the opposite histogram zero-cross.
"""
from __future__ import annotations

import pandas as pd

from tradewind import indicators as ta
from .base import Strategy, build_position, register


@register
class MacdMomentum(Strategy):
    name = "macd_momentum"
    default_params = {
        "fast": 12,
        "slow": 26,
        "signal": 9,
        "require_zero_side": True,
    }

    def generate(self, df: pd.DataFrame) -> pd.Series:
        p = self.params
        close = df["close"]
        m = ta.macd(close, int(p["fast"]), int(p["slow"]), int(p["signal"]))
        macd_line, signal_line, hist = m["macd"], m["signal"], m["hist"]
        zero = pd.Series(0.0, index=df.index)

        hist_up = ta.cross_up(hist, zero)
        hist_dn = ta.cross_down(hist, zero)

        long_entry = hist_up & (macd_line > signal_line)
        short_entry = hist_dn & (macd_line < signal_line)
        if bool(p["require_zero_side"]):
            long_entry = long_entry & (macd_line > 0.0)
            short_entry = short_entry & (macd_line < 0.0)

        # exit on the opposite histogram zero-cross (even if re-entry is filtered)
        long_exit = hist_dn
        short_exit = hist_up

        return build_position(
            df.index, long_entry, short_entry, long_exit, short_exit
        )

    @classmethod
    def param_grid(cls):
        return {
            "fast": [8, 12],
            "slow": [21, 26],
            "signal": [9, 12],
            "require_zero_side": [True, False],
        }
