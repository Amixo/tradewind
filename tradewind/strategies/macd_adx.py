"""MACD + ADX/DI dual-confirm trend follower (4h swing).

Enters on a *triple* confirmation — MACD line above/below its signal, the
matching directional-movement line in front (+DI>-DI for longs, -DI>+DI for
shorts), and ADX above a minimum so we only trade when an actual trend exists.
Once in a position we hold it (a held trend-follow state) and exit only when the
MACD line crosses back through its signal (the core trend relationship flips).
The ADX gate filters *entries*; it never forces an exit, so a temporarily
weakening but still-aligned trend is given room to breathe.

Pure directional-intent: the value at bar i uses only data up to bar i.
"""
from __future__ import annotations

import pandas as pd

from tradewind import indicators as ta
from .base import Strategy, build_position, register


@register
class MacdAdx(Strategy):
    name = "macd_adx"
    default_params = {
        "fast": 12,
        "slow": 26,
        "signal": 9,
        "adx_period": 14,
        "adx_min": 22.0,
    }

    def generate(self, df: pd.DataFrame) -> pd.Series:
        p = self.params
        c = df["close"]

        m = ta.macd(c, int(p["fast"]), int(p["slow"]), int(p["signal"]))
        macd_line = m["macd"]
        sig_line = m["signal"]

        adf = ta.adx(df["high"], df["low"], df["close"], int(p["adx_period"]))
        adx = adf["adx"]
        pdi = adf["plus_di"]
        mdi = adf["minus_di"]

        macd_up = macd_line > sig_line
        macd_dn = macd_line < sig_line
        strong = adx >= float(p["adx_min"])

        # Triple-confirm entries: MACD relationship + DI alignment + trend strength.
        long_entry = macd_up & (pdi > mdi) & strong
        short_entry = macd_dn & (mdi > pdi) & strong

        # Exit the moment the MACD relationship flips against the held side, even
        # if ADX has since dropped below threshold (so re-entry is blocked).
        long_exit = macd_dn
        short_exit = macd_up

        return build_position(
            df.index, long_entry, short_entry, long_exit, short_exit
        )

    @classmethod
    def param_grid(cls):
        return {
            "fast": [8, 12],
            "slow": [21, 26],
            "signal": [9],
            "adx_period": [14, 20],
            "adx_min": [18.0, 22.0, 26.0],
        }
