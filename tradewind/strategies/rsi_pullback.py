"""Trend + RSI pullback swing strategy (4h).

Buy the dip in an uptrend, sell the rip in a downtrend.

Trend is defined by a fast/slow EMA stack (EMA50 > EMA200 => uptrend, and the
inverse => downtrend). Within a confirmed uptrend we wait for RSI to wash out
below an oversold-ish threshold (~40) and then *turn back up* (cross_up) — a
classic pullback-resumption entry. The mirror image holds for downtrends. A
position is held until the trend flips or RSI prints the opposite extreme
(overbought for longs, oversold for shorts), which is where pullback trades
typically give back their edge.

Pure causal directional intent — every bar uses only data up to that bar.
"""
from __future__ import annotations

import pandas as pd

from tradewind import indicators as ta
from .base import Strategy, build_position, register


@register
class RsiPullback(Strategy):
    name = "rsi_pullback"
    default_params = {
        "fast": 50,
        "slow": 200,
        "rsi_period": 14,
        "rsi_buy": 40.0,     # uptrend: enter long when RSI turns up through this
        "rsi_sell": 60.0,    # downtrend: enter short when RSI turns down through this
        "rsi_exit_hi": 70.0,  # long exit when RSI reaches overbought
        "rsi_exit_lo": 30.0,  # short exit when RSI reaches oversold
    }

    def generate(self, df: pd.DataFrame) -> pd.Series:
        p = self.params
        c = df["close"]

        ema_fast = ta.ema(c, int(p["fast"]))
        ema_slow = ta.ema(c, int(p["slow"]))
        rsi = ta.rsi(c, int(p["rsi_period"]))

        uptrend = ema_fast > ema_slow
        downtrend = ema_fast < ema_slow

        # Constant threshold series so cross_up/cross_down (which .shift their
        # args) work against a level rather than a bare scalar.
        buy_lvl = pd.Series(float(p["rsi_buy"]), index=df.index)
        sell_lvl = pd.Series(float(p["rsi_sell"]), index=df.index)

        # Pullback-resumption: RSI dipped below the level then turns back up
        # (long) / popped above then turns back down (short), gated by trend.
        long_entry = uptrend & ta.cross_up(rsi, buy_lvl)
        short_entry = downtrend & ta.cross_down(rsi, sell_lvl)

        # Exit when the trend flips, or RSI tags the opposite extreme.
        long_exit = (~uptrend) | (rsi >= float(p["rsi_exit_hi"]))
        short_exit = (~downtrend) | (rsi <= float(p["rsi_exit_lo"]))

        return build_position(
            df.index,
            long_entry=long_entry,
            short_entry=short_entry,
            long_exit=long_exit,
            short_exit=short_exit,
        )

    @classmethod
    def param_grid(cls):
        return {
            "fast": [50, 100],
            "slow": [150, 200],
            "rsi_period": [14, 21],
            "rsi_buy": [35.0, 40.0, 45.0],
            "rsi_sell": [55.0, 60.0, 65.0],
        }
