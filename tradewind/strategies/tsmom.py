"""Time-series momentum (academic TSMOM) trend follower.

Classic time-series momentum: take a directional view from the sign of the
trailing N-bar return. Long when the lookback return is meaningfully positive,
short when meaningfully negative, and (optionally) flat inside a small deadband
around zero where there is no clear trend. The position is HELD while momentum
keeps its sign — it only flips when momentum crosses to the other side of the
deadband, which keeps signals few and holds long (well suited to 4h swing).

Pure directional intent, fully causal: the N-bar ROC at bar i uses only closes
up to and including bar i.
"""
from __future__ import annotations

import pandas as pd

from tradewind import indicators as ta
from .base import Strategy, build_position, register


@register
class Tsmom(Strategy):
    name = "tsmom"
    # lookback ~ 30 4h bars ~ 5 days; deadband in PERCENT (ta.roc returns pct*100)
    default_params = {"lookback": 30, "deadband_pct": 3.0}

    def generate(self, df: pd.DataFrame) -> pd.Series:
        p = self.params
        lookback = int(p["lookback"])
        band = float(p["deadband_pct"])

        # Trailing N-bar return in percent (causal: close[i] / close[i-lookback] - 1).
        roc = ta.roc(df["close"], lookback)

        # Trend is "up" once momentum clears the upper band, "down" below the lower
        # band; inside the band there is no edge -> revert to flat.
        long_state = roc > band
        short_state = roc < -band

        # Convert the held states into entry/exit events for build_position so the
        # position is carried while the sign persists and only flips on a genuine
        # opposite-side momentum reading.
        long_entry = long_state & ~long_state.shift(1, fill_value=False)
        short_entry = short_state & ~short_state.shift(1, fill_value=False)
        # Leave the trend when momentum falls back inside the deadband (loses sign).
        long_exit = ~long_state
        short_exit = ~short_state

        return build_position(
            df.index, long_entry, short_entry, long_exit, short_exit
        )

    @classmethod
    def param_grid(cls):
        return {
            "lookback": [20, 30, 45, 60],
            "deadband_pct": [1.0, 3.0, 5.0],
        }
