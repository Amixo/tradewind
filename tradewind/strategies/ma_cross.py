"""Classic dual moving-average trend follower (4h swing).

Goes long when a medium MA sits above a slow MA *and* price is above the slow MA;
short on the mirror condition. An optional ADX filter suppresses entries during
chop. The trend is held continuously and only flips on the opposite cross — giving
few, high-quality swing signals. Distinct from `ema_trend` (9/21/200 fast/slow +
long trend filter); this is a pure medium/slow dual-MA regime (default EMA21/55).
"""
from __future__ import annotations

import pandas as pd

from tradewind import indicators as ta
from .base import Strategy, build_position, register


@register
class MaCross(Strategy):
    name = "ma_cross"
    default_params = {"medium": 21, "slow": 55, "adx_min": 18.0, "ma": "ema"}

    def generate(self, df: pd.DataFrame) -> pd.Series:
        p = self.params
        close = df["close"]
        ma_fn = ta.sma if str(p["ma"]).lower() == "sma" else ta.ema
        medium = ma_fn(close, int(p["medium"]))
        slow = ma_fn(close, int(p["slow"]))

        adx = ta.adx(df["high"], df["low"], close)["adx"]
        strong = adx >= float(p["adx_min"])

        # Held regime: medium MA stacked above/below slow MA and confirmed by price.
        bull = (medium > slow) & (close > slow)
        bear = (medium < slow) & (close < slow)

        # Enter only on the freshly-formed regime so we act on the cross, not every
        # bar — combined with the ADX filter for quality. build_position then holds
        # the trend and flips on the opposite entry.
        long_entry = bull & (~bull.shift(1).fillna(False)) & strong
        short_entry = bear & (~bear.shift(1).fillna(False)) & strong

        # Leave the trend the moment the MA regime breaks, even if ADX blocks a flip.
        long_exit = ta.cross_down(medium, slow)
        short_exit = ta.cross_up(medium, slow)

        return build_position(
            df.index, long_entry, short_entry, long_exit, short_exit
        )

    @classmethod
    def param_grid(cls):
        return {
            "medium": [13, 21, 34],
            "slow": [50, 55, 89],
            "adx_min": [0.0, 18.0, 22.0],
            "ma": ["ema", "sma"],
        }
