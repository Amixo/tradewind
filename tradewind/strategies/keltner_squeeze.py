"""TTM-squeeze release scalper: trade the momentum direction when a Bollinger/Keltner
volatility squeeze fires off.

Compression ("squeeze on") is when the Bollinger Bands sit entirely inside the
Keltner Channel. The trade is taken on the bar the squeeze RELEASES (was on the
prior bar, off now), in the direction of momentum (close vs an EMA). The position
is held until momentum flips against it.
"""
from __future__ import annotations

import pandas as pd

from tradewind import indicators as ta
from .base import Strategy, build_position, register


@register
class KeltnerSqueeze(Strategy):
    name = "keltner_squeeze"
    default_params = {
        "bb_period": 20,
        "bb_std": 2.0,
        "kc_ema": 20,
        "kc_atr": 10,
        "kc_mult": 1.5,
        "mom_ema": 20,
    }

    def generate(self, df: pd.DataFrame) -> pd.Series:
        p = self.params
        high, low, close = df["high"], df["low"], df["close"]

        bb = ta.bollinger(close, int(p["bb_period"]), float(p["bb_std"]))
        kc = ta.keltner(
            high, low, close,
            int(p["kc_ema"]), int(p["kc_atr"]), float(p["kc_mult"]),
        )

        # BB inside KC == volatility compression.
        squeeze_on = (bb["lower"] > kc["lower"]) & (bb["upper"] < kc["upper"])
        squeeze_on = squeeze_on.fillna(False)
        # Release: was squeezed on the prior bar, no longer squeezed now (causal).
        release = squeeze_on.shift(1).fillna(False) & (~squeeze_on)

        # Momentum direction: price vs EMA.
        momentum = close - ta.ema(close, int(p["mom_ema"]))
        mom_up = momentum > 0
        mom_dn = momentum < 0

        long_entry = release & mom_up
        short_entry = release & mom_dn
        # Exit when momentum flips against the position.
        long_exit = mom_dn
        short_exit = mom_up

        return build_position(
            df.index, long_entry, short_entry, long_exit, short_exit
        )

    @classmethod
    def param_grid(cls):
        return {
            "bb_period": [20],
            "bb_std": [1.5, 2.0],
            "kc_atr": [10, 20],
            "kc_mult": [1.5, 2.0],
            "mom_ema": [12, 20, 34],
        }
