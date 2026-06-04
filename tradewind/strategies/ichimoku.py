"""Ichimoku Kinko Hyo trend follower.

Classic Ichimoku cloud trend logic adapted to be strictly causal. We build the
Tenkan-sen (conversion) and Kijun-sen (base) from rolling high/low midpoints, and
the two leading spans (Senkou A/B). In the usual chart the cloud is plotted 26
bars into the FUTURE, but for trading we only ever read cloud values that are
already known: the leading-span value displayed at bar ``i`` was computed from
the bar ``i - shift`` data, so we use ``senkou.shift(shift)`` (a PAST-derived
value). We never use ``.shift(-k)`` / the forward projection as a future value.

Long when close is above the (known) cloud and Tenkan > Kijun; short when close
is below the cloud and Tenkan < Kijun. Trend-follow flips on the opposite signal
and exits to flat when price re-enters/crosses back through the cloud.
"""
from __future__ import annotations

import pandas as pd

from .base import Strategy, build_position, register


def _donchian_mid(high: pd.Series, low: pd.Series, period: int) -> pd.Series:
    """Midpoint of the rolling highest-high / lowest-low over ``period`` bars."""
    hh = high.rolling(period).max()
    ll = low.rolling(period).min()
    return (hh + ll) / 2.0


@register
class Ichimoku(Strategy):
    name = "ichimoku"
    default_params = {
        "tenkan": 9,
        "kijun": 26,
        "senkou_b": 52,
        "shift": 26,
    }

    def generate(self, df: pd.DataFrame) -> pd.Series:
        p = self.params
        high, low, close = df["high"], df["low"], df["close"]

        t = int(p["tenkan"])
        k = int(p["kijun"])
        sb = int(p["senkou_b"])
        shift = int(p["shift"])

        # Conversion / base lines (causal: rolling over past bars only).
        tenkan = _donchian_mid(high, low, t)
        kijun = _donchian_mid(high, low, k)

        # Leading spans in their "raw" (un-projected) form, computed from bars
        # up to and including i. On a chart these would be plotted `shift` bars
        # ahead; to stay causal we instead read the value that was ALREADY
        # projected to bar i, i.e. the raw span as of `shift` bars ago.
        senkou_a_raw = (tenkan + kijun) / 2.0
        senkou_b_raw = _donchian_mid(high, low, sb)

        # Cloud values KNOWN at bar i (derived strictly from bars <= i - shift).
        span_a = senkou_a_raw.shift(shift)
        span_b = senkou_b_raw.shift(shift)
        cloud_top = pd.concat([span_a, span_b], axis=1).max(axis=1)
        cloud_bot = pd.concat([span_a, span_b], axis=1).min(axis=1)

        above_cloud = close > cloud_top
        below_cloud = close < cloud_bot
        bull_tk = tenkan > kijun
        bear_tk = tenkan < kijun

        long_entry = above_cloud & bull_tk
        short_entry = below_cloud & bear_tk

        # Exit a trend when price falls back into / through the cloud, or the
        # Tenkan/Kijun relationship flips against the position.
        long_exit = (close < cloud_top) | bear_tk
        short_exit = (close > cloud_bot) | bull_tk

        return build_position(
            df.index, long_entry, short_entry, long_exit, short_exit
        )

    @classmethod
    def param_grid(cls):
        return {
            "tenkan": [9, 12],
            "kijun": [26, 34],
            "senkou_b": [52, 60],
            "shift": [26],
        }
