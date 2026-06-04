"""Heikin-Ashi trend follower (4h swing).

Smooths price into Heikin-Ashi candles, then rides the prevailing HA trend:
go long once `confirm` consecutive HA candles close bullish (HA_close > HA_open)
and short on `confirm` consecutive bearish HA candles. HA candles are computed
strictly causally (HA_open is recursive on the prior HA bar), so the value at
bar i depends only on data up to and including bar i.

Optional EMA regime filter keeps entries aligned with the longer trend, yielding
relatively few, high-quality swing signals. Exits happen by reversal: the held
position flips when the opposite confirmed-HA-streak fires.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from tradewind import indicators as ta
from .base import Strategy, build_position, register


def _heikin_ashi(df: pd.DataFrame) -> pd.DataFrame:
    """Causal Heikin-Ashi OHLC.

    HA_close = (o + h + l + c) / 4
    HA_open[0] = (o[0] + c[0]) / 2
    HA_open[i] = (HA_open[i-1] + HA_close[i-1]) / 2
    HA_high = max(h, HA_open, HA_close)
    HA_low  = min(l, HA_open, HA_close)
    """
    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    n = len(df)

    ha_close = (o + h + low + c) / 4.0
    ha_open = np.empty(n, dtype=float)
    if n > 0:
        ha_open[0] = (o[0] + c[0]) / 2.0
        for i in range(1, n):
            ha_open[i] = (ha_open[i - 1] + ha_close[i - 1]) / 2.0

    ha_high = np.maximum.reduce([h, ha_open, ha_close])
    ha_low = np.minimum.reduce([low, ha_open, ha_close])

    return pd.DataFrame(
        {"open": ha_open, "high": ha_high, "low": ha_low, "close": ha_close},
        index=df.index,
    )


@register
class HeikinTrend(Strategy):
    name = "heikin_trend"
    default_params = {"confirm": 2, "trend_ema": 200}

    def generate(self, df: pd.DataFrame) -> pd.Series:
        p = self.params
        confirm = int(p["confirm"])
        trend_len = int(p["trend_ema"])

        ha = _heikin_ashi(df)
        bull = ha["close"] > ha["open"]
        bear = ha["close"] < ha["open"]

        # `confirm` consecutive bullish / bearish HA candles (causal rolling count)
        bull_streak = (
            bull.rolling(confirm, min_periods=confirm).sum() == confirm
        ).fillna(False)
        bear_streak = (
            bear.rolling(confirm, min_periods=confirm).sum() == confirm
        ).fillna(False)

        # longer-trend regime filter (0 trend_ema disables it)
        if trend_len > 0:
            trend = ta.ema(df["close"], trend_len)
            up_regime = df["close"] > trend
            dn_regime = df["close"] < trend
        else:
            up_regime = pd.Series(True, index=df.index)
            dn_regime = pd.Series(True, index=df.index)

        long_entry = bull_streak & up_regime
        short_entry = bear_streak & dn_regime
        # reverse out as soon as the opposite confirmed streak appears
        long_exit = bear_streak
        short_exit = bull_streak

        return build_position(
            df.index, long_entry, short_entry, long_exit, short_exit
        )

    @classmethod
    def param_grid(cls):
        return {
            "confirm": [2, 3, 4],
            "trend_ema": [0, 100, 200],
        }
