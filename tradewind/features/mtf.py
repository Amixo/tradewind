"""Multi-timeframe features.

Two jobs:
  1. compute_features(df)  -> per-bar indicator columns for one timeframe.
  2. align_htf / mtf_trend -> bring higher-timeframe context onto the primary
     timeframe WITHOUT look-ahead (aligned on bar *close* times, backward asof).
  3. latest_snapshot / mtf_snapshot -> compact dicts for AI prompts and logging.

No-look-ahead alignment: for a primary bar that closes at time T, we may only use
higher-TF bars that have ALSO closed by T. We merge_asof on close-times with
direction='backward' to guarantee that.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from tradewind import indicators as ta

_TF_TD = {
    "1m": "1min", "3m": "3min", "5m": "5min", "15m": "15min", "30m": "30min",
    "1h": "1h", "2h": "2h", "4h": "4h", "8h": "8h", "12h": "12h", "1d": "1D",
}


def tf_timedelta(tf: str) -> pd.Timedelta:
    return pd.Timedelta(_TF_TD.get(tf, tf))


def tf_minutes(tf: str) -> float:
    return tf_timedelta(tf).total_seconds() / 60.0


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """Standard indicator panel for one timeframe (causal, NaN-headed)."""
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
    macd = ta.macd(c)
    bb = ta.bollinger(c, 20, 2.0)
    adx = ta.adx(h, l, c, 14)
    st = ta.supertrend(h, l, c, 10, 3.0)
    sto = ta.stochastic(h, l, c, 14, 3)
    out = pd.DataFrame(index=df.index)
    out["close"] = c
    out["ema9"] = ta.ema(c, 9)
    out["ema21"] = ta.ema(c, 21)
    out["ema50"] = ta.ema(c, 50)
    out["ema200"] = ta.ema(c, 200)
    out["rsi"] = ta.rsi(c, 14)
    out["macd"] = macd["macd"]
    out["macd_signal"] = macd["signal"]
    out["macd_hist"] = macd["hist"]
    out["bb_mid"] = bb["mid"]
    out["bb_upper"] = bb["upper"]
    out["bb_lower"] = bb["lower"]
    out["bb_width"] = bb["width"]
    out["bb_pct_b"] = bb["pct_b"]
    out["atr"] = ta.atr(h, l, c, 14)
    out["atr_pct"] = out["atr"] / c
    out["adx"] = adx["adx"]
    out["plus_di"] = adx["plus_di"]
    out["minus_di"] = adx["minus_di"]
    out["supertrend_dir"] = st["direction"]
    out["stoch_k"] = sto["k"]
    out["stoch_d"] = sto["d"]
    out["vwap"] = ta.vwap(h, l, c, v, 20)
    out["vwap_dev"] = (c - out["vwap"]) / c
    out["ret1"] = c.pct_change()
    out["vol20"] = ta.realized_vol(c, 20)
    return out


def trend_dir(df: pd.DataFrame) -> pd.Series:
    """A robust per-bar trend label in {-1,0,1} for one timeframe.

    Combines EMA50 slope/position, SuperTrend direction and ADX strength.
    """
    c = df["close"]
    ema50 = ta.ema(c, 50)
    ema200 = ta.ema(c, 200)
    st = ta.supertrend(df["high"], df["low"], c, 10, 3.0)["direction"]
    adx = ta.adx(df["high"], df["low"], c, 14)["adx"]
    up = ((c > ema50) & (ema50 > ema200) & (st > 0)).astype(int)
    dn = ((c < ema50) & (ema50 < ema200) & (st < 0)).astype(int)
    raw = up - dn
    # require some directional strength, else 0 (chop)
    raw = raw.where(adx >= 18, 0)
    return raw.fillna(0).astype(np.int8).rename("trend")


def align_htf(primary_index: pd.DatetimeIndex, htf_series: pd.Series, primary_tf: str, htf_tf: str) -> pd.Series:
    """Bring a higher-TF series onto the primary index without look-ahead.

    Aligns on close-times: primary bar closing at T gets the most recent HTF
    bar that has also closed at or before T.
    """
    htf = htf_series.dropna()
    if htf.empty:
        return pd.Series(np.nan, index=primary_index)
    htf_close = pd.DataFrame({"t": htf.index + tf_timedelta(htf_tf), "v": htf.to_numpy()})
    prim = pd.DataFrame({"t": primary_index + tf_timedelta(primary_tf)})
    merged = pd.merge_asof(
        prim.sort_values("t"), htf_close.sort_values("t"), on="t", direction="backward"
    )
    return pd.Series(merged["v"].to_numpy(), index=primary_index, name=htf_series.name)


def mtf_trend(
    frames: Dict[str, pd.DataFrame], primary_tf: str, context_tfs: list
) -> pd.DataFrame:
    """Per-bar trend label of each context TF aligned to the primary index,
    plus a net confluence score in [-1, 1]."""
    primary = frames[primary_tf]
    out = pd.DataFrame(index=primary.index)
    out[f"trend_{primary_tf}"] = trend_dir(primary)
    cols = [f"trend_{primary_tf}"]
    for tf in context_tfs:
        if tf not in frames:
            continue
        t = trend_dir(frames[tf])
        aligned = align_htf(primary.index, t, primary_tf, tf)
        col = f"trend_{tf}"
        out[col] = aligned.fillna(0)
        cols.append(col)
    out["confluence"] = out[cols].mean(axis=1)
    return out


# --------------------------------------------------------------------------- #
# Snapshots for AI / logging
# --------------------------------------------------------------------------- #
def latest_snapshot(df: pd.DataFrame) -> Dict[str, float]:
    """Compact dict of the latest closed-bar indicator readings for one TF."""
    feats = compute_features(df)
    row = feats.iloc[-1]
    keys = [
        "close", "ema9", "ema21", "ema50", "ema200", "rsi",
        "macd", "macd_signal", "macd_hist", "bb_pct_b", "bb_width",
        "atr", "atr_pct", "adx", "plus_di", "minus_di",
        "supertrend_dir", "stoch_k", "stoch_d", "vwap_dev", "vol20",
    ]
    snap = {}
    for k in keys:
        val = row.get(k)
        snap[k] = None if val is None or (isinstance(val, float) and np.isnan(val)) else round(float(val), 6)
    snap["trend"] = int(trend_dir(df).iloc[-1])
    return snap


def mtf_snapshot(frames: Dict[str, pd.DataFrame]) -> Dict[str, Dict[str, float]]:
    return {tf: latest_snapshot(df) for tf, df in frames.items() if len(df) > 200}


def regime_filter(
    signal: pd.Series,
    df: pd.DataFrame,
    adx_min: float = 0.0,
    atr_pct_min: float = 0.0,
    atr_pct_max: float = 1.0,
    adx: pd.Series = None,
    atr_pct: pd.Series = None,
) -> pd.Series:
    """Zero out signals in unfavorable regimes.

    Skips low-ADX chop (where scalps get whipsawed) and bars whose ATR% is too
    low (move too small to clear fees) or implausibly high (news spikes). Pass
    precomputed adx / atr_pct to avoid recompute in a search loop.
    """
    if adx is None:
        adx = ta.adx(df["high"], df["low"], df["close"], 14)["adx"]
    if atr_pct is None:
        atr_pct = ta.atr(df["high"], df["low"], df["close"], 14) / df["close"]
    adx = adx.reindex(signal.index)
    atr_pct = atr_pct.reindex(signal.index)
    ok = (adx >= adx_min) & (atr_pct >= atr_pct_min) & (atr_pct <= atr_pct_max)
    out = signal.copy()
    out[~ok.fillna(False)] = 0
    return out


def confluence_filter(
    signal: pd.Series, confluence: pd.Series, min_align: float = 0.0
) -> pd.Series:
    """Zero out signals that fight the higher-timeframe trend.

    Keep a long only when confluence >  +min_align, a short only when
    confluence < -min_align. This is the multi-timeframe gate that, empirically,
    roughly halves drawdown vs. trading every raw signal.
    """
    conf = confluence.reindex(signal.index).fillna(0.0)
    out = signal.copy()
    out[(signal > 0) & (conf <= min_align)] = 0
    out[(signal < 0) & (conf >= -min_align)] = 0
    return out.astype(signal.dtype if signal.dtype.kind == "i" else "int8")
