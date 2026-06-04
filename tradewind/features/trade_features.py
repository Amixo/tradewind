"""Meta-labeling: per-trade entry features + the learned loss-avoidance filter.

`feature_panel` builds the causal entry-feature panel used to learn (via
scripts/build_trades.py + the meta-labeling study) which trades to avoid.

`maturity_filter` is the deployed, out-of-sample-validated result: skip entries
where the trend is OVER-EXTENDED (EMA50 stretched too far from EMA200) — those are
where trend-followers get caught buying tops / shorting bottoms. Held-out it lifted
adx_di_trend from +12.8% to +25% while LOWERING drawdown (8.6% -> 6.4%).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from tradewind import indicators as ta
from .mtf import compute_features

# feature columns produced by feature_panel (+ side-relative ones added per-trade)
PANEL_COLS = [
    "adx", "plus_di", "minus_di", "di_diff", "atr_pct", "rsi", "macd_hist_n",
    "stoch_k", "stoch_d", "bb_pct_b", "bb_width", "ema20_dev", "ema50_dev",
    "ema200_dev", "ema50_200", "supertrend_dir", "vwap_dev", "vol20", "dist_hi",
    "dist_lo", "ret5", "ret10", "confluence", "trend_1d", "dow",
]


def ema50_200_spread(df: pd.DataFrame) -> pd.Series:
    """EMA50/EMA200 - 1 (trend-maturity proxy; deeply negative = stretched downtrend)."""
    c = df["close"]
    return ta.ema(c, 50) / ta.ema(c, 200).where(lambda x: x != 0) - 1


def feature_panel(df: pd.DataFrame, confluence: pd.Series, trend_1d: pd.Series) -> pd.DataFrame:
    c, h, l = df["close"], df["high"], df["low"]
    f = compute_features(df)
    p = pd.DataFrame(index=df.index)
    p["adx"] = f["adx"]; p["plus_di"] = f["plus_di"]; p["minus_di"] = f["minus_di"]
    p["di_diff"] = f["plus_di"] - f["minus_di"]
    p["atr_pct"] = f["atr_pct"]; p["rsi"] = f["rsi"]
    p["macd_hist_n"] = f["macd_hist"] / c
    p["stoch_k"] = f["stoch_k"]; p["stoch_d"] = f["stoch_d"]
    p["bb_pct_b"] = f["bb_pct_b"]; p["bb_width"] = f["bb_width"]
    p["ema20_dev"] = c / f["ema9"].where(f["ema9"] != 0) - 1
    p["ema50_dev"] = c / f["ema50"].where(f["ema50"] != 0) - 1
    p["ema200_dev"] = c / f["ema200"].where(f["ema200"] != 0) - 1
    p["ema50_200"] = f["ema50"] / f["ema200"].where(f["ema200"] != 0) - 1
    p["supertrend_dir"] = f["supertrend_dir"]; p["vwap_dev"] = f["vwap_dev"]
    p["vol20"] = f["vol20"]
    dc = ta.donchian(h, l, 20)
    p["dist_hi"] = (c - dc["upper"]) / c
    p["dist_lo"] = (c - dc["lower"]) / c
    p["ret5"] = c.pct_change(5); p["ret10"] = c.pct_change(10)
    p["confluence"] = confluence.reindex(df.index)
    p["trend_1d"] = trend_1d.reindex(df.index)
    p["dow"] = df.index.dayofweek
    return p


def side_relative(prow: dict, side: int) -> dict:
    """Add the side-relative ("in favor") features for a candidate entry of `side`."""
    g = prow.get
    return {
        "favor_di": side * g("di_diff", 0), "favor_ema50": side * g("ema50_dev", 0),
        "favor_ema200": side * g("ema200_dev", 0), "favor_macd": side * g("macd_hist_n", 0),
        "favor_1d": side * g("trend_1d", 0), "favor_conf": side * g("confluence", 0),
        "favor_st": side * g("supertrend_dir", 0), "stoch_extreme": side * (g("stoch_k", 50) - 50),
    }


def maturity_filter(
    signal: pd.Series, ema50_200: pd.Series, lo: float = -0.0514, hi: float = 1.0
) -> pd.Series:
    """Per-ENTRY meta-filter: skip a signal run whose entry (decision) bar has
    ema50_200 outside [lo, hi] — i.e. the trend is over-extended. Holds-then-skips
    the whole run (meta-labeling semantics: decide at entry, then let it run)."""
    s = signal.to_numpy()
    ev = ema50_200.reindex(signal.index).to_numpy()
    out = s.copy()
    run_dir, skip = 0, False
    for i in range(len(s)):
        d = s[i]
        if d != run_dir:
            run_dir = d
            skip = False
            if d != 0:
                v = ev[i - 1] if i > 0 else ev[i]   # decision bar = bar before entry
                if not (np.isfinite(v) and lo <= v <= hi):
                    skip = True
        if run_dir != 0 and skip:
            out[i] = 0
    return pd.Series(out, index=signal.index, name="signal").astype(signal.dtype)
