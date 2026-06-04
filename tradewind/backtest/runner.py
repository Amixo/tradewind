"""Reusable backtest harness shared by the CLI, optimizer and live selection.

Holds the prepared multi-timeframe context (primary frame, confluence series,
precomputed ATR, engine config) and evaluates a strategy+params over the full
sample or an index window (for walk-forward) — applying the MTF confluence gate
when enabled. Signals are computed causally on the FULL frame and sliced, which
preserves indicator warmup across walk-forward folds.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

import pandas as pd

from tradewind import indicators as ta
from tradewind.features.mtf import mtf_trend, confluence_filter, regime_filter, tf_minutes
from tradewind.features.trade_features import maturity_filter, ema50_200_spread
from tradewind.strategies import get_strategy
from .engine import EngineConfig, BacktestResult, run_backtest


@dataclass
class BacktestContext:
    df: pd.DataFrame
    confluence: pd.Series
    atr: pd.Series
    ec: EngineConfig
    primary_tf: str
    use_confluence: bool = True
    confluence_min: float = 0.0
    adx: pd.Series = None
    atr_pct: pd.Series = None
    adx_min: float = 0.0
    atr_pct_min: float = 0.0
    atr_pct_max: float = 1.0
    ema50_200: pd.Series = None
    meta_filter: bool = False
    meta_min: float = -0.0514
    meta_max: float = 1.0


def build_context(
    cfg,
    frames: Dict[str, pd.DataFrame],
    primary_tf: Optional[str] = None,
    context_tfs: Optional[List[str]] = None,
) -> BacktestContext:
    primary_tf = primary_tf or cfg.data.primary_timeframe
    context_tfs = context_tfs or cfg.data.context_timeframes
    df = frames[primary_tf]
    conf = (
        mtf_trend(frames, primary_tf, context_tfs)["confluence"]
        .reindex(df.index)
        .fillna(0.0)
    )
    ec = EngineConfig.from_config(cfg, bar_minutes=tf_minutes(primary_tf))
    ec.maker_entries = cfg.execution.post_only
    atr = ta.atr(df["high"], df["low"], df["close"], ec.atr_period)
    atr_pct = atr / df["close"]
    adx = ta.adx(df["high"], df["low"], df["close"], 14)["adx"]
    return BacktestContext(
        df=df,
        confluence=conf,
        atr=atr,
        ec=ec,
        primary_tf=primary_tf,
        use_confluence=cfg.signals.use_confluence,
        confluence_min=cfg.signals.confluence_min,
        adx=adx,
        atr_pct=atr_pct,
        adx_min=cfg.signals.adx_min,
        atr_pct_min=cfg.signals.atr_pct_min,
        atr_pct_max=cfg.signals.atr_pct_max,
        ema50_200=ema50_200_spread(df),
        meta_filter=getattr(cfg.signals, "meta_filter", False),
        meta_min=getattr(cfg.signals, "meta_ema50_200_min", -0.0514),
        meta_max=getattr(cfg.signals, "meta_ema50_200_max", 1.0),
    )


def make_signal(ctx: BacktestContext, name: str, params: Optional[dict] = None) -> pd.Series:
    sig = get_strategy(name, **(params or {})).generate(ctx.df)
    if ctx.use_confluence:
        sig = confluence_filter(sig, ctx.confluence, ctx.confluence_min)
    if ctx.adx_min > 0 or ctx.atr_pct_min > 0 or ctx.atr_pct_max < 1.0:
        sig = regime_filter(sig, ctx.df, ctx.adx_min, ctx.atr_pct_min, ctx.atr_pct_max,
                            adx=ctx.adx, atr_pct=ctx.atr_pct)
    if ctx.meta_filter and ctx.ema50_200 is not None:
        sig = maturity_filter(sig, ctx.ema50_200, ctx.meta_min, ctx.meta_max)
    return sig


def evaluate(
    ctx: BacktestContext,
    name: str,
    params: Optional[dict] = None,
    window: Optional[Tuple[int, int]] = None,
    ec: Optional[EngineConfig] = None,
    signal: Optional[pd.Series] = None,
) -> BacktestResult:
    """Backtest `name`(params) over the full sample or an index window."""
    ec = ec or ctx.ec
    sig = signal if signal is not None else make_signal(ctx, name, params)
    if window is None:
        df, s, a = ctx.df, sig, ctx.atr
    else:
        lo, hi = window
        df, s, a = ctx.df.iloc[lo:hi], sig.iloc[lo:hi], ctx.atr.iloc[lo:hi]
    return run_backtest(df, s, ec, atr=a, strategy_name=name, params=params or {})


def engine_with(ec: EngineConfig, **overrides) -> EngineConfig:
    return replace(ec, **overrides)
