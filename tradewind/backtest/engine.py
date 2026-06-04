"""Event-style backtest engine for long/short perpetual scalping.

Execution model (NO look-ahead):
    * A strategy emits a target-position signal in {-1,0,1} decided at each bar's
      CLOSE.  The engine acts on signal[t-1] at the OPEN of bar t.
    * ATR-based stop / take-profit are sized from ATR known at the decision bar
      (t-1) and checked INTRABAR against bar t's high/low.
    * Tie-break: if both stop and target are touchable within one bar, the STOP
      is assumed to fill first (conservative).

Costs modeled: taker fees (per side), slippage (bps, against us on market fills),
hourly funding on open notional, leverage cap, min-notional + size-step rounding,
and a maintenance-margin liquidation backstop.

Position sizing: risk_per_trade_pct of current equity divided by the stop distance,
then capped by leverage / max-notional and rounded to the exchange size step.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from tradewind import indicators as ta


# --------------------------------------------------------------------------- #
@dataclass
class EngineConfig:
    initial_equity: float = 1000.0
    fee_taker: float = 0.00045
    fee_maker: float = 0.00015
    slippage_bps: float = 1.5
    leverage: int = 3
    allow_short: bool = True
    risk_per_trade_pct: float = 1.0
    atr_period: int = 14
    atr_stop_mult: float = 1.5
    reward_risk: float = 1.8
    use_trailing: bool = True
    trailing_atr_mult: float = 1.2
    size_step: float = 0.00001
    tick_size: float = 1.0
    min_notional: float = 10.0
    max_leverage: int = 5
    max_position_notional_pct: float = 100.0
    # --- advanced risk-budget sizing ---
    dd_risk_sensitivity: float = 0.0   # >0: cut risk as drawdown deepens (anti-martingale)
    dd_risk_floor: float = 0.4         # never scale risk below this fraction of base
    target_atr_pct: float = 0.0        # >0: vol-target — scale risk toward this ATR%/price
    vol_scale_floor: float = 0.5
    vol_scale_cap: float = 2.0
    funding_hourly: float = 0.0      # avg funding rate per hour; long pays if > 0
    bar_minutes: float = 5.0
    maintenance_margin: float = 0.005
    stop_first_on_ambiguous: bool = True
    maker_entries: bool = False      # post-only entry model: maker fee, no entry slippage

    @classmethod
    def from_config(cls, cfg, bar_minutes: float) -> "EngineConfig":
        b, r, ex = cfg.backtest, cfg.risk, cfg.exchange
        return cls(
            initial_equity=b.initial_equity,
            fee_taker=b.fee_taker,
            fee_maker=b.fee_maker,
            slippage_bps=b.slippage_bps,
            leverage=min(b.leverage, r.max_leverage),
            allow_short=b.allow_short,
            risk_per_trade_pct=r.risk_per_trade_pct,
            atr_stop_mult=r.atr_stop_mult,
            reward_risk=r.reward_risk,
            use_trailing=r.use_trailing_stop,
            trailing_atr_mult=r.trailing_atr_mult,
            size_step=ex.size_step,
            tick_size=ex.tick_size,
            min_notional=ex.min_notional,
            max_leverage=r.max_leverage,
            max_position_notional_pct=r.max_position_notional_pct,
            funding_hourly=(b.avg_funding_hourly if b.funding_enabled else 0.0),
            bar_minutes=bar_minutes,
            dd_risk_sensitivity=getattr(r, "dd_risk_sensitivity", 0.0),
            dd_risk_floor=getattr(r, "dd_risk_floor", 0.4),
            target_atr_pct=getattr(r, "target_atr_pct", 0.0),
        )


@dataclass
class Trade:
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    side: int                 # +1 long, -1 short
    entry_price: float
    exit_price: float
    qty: float
    notional: float
    pnl: float
    return_pct: float         # pnl / equity_at_entry
    fees: float
    funding: float
    bars_held: int
    exit_reason: str          # stop | target | signal | liquidation | eod
    mae: float                # max adverse excursion ($)
    mfe: float                # max favorable excursion ($)


@dataclass
class BacktestResult:
    trades: List[Trade] = field(default_factory=list)
    equity_curve: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    bar_returns: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    strategy: str = ""
    params: dict = field(default_factory=dict)
    cfg: Optional[EngineConfig] = None

    def metrics(self) -> dict:
        from .metrics import compute_metrics
        return compute_metrics(self)


# --------------------------------------------------------------------------- #
def _round_step(qty: float, step: float) -> float:
    if step <= 0:
        return qty
    return np.floor(qty / step) * step


def run_backtest(
    df: pd.DataFrame,
    signal: pd.Series,
    cfg: EngineConfig,
    atr: Optional[pd.Series] = None,
    funding: Optional[pd.Series] = None,
    strategy_name: str = "",
    params: Optional[dict] = None,
) -> BacktestResult:
    """Run a vectorized-loop backtest. Returns trades + equity curve."""
    df = df.dropna(subset=["open", "high", "low", "close"])
    idx = df.index
    n = len(df)
    if n < cfg.atr_period + 5:
        return BacktestResult(strategy=strategy_name, params=params or {}, cfg=cfg,
                              equity_curve=pd.Series([cfg.initial_equity], index=idx[:1]))

    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)

    if atr is None:
        atr = ta.atr(df["high"], df["low"], df["close"], cfg.atr_period)
    atr_arr = atr.reindex(idx).to_numpy(float)

    sig = signal.reindex(idx).fillna(0).clip(-1, 1).round().astype(int).to_numpy()
    if not cfg.allow_short:
        sig = np.clip(sig, 0, None)

    fund_arr = (
        funding.reindex(idx).fillna(cfg.funding_hourly).to_numpy(float)
        if funding is not None
        else np.full(n, cfg.funding_hourly)
    )
    funding_per_bar = cfg.bar_minutes / 60.0  # fraction of an hourly funding period

    slip = cfg.slippage_bps / 1e4
    fee = cfg.fee_taker

    cash = cfg.initial_equity
    eq_high = cfg.initial_equity  # running equity high-water for drawdown-scaled sizing
    equity_curve = np.full(n, cfg.initial_equity, float)

    # open-position state
    pos = 0
    qty = 0.0
    entry_fill = 0.0
    stop = 0.0
    target = 0.0
    entry_time = None
    entry_equity = cash
    entry_atr = 0.0
    entry_fees = 0.0
    bars_held = 0
    accum_funding = 0.0
    mae = 0.0
    mfe = 0.0

    # signal-run latch: re-arm on a direction change; consume on a protective exit
    run_dir = 0
    consumed = False

    trades: List[Trade] = []

    def close_position(t_idx: int, price: float, reason: str, taker: bool = True):
        nonlocal cash, pos, qty, entry_fill, entry_time, entry_fees, bars_held
        nonlocal accum_funding, mae, mfe, entry_equity
        exit_fee = abs(qty) * price * (fee if taker else cfg.fee_maker)
        gross = pos * qty * (price - entry_fill)
        total_fees = entry_fees + exit_fee
        pnl = gross - total_fees - accum_funding
        cash += pnl
        trades.append(
            Trade(
                entry_time=entry_time,
                exit_time=idx[t_idx],
                side=pos,
                entry_price=entry_fill,
                exit_price=price,
                qty=qty,
                notional=qty * entry_fill,
                pnl=pnl,
                return_pct=pnl / entry_equity if entry_equity else 0.0,
                fees=total_fees,
                funding=accum_funding,
                bars_held=bars_held,
                exit_reason=reason,
                mae=mae,
                mfe=mfe,
            )
        )
        pos = 0
        qty = 0.0

    def open_position(t_idx: int, side: int, price: float):
        nonlocal pos, qty, entry_fill, stop, target, entry_time, entry_equity
        nonlocal entry_atr, entry_fees, bars_held, accum_funding, mae, mfe
        a = entry_atr_val
        if not np.isfinite(a) or a <= 0:
            return False
        stop_dist = cfg.atr_stop_mult * a
        # effective risk %: base, de-risked in drawdown, optionally vol-targeted
        eff_risk = cfg.risk_per_trade_pct
        if cfg.dd_risk_sensitivity > 0 and eq_high > 0:
            dd = max(0.0, (eq_high - cash) / eq_high)
            eff_risk *= max(cfg.dd_risk_floor, 1.0 - cfg.dd_risk_sensitivity * dd)
        if cfg.target_atr_pct > 0 and price > 0:
            cur_atr_pct = a / price
            if cur_atr_pct > 0:
                vs = cfg.target_atr_pct / cur_atr_pct
                eff_risk *= min(cfg.vol_scale_cap, max(cfg.vol_scale_floor, vs))
        risk_amt = cash * eff_risk / 100.0
        raw_qty = risk_amt / stop_dist if stop_dist > 0 else 0.0
        # leverage cap AND an independent notional-vs-equity cap (% of EQUITY)
        max_notional = min(
            cash * cfg.max_leverage, cash * cfg.max_position_notional_pct / 100.0
        )
        if raw_qty * price > max_notional:
            raw_qty = max_notional / price
        q = _round_step(raw_qty, cfg.size_step)
        if q <= 0 or q * price < cfg.min_notional:
            return False
        # post-only (maker) entries fill at the limit with no slippage + maker fee;
        # taker entries cross the spread (slippage) at the taker fee.
        if cfg.maker_entries:
            fill = price
            entry_fee_rate = cfg.fee_maker
        else:
            fill = price * (1 + slip * side)
            entry_fee_rate = fee
        pos = side
        qty = q
        entry_fill = fill
        entry_time = idx[t_idx]
        entry_equity = cash
        entry_atr = a
        entry_fees = q * fill * entry_fee_rate
        bars_held = 0
        accum_funding = 0.0
        mae = 0.0
        mfe = 0.0
        stop = fill - side * stop_dist
        target = fill + side * cfg.reward_risk * stop_dist
        return True

    for t in range(1, n):
        desired = sig[t - 1]
        if not cfg.allow_short and desired < 0:
            desired = 0
        # Re-arm entries when the signal STARTS A NEW RUN (direction changes).
        # Within a run we enter once; after a protective (SL/TP/liq) exit the run
        # is "consumed" so we don't immediately re-open the same trade. A rejected
        # entry (e.g. NaN ATR / sub-min-notional) leaves the run un-consumed, so it
        # is retried on later bars while the signal persists.
        if desired != run_dir:
            run_dir = desired
            consumed = False
        # ATR known at decision bar t-1
        entry_atr_val = atr_arr[t - 1]

        # 1) signal-driven action at the OPEN of bar t
        if pos != 0 and desired != pos:
            # close at open (market) — signal exit or reversal
            exit_px = o[t] * (1 - slip * pos)  # selling a long lowers fill, etc.
            close_position(t, exit_px, "signal", taker=True)
        # 2) enter when flat, signal active, and this run not yet consumed
        if pos == 0 and desired != 0 and not consumed:
            open_position(t, desired, o[t])

        # 3) intrabar stop / target / liquidation for an open position
        if pos != 0:
            bars_held += 1
            # maintenance-margin liquidation price (backstop; usually looser than stop)
            liq = entry_fill * (1 - pos * (1.0 / cfg.leverage - cfg.maintenance_margin))
            hit_stop = (l[t] <= stop) if pos > 0 else (h[t] >= stop)
            hit_tp = (h[t] >= target) if pos > 0 else (l[t] <= target)
            hit_liq = (l[t] <= liq) if pos > 0 else (h[t] >= liq)

            # track excursions ($)
            adverse = (l[t] - entry_fill) if pos > 0 else (entry_fill - h[t])
            favor = (h[t] - entry_fill) if pos > 0 else (entry_fill - l[t])
            mae = min(mae, pos * adverse * qty) if False else min(mae, adverse * qty)
            mfe = max(mfe, favor * qty)

            # Gap-aware fills: if the bar OPENS through a stop/liq level, the fill
            # happens at the (worse) open, not the level itself.
            stop_base = min(stop, o[t]) if pos > 0 else max(stop, o[t])
            liq_base = min(liq, o[t]) if pos > 0 else max(liq, o[t])

            if hit_liq and (
                (pos > 0 and liq >= stop) or (pos < 0 and liq <= stop)
            ):
                # liquidation only matters if it would trigger before the stop
                close_position(t, liq_base * (1 - pos * slip), "liquidation", taker=True)
                consumed = True
            elif hit_stop and hit_tp:
                if cfg.stop_first_on_ambiguous:
                    close_position(t, stop_base * (1 - slip * pos), "stop", taker=True)
                else:
                    close_position(t, target, "target", taker=False)
                consumed = True
            elif hit_stop:
                close_position(t, stop_base * (1 - slip * pos), "stop", taker=True)
                consumed = True
            elif hit_tp:
                close_position(t, target, "target", taker=False)
                consumed = True

        # 3) funding on still-open notional during the bar
        if pos != 0:
            notional_now = qty * c[t]
            f = fund_arr[t] * funding_per_bar * notional_now * pos
            accum_funding += f  # long pays when funding>0

            # 4) trailing stop update at close (for next bar) — causal.
            #    Only activate once the trade is in profit, so we don't tighten the
            #    initial stop on entry-bar noise.
            if cfg.use_trailing and entry_atr > 0:
                in_profit = (c[t] > entry_fill) if pos > 0 else (c[t] < entry_fill)
                if in_profit:
                    trail = c[t] - pos * cfg.trailing_atr_mult * entry_atr
                    stop = max(stop, trail) if pos > 0 else min(stop, trail)

        # mark-to-market equity at close
        if pos != 0:
            unreal = pos * qty * (c[t] - entry_fill) - entry_fees - accum_funding
            equity_curve[t] = cash + unreal
        else:
            equity_curve[t] = cash
        if equity_curve[t] > eq_high:
            eq_high = equity_curve[t]

    # close any residual position at last close
    if pos != 0:
        close_position(n - 1, c[-1] * (1 - slip * pos), "eod", taker=True)
        equity_curve[-1] = cash

    eq = pd.Series(equity_curve, index=idx, name="equity")
    rets = eq.pct_change().fillna(0.0)
    return BacktestResult(
        trades=trades,
        equity_curve=eq,
        bar_returns=rets,
        strategy=strategy_name,
        params=params or {},
        cfg=cfg,
    )
