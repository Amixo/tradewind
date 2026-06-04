"""Risk management for the live/paper agent.

Single source of truth for:
  * position sizing  (%-risk to an ATR stop, leverage + notional caps, exchange
    size-step / min-notional rounding)  — mirrors the backtest engine's math so
    live behaviour matches what was backtested.
  * guardrails: daily drawdown halt, consecutive-loss cooldown, max trades/day,
    global kill-switch on total drawdown.

The manager holds mutable state across the session; the agent calls can_open()
before entering and register_close() after each exit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple


def _floor_step(x: float, step: float) -> float:
    return math.floor(x / step) * step if step > 0 else x


def _round_tick(x: float, tick: float) -> float:
    return round(x / tick) * tick if tick > 0 else x


@dataclass
class PositionPlan:
    side: int                 # +1 long, -1 short
    qty: float
    entry_ref: float          # reference price used to size (last/mark)
    stop: float
    take_profit: float
    leverage: int
    risk_amount: float        # $ risked to the stop
    notional: float
    stop_distance: float

    def as_dict(self) -> dict:
        return {
            "side": self.side, "qty": self.qty, "entry_ref": self.entry_ref,
            "stop": self.stop, "take_profit": self.take_profit, "leverage": self.leverage,
            "risk_amount": round(self.risk_amount, 2), "notional": round(self.notional, 2),
            "stop_distance": round(self.stop_distance, 2),
        }


class RiskManager:
    def __init__(self, cfg, equity: float, now: Optional[datetime] = None):
        self.cfg = cfg
        r = cfg.risk
        ex = cfg.exchange
        self.risk_pct = r.risk_per_trade_pct
        self.atr_stop_mult = r.atr_stop_mult
        self.reward_risk = r.reward_risk
        self.max_leverage = min(r.max_leverage, ex.max_leverage)
        self.default_leverage = min(r.default_leverage, self.max_leverage)
        self.size_step = ex.size_step
        self.tick = ex.tick_size
        self.min_notional = ex.min_notional
        self.max_notional_pct = r.max_position_notional_pct
        self.daily_max_dd = r.daily_max_drawdown_pct
        self.kill_dd = r.kill_switch_drawdown_pct
        self.max_trades_day = r.max_trades_per_day
        self.cooldown_losses = r.cooldown_losses
        self.cooldown_minutes = r.cooldown_minutes
        self.min_rr = r.min_rr_to_enter
        self.dd_risk_sensitivity = getattr(r, "dd_risk_sensitivity", 0.0)
        self.dd_risk_floor = getattr(r, "dd_risk_floor", 0.4)
        self.target_atr_pct = getattr(r, "target_atr_pct", 0.0)
        self.vol_scale_floor = 0.5
        self.vol_scale_cap = 2.0

        now = now or datetime.now(timezone.utc)
        self.day = now.date().isoformat()
        self.day_start_equity = equity
        self.equity_high = equity
        self.realized_today = 0.0
        self.trades_today = 0
        self.consecutive_losses = 0
        self.cooldown_until: Optional[datetime] = None
        self.halted_for_day = False
        self.killed = False

    # -- day rollover ------------------------------------------------------- #
    def _maybe_rollover(self, now: datetime, equity: float):
        today = now.date().isoformat()
        if today != self.day:
            self.day = today
            self.day_start_equity = equity
            self.realized_today = 0.0
            self.trades_today = 0
            self.halted_for_day = False
            # cooldown and kill-switch persist across days intentionally

    # -- gates -------------------------------------------------------------- #
    def update_equity(self, equity: float):
        self.equity_high = max(self.equity_high, equity)

    def can_open(self, now: datetime, equity: float) -> Tuple[bool, str]:
        self._maybe_rollover(now, equity)
        self.update_equity(equity)

        if self.killed:
            return False, "kill-switch active (total drawdown breached)"
        total_dd = (self.equity_high - equity) / self.equity_high * 100 if self.equity_high else 0.0
        if total_dd >= self.kill_dd:
            self.killed = True
            return False, f"kill-switch: total DD {total_dd:.1f}% >= {self.kill_dd}%"

        day_dd = (self.day_start_equity - equity) / self.day_start_equity * 100 if self.day_start_equity else 0.0
        if day_dd >= self.daily_max_dd:
            self.halted_for_day = True
        if self.halted_for_day:
            return False, f"daily drawdown halt ({day_dd:.1f}% >= {self.daily_max_dd}%)"

        if self.cooldown_until and now < self.cooldown_until:
            mins = (self.cooldown_until - now).total_seconds() / 60
            return False, f"cooldown after losses ({mins:.0f} min left)"

        if self.trades_today >= self.max_trades_day:
            return False, f"max trades/day reached ({self.max_trades_day})"

        return True, "ok"

    # -- sizing ------------------------------------------------------------- #
    def size_position(
        self, side: int, price: float, atr: float, equity: float,
        max_notional_cap: Optional[float] = None,
    ) -> Optional[PositionPlan]:
        if (side not in (1, -1) or atr is None or not math.isfinite(atr) or atr <= 0
                or not math.isfinite(price) or price <= 0 or equity <= 0):
            return None
        stop_dist = self.atr_stop_mult * atr
        # effective risk %: base, de-risked in drawdown, optionally vol-targeted
        eff_risk = self.risk_pct
        if self.dd_risk_sensitivity > 0 and self.equity_high > 0:
            dd = max(0.0, (self.equity_high - equity) / self.equity_high)
            eff_risk *= max(self.dd_risk_floor, 1.0 - self.dd_risk_sensitivity * dd)
        if self.target_atr_pct > 0 and price > 0:
            cur_atr_pct = atr / price
            if cur_atr_pct > 0:
                vs = self.target_atr_pct / cur_atr_pct
                eff_risk *= min(self.vol_scale_cap, max(self.vol_scale_floor, vs))
        risk_amt = equity * eff_risk / 100.0
        max_notional = min(
            equity * self.max_leverage,
            equity * self.max_notional_pct / 100.0,
        )
        if max_notional_cap is not None:   # shared-wallet portfolio leverage headroom
            max_notional = min(max_notional, max_notional_cap)
        if max_notional <= 0:
            return None
        raw_qty = risk_amt / stop_dist
        if raw_qty * price > max_notional:
            raw_qty = max_notional / price
        qty = _floor_step(raw_qty, self.size_step)
        notional = qty * price
        if qty <= 0 or notional < self.min_notional:
            return None
        stop = _round_tick(price - side * stop_dist, self.tick)
        tp = _round_tick(price + side * self.reward_risk * stop_dist, self.tick)
        leverage = max(1, min(self.max_leverage, math.ceil(notional / equity))) if equity else self.default_leverage
        return PositionPlan(
            side=side, qty=qty, entry_ref=price, stop=stop, take_profit=tp,
            leverage=leverage, risk_amount=risk_amt, notional=notional, stop_distance=stop_dist,
        )

    # -- bookkeeping after a closed trade ----------------------------------- #
    def register_close(self, pnl: float, now: datetime, equity: float):
        self._maybe_rollover(now, equity)
        self.realized_today += pnl
        self.trades_today += 1
        self.update_equity(equity)
        if pnl < 0:
            self.consecutive_losses += 1
            if self.consecutive_losses >= self.cooldown_losses:
                self.cooldown_until = now + timedelta(minutes=self.cooldown_minutes)
                self.consecutive_losses = 0
        else:
            self.consecutive_losses = 0
        # re-check halts immediately
        self.can_open(now, equity)

    def status(self, equity: float) -> dict:
        total_dd = (self.equity_high - equity) / self.equity_high * 100 if self.equity_high else 0.0
        day_dd = (self.day_start_equity - equity) / self.day_start_equity * 100 if self.day_start_equity else 0.0
        return {
            "day": self.day,
            "equity": round(equity, 2),
            "realized_today": round(self.realized_today, 2),
            "trades_today": self.trades_today,
            "day_dd_pct": round(day_dd, 2),
            "total_dd_pct": round(total_dd, 2),
            "consecutive_losses": self.consecutive_losses,
            "halted_for_day": self.halted_for_day,
            "killed": self.killed,
            "cooldown_until": self.cooldown_until.isoformat() if self.cooldown_until else None,
        }
