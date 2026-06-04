"""SignalBroker — publishes trade SIGNALS instead of executing them.

Implements the Broker interface (so the agent drives it unchanged), but on every
entry/exit it records the position to the SQLite DB and posts a formatted message
to Telegram. It tracks notional PnL/equity exactly like the paper broker (so the
dashboard shows realistic performance) — it just never places a real order.

Open positions + realized cash are persisted, so a restart resumes tracking the
position the agent had open (no duplicate or lost signals).
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable, Optional

from .broker import Position, FillResult
from .paper import PaperBroker


class SignalBroker(PaperBroker):
    mode = "signal"

    def __init__(self, price_fn: Callable[[], float], db, notifier, symbol: str,
                 strategy_name: str = "", initial_equity: float = 1000.0,
                 fee_taker: float = 0.00045, fee_maker: float = 0.00015,
                 slippage_bps: float = 1.5, clock=None, account=None):
        super().__init__(price_fn, initial_equity, fee_taker, fee_maker, slippage_bps, clock, account)
        self.db = db
        self.notifier = notifier
        self.symbol = symbol
        self.strategy = strategy_name
        self._db_pid: Optional[int] = None
        self.next_note = ""  # optional AI rationale, set by the agent before open
        self._restore()

    def mark_price(self) -> float:
        p = super().mark_price()
        if self.account is not None:
            self.account.update_price(self.symbol, p)
        return p

    def _restore(self):
        if self.account is None:   # per-pair cash only in independent mode
            cash = self.db.get_state(f"cash:{self.symbol}")
            if cash is not None:
                self.cash = float(cash)
        opens = self.db.open_positions(self.symbol)
        if opens:
            r = opens[0]
            self._pos = Position(
                side=r["side"], qty=r["qty"], entry_price=r["entry_price"],
                stop=r["stop"] or 0.0, take_profit=r["take_profit"] or 0.0,
                open_time=datetime.fromisoformat(r["opened_at"]) if r["opened_at"]
                else datetime.now(timezone.utc),
                leverage=r["leverage"] or 1,
                fees_paid=r["qty"] * r["entry_price"] * self.fee_taker,
            )
            self._db_pid = r["id"]
            if self.account is not None:       # combined equity must see this position
                self.account.register(self.symbol, self._pos)

    def open(self, plan) -> FillResult:
        fr = super().open(plan)
        if not fr.ok:
            return fr
        pos = self._pos
        if self.account is not None:
            self.account.register(self.symbol, pos)
        notional = pos.qty * pos.entry_price
        self._db_pid = self.db.open_position(
            {"symbol": self.symbol, "side": pos.side, "qty": pos.qty,
             "entry_price": pos.entry_price, "stop": pos.stop, "take_profit": pos.take_profit,
             "leverage": plan.leverage, "notional": notional, "risk_amount": plan.risk_amount,
             "strategy": self.strategy, "reason": "entry"},
            rationale=self.next_note,
        )
        eq = self.get_equity()
        self.notifier.entry(
            symbol=self.symbol, side=pos.side, price=pos.entry_price, stop=pos.stop,
            take_profit=pos.take_profit, qty=pos.qty, notional=notional, leverage=plan.leverage,
            risk_amount=plan.risk_amount, strategy=self.strategy, equity=eq, rationale=self.next_note,
        )
        if self.account is None:
            self.db.set_state(f"cash:{self.symbol}", self.cash)
        self.db.record_equity(eq, self.symbol)
        self.next_note = ""
        return fr

    def _do_close(self, price: float, reason: str, taker: bool) -> FillResult:
        side = self._pos.side if self._pos else 0
        fr = super()._do_close(price, reason, taker)
        if fr.ok and self._db_pid is not None:
            if self.account is not None:
                self.account.unregister(self.symbol)
            eq = self.get_equity()
            self.db.close_position(self._db_pid, fr.price, fr.pnl, reason, equity=eq)
            self.notifier.exit(symbol=self.symbol, side=side, exit_price=fr.price,
                               pnl=fr.pnl, reason=reason, equity=eq, strategy=self.strategy)
            if self.account is None:
                self.db.set_state(f"cash:{self.symbol}", self.cash)
            self.db.record_equity(eq, self.symbol)
            self._db_pid = None
        return fr
