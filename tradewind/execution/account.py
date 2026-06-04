"""Shared trading account for the multi-pair shared-wallet model.

All pairs draw from / contribute to ONE combined cash balance and size their
trades off the COMBINED equity (cash + unrealized across every open position). A
portfolio leverage cap limits how much total notional can be open at once, so
correlated pairs can't all open full-size simultaneously.

Cash is persisted under the DB state key "portfolio_cash" so the wallet survives
restarts. Prices for unrealized are cached (updated by each broker on poll) — no
network call per equity read.
"""
from __future__ import annotations

import threading
from typing import Dict, Optional

from .broker import Position


class SharedAccount:
    """Thread-safe (pairs run in parallel). Uses an RLock so nested calls
    (equity -> unrealized, available_notional -> equity) don't deadlock."""

    def __init__(self, db, starting_equity: float, port_leverage: float = 4.0):
        self.db = db
        self.port_leverage = port_leverage
        self.start = float(starting_equity)
        self._lock = threading.RLock()
        c = db.get_state("portfolio_cash")
        self.cash = float(c) if c is not None else float(starting_equity)
        self.eq_high = float(db.get_state("portfolio_eq_high") or self.cash)
        self._pos: Dict[str, Position] = {}
        self._price: Dict[str, float] = {}

    # -- cash --------------------------------------------------------------- #
    def add_cash(self, delta: float) -> None:
        with self._lock:
            self.cash += delta
            self.db.set_state("portfolio_cash", self.cash)

    # -- position registry (for combined unrealized / notional) ------------- #
    def register(self, symbol: str, pos: Position) -> None:
        with self._lock:
            self._pos[symbol] = pos

    def unregister(self, symbol: str) -> None:
        with self._lock:
            self._pos.pop(symbol, None)

    def update_price(self, symbol: str, price: float) -> None:
        if price:
            with self._lock:
                self._price[symbol] = float(price)

    # -- valuation ---------------------------------------------------------- #
    def unrealized(self) -> float:
        with self._lock:
            u = 0.0
            for sym, p in list(self._pos.items()):
                px = self._price.get(sym, p.entry_price)
                u += p.side * p.qty * (px - p.entry_price) - p.fees_paid
            return u

    def equity(self) -> float:
        with self._lock:
            eq = self.cash + self.unrealized()
            if eq > self.eq_high:
                self.eq_high = eq
                self.db.set_state("portfolio_eq_high", eq)
            return eq

    def open_notional(self, exclude: Optional[str] = None) -> float:
        with self._lock:
            return sum(p.qty * p.entry_price for s, p in list(self._pos.items()) if s != exclude)

    def available_notional(self, symbol: str) -> float:
        """How much new notional `symbol` may open given the portfolio cap."""
        with self._lock:
            return max(self.equity() * self.port_leverage - self.open_notional(exclude=symbol), 0.0)

    def drawdown(self) -> float:
        with self._lock:
            eq = self.equity()
            return max(0.0, (self.eq_high - eq) / self.eq_high) if self.eq_high else 0.0
