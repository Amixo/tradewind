"""Paper broker: realistic simulated fills with taker fees and slippage.

Tracks cash, one open position, an equity curve and a closed-trade log. Protective
exits are evaluated on the polled tick price (stop / take-profit), matching how the
live broker's trigger orders would behave. Fee/slippage economics mirror the backtest
engine so paper results are comparable to backtests.

NOTE: funding is NOT modeled in paper mode. For sub-hour scalps funding is a
second-order cost (~1e-5/hr * minutes-held * notional); the backtest engine does apply
a constant funding approximation, so backtests are the funding-aware reference.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable, List, Optional

from .broker import Broker, Position, FillResult


class PaperBroker(Broker):
    mode = "paper"

    def __init__(
        self,
        price_fn: Callable[[], float],
        initial_equity: float = 1000.0,
        fee_taker: float = 0.00045,
        fee_maker: float = 0.00015,
        slippage_bps: float = 1.5,
        clock: Optional[Callable[[], datetime]] = None,
        account=None,
    ):
        self._price_fn = price_fn
        self.cash = initial_equity            # used only when account is None
        self.account = account                # shared-wallet account (or None)
        self.fee_taker = fee_taker
        self.fee_maker = fee_maker
        self.slip = slippage_bps / 1e4
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._pos: Optional[Position] = None
        self._trades: List[dict] = []
        self.equity_curve: List[tuple] = []

    def _credit(self, delta: float) -> None:
        if self.account is not None:
            self.account.add_cash(delta)
        else:
            self.cash += delta

    # -- market ------------------------------------------------------------- #
    def mark_price(self) -> float:
        return float(self._price_fn())

    def get_equity(self) -> float:
        if self.account is not None:
            return self.account.equity()      # combined shared-wallet equity
        price = self.mark_price()
        return self.cash + (self._pos.unrealized(price) if self._pos else 0.0)

    def get_position(self) -> Optional[Position]:
        return self._pos

    # -- orders ------------------------------------------------------------- #
    def open(self, plan) -> FillResult:
        if self._pos is not None:
            return FillResult(ok=False, action="error", reason="position already open")
        side = plan.side
        ref = self.mark_price()
        fill = ref * (1 + self.slip * side)
        fee = plan.qty * fill * self.fee_taker
        self._credit(-fee)
        self._pos = Position(
            side=side, qty=plan.qty, entry_price=fill, stop=plan.stop,
            take_profit=plan.take_profit, open_time=self._clock(),
            leverage=plan.leverage, fees_paid=fee,
        )
        return FillResult(ok=True, action="open", side=side, price=fill, qty=plan.qty,
                          fees=fee, reason="entry",
                          info={"stop": plan.stop, "tp": plan.take_profit})

    def _do_close(self, price: float, reason: str, taker: bool) -> FillResult:
        pos = self._pos
        fee_rate = self.fee_taker if taker else self.fee_maker
        exit_fee = pos.qty * price * fee_rate
        gross = pos.side * pos.qty * (price - pos.entry_price)
        # Cash already had the entry fee removed at open; only the exit fee remains.
        self._credit(gross - exit_fee)
        # Reported PnL is the FULL round-trip net (both fees) so guardrails (cooldown,
        # daily DD) see a tiny gross-positive-but-fee-negative trade as the loss it is.
        net_pnl = gross - pos.fees_paid - exit_fee
        trade = {
            "entry_time": pos.open_time.isoformat(),
            "exit_time": self._clock().isoformat(),
            "side": pos.side, "qty": pos.qty, "entry": pos.entry_price, "exit": price,
            "pnl": net_pnl, "fees": pos.fees_paid + exit_fee, "reason": reason,
        }
        self._trades.append(trade)
        self._pos = None
        return FillResult(ok=True, action="close", side=trade["side"], price=price,
                          qty=trade["qty"], pnl=net_pnl, fees=trade["fees"], reason=reason)

    def close(self, reason: str = "manual", price: Optional[float] = None) -> FillResult:
        if self._pos is None:
            return FillResult(ok=False, action="none", reason="no position")
        ref = price if price is not None else self.mark_price()
        fill = ref * (1 - self.slip * self._pos.side)  # market exit slippage against us
        return self._do_close(fill, reason, taker=True)

    def poll(self, price: Optional[float] = None) -> Optional[FillResult]:
        """Check stop / take-profit against the current tick."""
        if self._pos is None:
            return None
        p = price if price is not None else self.mark_price()
        pos = self._pos
        hit_stop = p <= pos.stop if pos.side > 0 else p >= pos.stop
        hit_tp = p >= pos.take_profit if pos.side > 0 else p <= pos.take_profit
        if hit_stop:
            fill = pos.stop * (1 - self.slip * pos.side)
            return self._do_close(fill, "stop", taker=True)
        if hit_tp:
            return self._do_close(pos.take_profit, "target", taker=False)
        # record equity point
        self.equity_curve.append((self._clock().isoformat(), self.get_equity()))
        return None

    def closed_trades(self) -> List[dict]:
        return self._trades
