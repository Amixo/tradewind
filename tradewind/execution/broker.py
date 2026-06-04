"""Broker interface + shared types for paper and live execution."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional


@dataclass
class Position:
    side: int                 # +1 long, -1 short
    qty: float
    entry_price: float
    stop: float
    take_profit: float
    open_time: datetime
    leverage: int = 1
    fees_paid: float = 0.0

    def unrealized(self, price: float) -> float:
        return self.side * self.qty * (price - self.entry_price)

    def as_dict(self) -> dict:
        return {
            "side": self.side, "qty": self.qty, "entry": self.entry_price,
            "stop": self.stop, "tp": self.take_profit, "leverage": self.leverage,
        }


@dataclass
class FillResult:
    ok: bool
    action: str               # open | close | none | error
    side: int = 0
    price: float = 0.0
    qty: float = 0.0
    pnl: float = 0.0
    fees: float = 0.0
    reason: str = ""
    info: dict = field(default_factory=dict)


class Broker(ABC):
    """Minimal interface the agent drives. Implementations: PaperBroker, HyperliquidBroker."""

    mode: str = "abstract"

    @abstractmethod
    def mark_price(self) -> float:
        ...

    @abstractmethod
    def get_equity(self) -> float:
        ...

    @abstractmethod
    def get_position(self) -> Optional[Position]:
        ...

    @abstractmethod
    def open(self, plan) -> FillResult:
        """Open a bracketed position from a risk.PositionPlan."""
        ...

    @abstractmethod
    def close(self, reason: str = "manual", price: Optional[float] = None) -> FillResult:
        ...

    @abstractmethod
    def poll(self, price: Optional[float] = None) -> Optional[FillResult]:
        """Process protective exits (stop/take-profit). Returns a close fill if one occurred."""
        ...

    # optional; paper overrides
    def closed_trades(self) -> List[dict]:
        return []
