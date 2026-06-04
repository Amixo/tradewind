"""Execution: broker interface, paper broker, and the signal-publishing broker.

This project PUBLISHES signals (Telegram + DB) rather than executing orders. The
broker abstraction is kept so the agent loop is identical for paper vs signal mode.
"""
from .broker import Broker, Position, FillResult  # noqa: F401
from .paper import PaperBroker  # noqa: F401
from .signal_broker import SignalBroker  # noqa: F401
from .account import SharedAccount  # noqa: F401


def make_broker(cfg, price_fn, db, notifier, strategy_name="", symbol=None, account=None):
    """Return the DB-backed SignalBroker for `symbol`. With `account`, the broker
    sizes off / contributes to a shared wallet (combined equity)."""
    return SignalBroker(
        price_fn=price_fn, db=db, notifier=notifier, symbol=symbol or cfg.exchange.symbol,
        strategy_name=strategy_name, initial_equity=cfg.execution.starting_equity,
        fee_taker=cfg.backtest.fee_taker, fee_maker=cfg.backtest.fee_maker,
        slippage_bps=cfg.backtest.slippage_bps, account=account,
    )
