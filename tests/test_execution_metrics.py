import numpy as np
import pandas as pd
import pytest

from tradewind.execution import PaperBroker, SignalBroker
from tradewind.risk import RiskManager
from tradewind.backtest.engine import BacktestResult, EngineConfig
from tradewind.backtest.metrics import compute_metrics, robust_score


# ---- paper broker ---------------------------------------------------------- #
def _broker(price_ref):
    return PaperBroker(price_fn=lambda: price_ref[0], initial_equity=1000.0,
                       fee_taker=0.0004, slippage_bps=1.0)


def test_paper_take_profit_profit(cfg):
    price = [67000.0]
    b = _broker(price)
    rm = RiskManager(cfg, 1000.0)
    plan = rm.size_position(1, 67000.0, 130.0, 1000.0)
    b.open(plan)
    price[0] = plan.take_profit + 1
    fill = b.poll()
    assert fill is not None and fill.reason == "target" and fill.pnl > 0
    assert b.get_equity() > 1000.0
    assert b.get_position() is None


def test_paper_stop_loss(cfg):
    price = [67000.0]
    b = _broker(price)
    rm = RiskManager(cfg, 1000.0)
    plan = rm.size_position(1, 67000.0, 130.0, 1000.0)
    b.open(plan)
    price[0] = plan.stop - 1
    fill = b.poll()
    assert fill is not None and fill.reason == "stop" and fill.pnl < 0


def test_paper_no_double_open(cfg):
    price = [67000.0]
    b = _broker(price)
    rm = RiskManager(cfg, 1000.0)
    plan = rm.size_position(1, 67000.0, 130.0, 1000.0)
    assert b.open(plan).ok
    assert not b.open(plan).ok  # already open


def test_paper_pnl_includes_entry_fee(cfg):
    price = [67000.0]
    b = _broker(price)
    rm = RiskManager(cfg, 1000.0)
    plan = rm.size_position(1, 67000.0, 130.0, 1000.0)
    b.open(plan)
    entry_fee = b.get_position().fees_paid
    price[0] = 67050.0
    fill = b.close("manual")
    gross = plan.qty * (fill.price - b._trades[-1]["entry"])
    expected = gross - entry_fee - (plan.qty * fill.price * 0.0004)
    assert abs(fill.pnl - expected) < 1e-6   # reported pnl nets BOTH fees


def test_signal_broker_records_and_persists(cfg, tmp_path):
    from tradewind.storage import Database
    from tradewind.notify import TelegramNotifier
    dbp = str(tmp_path / "t.db")
    nt = TelegramNotifier(None, None, enabled=False)   # logs only, no network
    price = [67000.0]
    b = SignalBroker(lambda: price[0], Database(dbp), nt, "BTC/USDC:USDC",
                     initial_equity=1000.0, fee_taker=0.0004, slippage_bps=1.0)
    rm = RiskManager(cfg, 1000.0)
    plan = rm.size_position(1, 67000.0, 130.0, 1000.0)
    assert b.open(plan).ok
    assert len(b.db.open_positions()) == 1            # entry recorded
    price[0] = plan.take_profit + 1
    fill = b.poll()
    assert fill and fill.action == "close" and fill.pnl > 0
    assert len(b.db.open_positions()) == 0 and len(b.db.closed_trades()) == 1
    # restart persistence: a fresh broker restores realized cash and is flat
    b2 = SignalBroker(lambda: price[0], Database(dbp), nt, "BTC/USDC:USDC", initial_equity=1000.0)
    assert b2.get_position() is None and b2.cash > 1000.0


# ---- metrics --------------------------------------------------------------- #
def _result_from_equity(curve):
    idx = pd.date_range("2025-01-01", periods=len(curve), freq="5min", tz="UTC")
    eq = pd.Series(curve, index=idx)
    res = BacktestResult(trades=[], equity_curve=eq, bar_returns=eq.pct_change().fillna(0),
                         cfg=EngineConfig(initial_equity=curve[0]))
    return res


def test_max_drawdown():
    res = _result_from_equity([1000, 1100, 900, 950, 1200])
    m = compute_metrics(res)
    # peak 1100 -> trough 900 = ~18.2% drawdown
    assert 0.17 < m["max_drawdown"] < 0.19


def test_sharpe_sign():
    up = _result_from_equity(list(np.linspace(1000, 1300, 200)))
    down = _result_from_equity(list(np.linspace(1000, 800, 200)))
    assert compute_metrics(up)["sharpe"] > 0
    assert compute_metrics(down)["sharpe"] < 0


def test_robust_score_negative_expectancy_capped():
    res = _result_from_equity([1000, 900, 800])
    m = compute_metrics(res)
    assert robust_score(m) <= 0.0
