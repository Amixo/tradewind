import numpy as np
import pandas as pd
from tradewind.backtest.engine import EngineConfig, run_backtest


def make_df(closes, tf="5min", spread=0.0005):
    n = len(closes)
    idx = pd.date_range("2025-01-01", periods=n, freq=tf, tz="UTC")
    c = np.array(closes, float)
    o = np.empty(n); o[0] = c[0]; o[1:] = c[:-1]
    h = np.maximum(o, c) * (1 + spread)
    l = np.minimum(o, c) * (1 - spread)
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": np.ones(n)},
                        index=pd.DatetimeIndex(idx, name="ts"))


def base_cfg(**kw):
    d = dict(initial_equity=1000.0, fee_taker=0.0004, slippage_bps=1.0,
             atr_stop_mult=1.5, reward_risk=2.0, use_trailing=False,
             risk_per_trade_pct=1.0, leverage=3, max_leverage=5, size_step=1e-5,
             tick_size=0.5, min_notional=10.0, bar_minutes=5.0)
    d.update(kw)
    return EngineConfig(**d)


def test_long_uptrend_profits():
    closes = list(np.linspace(100, 100, 30)) + list(np.linspace(100, 130, 60))
    df = make_df(closes)
    sig = pd.Series(0, index=df.index); sig.iloc[28:] = 1
    res = run_backtest(df, sig, base_cfg())
    assert res.equity_curve.iloc[-1] > 1000.0
    assert len(res.trades) >= 1
    assert res.trades[0].side == 1


def test_long_stop_loss_one_trade_per_run():
    # warmup flat-ish, then steady decline -> long gets stopped and must NOT re-enter
    closes = list(100 + np.sin(np.arange(30)) * 0.3) + list(np.linspace(100, 80, 50))
    df = make_df(closes)
    sig = pd.Series(0, index=df.index); sig.iloc[28:] = 1  # constant long target
    res = run_backtest(df, sig, base_cfg())
    assert len(res.trades) == 1, f"expected 1 trade (consumed latch), got {len(res.trades)}"
    assert res.trades[0].exit_reason in ("stop", "liquidation")
    assert res.trades[0].pnl < 0


def test_allow_short_false_blocks_shorts():
    closes = list(np.linspace(100, 100, 30)) + list(np.linspace(100, 80, 60))
    df = make_df(closes)
    sig = pd.Series(0, index=df.index); sig.iloc[28:] = -1
    res = run_backtest(df, sig, base_cfg(allow_short=False))
    assert len(res.trades) == 0


def test_short_downtrend_profits():
    closes = list(np.linspace(100, 100, 30)) + list(np.linspace(100, 75, 60))
    df = make_df(closes)
    sig = pd.Series(0, index=df.index); sig.iloc[28:] = -1
    res = run_backtest(df, sig, base_cfg())
    assert res.equity_curve.iloc[-1] > 1000.0
    assert res.trades[0].side == -1


def test_no_lookahead_signal_shift():
    # A signal that turns on at the LAST bar must not create a trade that bar
    closes = list(np.linspace(100, 110, 80))
    df = make_df(closes)
    sig = pd.Series(0, index=df.index); sig.iloc[-1] = 1
    res = run_backtest(df, sig, base_cfg())
    assert len(res.trades) == 0  # acted on next bar's open, which doesn't exist


def test_gap_through_stop_worsens_loss():
    # A bar that OPENS far below the stop must fill at the gap (open), not the stop,
    # so the realized loss exceeds the nominal 1% risk.
    n = 40
    idx = pd.date_range("2025-01-01", periods=n, freq="5min", tz="UTC")
    o = np.full(n, 100.0); h = np.full(n, 100.3); l = np.full(n, 99.7); c = np.full(n, 100.0)
    o[30], h[30], l[30], c[30] = 97.0, 97.1, 96.0, 96.2     # gap DOWN through the stop
    for i in range(31, n):
        o[i], h[i], l[i], c[i] = 96.0, 96.2, 95.8, 96.0
    df = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": np.ones(n)},
                      index=pd.DatetimeIndex(idx, name="ts"))
    sig = pd.Series(0, index=df.index); sig.iloc[24:30] = 1
    res = run_backtest(df, sig, base_cfg())
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.exit_reason in ("stop", "liquidation")
    assert t.exit_price < 99.0                 # filled at the gap, below the stop level
    assert t.pnl < -(1000 * 0.01)              # lost MORE than the nominal 1% risk


def test_fees_reduce_pnl():
    closes = list(np.linspace(100, 100, 30)) + list(np.linspace(100, 115, 60))
    df = make_df(closes)
    sig = pd.Series(0, index=df.index); sig.iloc[28:] = 1
    no_fee = run_backtest(df, sig, base_cfg(fee_taker=0.0, slippage_bps=0.0))
    with_fee = run_backtest(df, sig, base_cfg(fee_taker=0.001, slippage_bps=2.0))
    assert with_fee.equity_curve.iloc[-1] < no_fee.equity_curve.iloc[-1]
