import numpy as np
import pandas as pd
from tradewind import indicators as ta


def test_sma_constant():
    s = pd.Series([5.0] * 50)
    assert ta.sma(s, 10).dropna().eq(5.0).all()


def test_ema_matches_pandas(df):
    e = ta.ema(df.close, 20)
    ref = df.close.ewm(span=20, adjust=False, min_periods=20).mean()
    assert np.allclose(e.dropna(), ref.dropna())


def test_rsi_bounds(df):
    r = ta.rsi(df.close, 14).dropna()
    assert r.between(0, 100).all()


def test_rsi_monotonic_up_is_high():
    s = pd.Series(np.linspace(100, 200, 100))
    assert ta.rsi(s, 14).dropna().iloc[-1] > 99


def test_atr_positive(df):
    a = ta.atr(df.high, df.low, df.close, 14).dropna()
    assert (a > 0).all()


def test_stoch_bounds(df):
    k = ta.stochastic(df.high, df.low, df.close)["k"].dropna()
    assert k.between(-0.001, 100.001).all()


def test_supertrend_direction_values(df):
    d = ta.supertrend(df.high, df.low, df.close)["direction"].dropna()
    assert set(d.unique()) <= {-1.0, 1.0}


def test_bollinger_order(df):
    bb = ta.bollinger(df.close, 20, 2.0).dropna()
    assert (bb["upper"] >= bb["mid"]).all() and (bb["mid"] >= bb["lower"]).all()


def test_macd_hist_is_macd_minus_signal(df):
    m = ta.macd(df.close)
    assert np.allclose((m["macd"] - m["signal"]).dropna(), m["hist"].dropna())


def test_cross_up_detects():
    a = pd.Series([1, 2, 3, 2, 5.0])
    b = pd.Series([3, 3, 3, 3, 3.0])
    cu = ta.cross_up(a, b)
    assert bool(cu.iloc[4]) and not bool(cu.iloc[1])


def test_no_lookahead_rsi_atr_supertrend(df):
    for fn in (lambda d: ta.rsi(d.close, 14),
               lambda d: ta.atr(d.high, d.low, d.close, 14),
               lambda d: ta.supertrend(d.high, d.low, d.close)["direction"]):
        full = fn(df)
        trim = fn(df.iloc[:-10])
        a = np.nan_to_num(full.iloc[:-10].to_numpy())
        b = np.nan_to_num(trim.to_numpy())
        assert np.allclose(a, b), "look-ahead detected"
