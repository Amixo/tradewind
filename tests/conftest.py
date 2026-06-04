"""Shared pytest fixtures: deterministic synthetic OHLCV (no network)."""
import numpy as np
import pandas as pd
import pytest


def _synth_ohlcv(n=1500, seed=7, start=60000.0, drift=0.0, vol=0.0015, tf="5min"):
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, vol, n)
    close = start * np.exp(np.cumsum(rets))
    idx = pd.date_range("2025-01-01", periods=n, freq=tf, tz="UTC")
    # build OHLC around close with intrabar noise
    open_ = np.empty(n); open_[0] = start
    open_[1:] = close[:-1]
    hi_noise = np.abs(rng.normal(0, vol, n)) * close
    lo_noise = np.abs(rng.normal(0, vol, n)) * close
    high = np.maximum(open_, close) + hi_noise
    low = np.minimum(open_, close) - lo_noise
    volume = rng.uniform(5, 50, n)
    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=pd.DatetimeIndex(idx, name="ts"),
    )
    return df


@pytest.fixture
def df():
    return _synth_ohlcv()


@pytest.fixture
def uptrend():
    return _synth_ohlcv(n=800, seed=3, drift=0.0008, vol=0.001)


@pytest.fixture
def downtrend():
    return _synth_ohlcv(n=800, seed=4, drift=-0.0008, vol=0.001)


@pytest.fixture
def cfg():
    from tradewind.config import load_config
    return load_config()
