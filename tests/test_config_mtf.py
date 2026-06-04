import numpy as np
import pandas as pd

from tradewind.config import load_config
from tradewind.features.mtf import confluence_filter, trend_dir, align_htf, compute_features


def test_config_loads_signal_mode():
    cfg = load_config()
    assert cfg.exchange.symbol == "BTC/USDC:USDC"
    assert cfg.execution.mode in ("signal", "paper")   # this bot publishes signals, never executes
    assert cfg.storage.db_path


def test_confluence_filter_blocks_counter_trend(df):
    sig = pd.Series(1, index=df.index)          # all long
    conf = pd.Series(-1.0, index=df.index)      # HTF bearish
    out = confluence_filter(sig, conf, 0.0)
    assert (out == 0).all()                     # longs blocked vs bearish HTF
    conf2 = pd.Series(1.0, index=df.index)
    assert (confluence_filter(sig, conf2, 0.0) == 1).all()


def test_trend_dir_values(df):
    t = trend_dir(df)
    assert set(int(x) for x in t.unique()) <= {-1, 0, 1}


def test_align_htf_causal(df):
    # htf series = df trend; aligning truncated must match full at shared bars
    t = trend_dir(df)
    full = align_htf(df.index, t, "5m", "5m")
    trim = align_htf(df.index[:-10], t, "5m", "5m")
    a = np.nan_to_num(full.iloc[:-10].to_numpy())
    b = np.nan_to_num(trim.to_numpy())
    assert np.allclose(a, b)


def test_compute_features_columns(df):
    f = compute_features(df)
    for col in ("rsi", "atr", "macd_hist", "supertrend_dir", "vwap_dev", "adx"):
        assert col in f.columns
