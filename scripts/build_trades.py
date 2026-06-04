#!/usr/bin/env python
"""Build a labeled trade dataset for meta-labeling ("learn from losing trades").

Pools trades from many 4h trend strategies (for sample size), records the entry
DECISION-bar features (causal — the bar whose close triggered the entry) and a
win/loss label, then splits by TIME (train < 2024-10-11 <= test) so any model
learned on TRAIN can be validated on the same held-out tail used everywhere else.
Writes data/trades_train.csv and data/trades_test.csv.
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tradewind.config import load_config  # noqa: E402
from tradewind.data import MarketDataFeed  # noqa: E402
from tradewind.backtest.runner import build_context, make_signal, engine_with  # noqa: E402
from tradewind.backtest.engine import run_backtest  # noqa: E402
from tradewind.features.trade_features import feature_panel, side_relative  # noqa: E402

STRATS = ["adx_di_trend", "supertrend", "turtle", "donchian_breakout", "vol_breakout",
          "ma_cross", "macd_momentum", "ema_trend", "chandelier_trend", "kama_trend", "tsmom"]
SPLIT_TS = pd.Timestamp("2024-10-11", tz="UTC")


def main():
    cfg = load_config()
    f = MarketDataFeed(symbol="BTC/USDT:USDT", exchange_id="binanceusdm", cache_dir=cfg.data.cache_dir)
    frames = {t: f.load(t, bars=b, refresh=False) for t, b in {"4h": 12000, "1d": 2000}.items()}
    ctx = build_context(cfg, frames, primary_tf="4h", context_tfs=["1d"])
    from tradewind.features.mtf import trend_dir, align_htf
    t1d = align_htf(ctx.df.index, trend_dir(frames["1d"]), "4h", "1d")
    panel = feature_panel(ctx.df, ctx.confluence, t1d)
    idx = ctx.df.index

    ec = engine_with(ctx.ec, risk_per_trade_pct=3.0, dd_risk_sensitivity=3.0,
                     atr_stop_mult=1.5, reward_risk=1.8, use_trailing=True)
    rows = []
    for name in STRATS:
        sig = make_signal(ctx, name, {})
        res = run_backtest(ctx.df, sig, ec, atr=ctx.atr, strategy_name=name)
        for t in res.trades:
            try:
                i = idx.get_loc(t.entry_time)
            except KeyError:
                continue
            di = max(i - 1, 0)  # decision bar = bar before entry open
            feat = panel.iloc[di].to_dict()
            side = t.side
            row = {"strategy": name, "entry_time": t.entry_time, "side": side,
                   "pnl": t.pnl, "win": int(t.pnl > 0), "bars_held": t.bars_held,
                   "exit_reason": t.exit_reason}
            row.update(feat)
            row.update(side_relative(feat, side))  # side-relative "in favor" features
            rows.append(row)

    df_all = pd.DataFrame(rows).dropna()
    df_all["entry_time"] = pd.to_datetime(df_all["entry_time"], utc=True)
    train = df_all[df_all["entry_time"] < SPLIT_TS]
    test = df_all[df_all["entry_time"] >= SPLIT_TS]
    os.makedirs("data", exist_ok=True)
    train.to_csv("data/trades_train.csv", index=False)
    test.to_csv("data/trades_test.csv", index=False)
    print(f"strategies pooled: {len(STRATS)}")
    print(f"TRAIN trades: {len(train)}  win-rate {train['win'].mean()*100:.0f}%  "
          f"({train['entry_time'].min().date()}->{train['entry_time'].max().date()})")
    print(f"TEST  trades: {len(test)}  win-rate {test['win'].mean()*100:.0f}%  "
          f"({test['entry_time'].min().date()}->{test['entry_time'].max().date()})")
    print(f"features: {[c for c in df_all.columns if c not in ('strategy','entry_time','side','pnl','win','bars_held','exit_reason')]}")


if __name__ == "__main__":
    main()
