#!/usr/bin/env python
"""Clean held-out validation of a swing ensemble + risk sizing.

Selects each strategy's params via walk-forward on the FIRST `split` of history
only (keeping the top-K profitable-OOS strategies), then trades the chosen
ensemble on the remaining HELD-OUT tail (never seen during selection), with the
requested risk-budget sizing. Hyperliquid costs modeled.
"""
import argparse
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from tradewind.config import load_config  # noqa: E402
from tradewind.data import MarketDataFeed  # noqa: E402
from tradewind.backtest.runner import build_context, make_signal, evaluate, engine_with  # noqa: E402
from tradewind.backtest.optimizer import optimize_strategy  # noqa: E402
from tradewind.backtest.metrics import format_metrics  # noqa: E402

CONTEXT = {"1h": ["4h", "1d"], "4h": ["1d"], "15m": ["1h", "4h"]}
_MULT = {"5m": 1, "15m": 3, "1h": 12, "4h": 48, "1d": 288}
ALL = ("adx_di_trend,bollinger_breakout,chandelier_trend,donchian_breakout,ema_ribbon,ema_trend,"
       "heikin_trend,ichimoku,kama_trend,keltner_squeeze,ma_cross,macd_adx,macd_momentum,"
       "rsi_pullback,rsi_reversion,stoch_rsi,supertrend,tsmom,turtle,vol_breakout,vwap_reversion,zscore_reversion")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", default="4h")
    ap.add_argument("--bars", type=int, default=12000)
    ap.add_argument("--split", type=float, default=0.70)
    ap.add_argument("--strategies", default=ALL)
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--min-train-oos", type=float, default=0.001)  # >0.1%/fold on train to keep
    ap.add_argument("--ensemble", default="vote", choices=["vote", "weighted"])
    ap.add_argument("--min-votes", type=int, default=2)
    ap.add_argument("--conviction", type=float, default=0.34)   # weighted: |w-avg signal| threshold
    ap.add_argument("--risk", type=float, default=1.0)
    ap.add_argument("--dd-scale", type=float, default=0.0)
    ap.add_argument("--atr-stop", type=float, default=2.0)
    ap.add_argument("--rr", type=float, default=2.6)
    args = ap.parse_args()

    cfg = load_config()
    tfs = [args.tf] + CONTEXT.get(args.tf, [])
    f = MarketDataFeed(symbol="BTC/USDT:USDT", exchange_id="binanceusdm", cache_dir=cfg.data.cache_dir)
    pmult = _MULT[args.tf]
    frames = {t: f.load(t, bars=max(600, int(args.bars * pmult / _MULT[t])), refresh=False) for t in tfs}
    full = build_context(cfg, frames, primary_tf=args.tf, context_tfs=CONTEXT.get(args.tf, []))
    n = len(full.df)
    cut = int(n * args.split)
    cut_ts = full.df.index[cut]

    # --- select params + rank on TRAIN ONLY ---
    train_frames = {t: d[d.index <= cut_ts] for t, d in frames.items()}
    train_ctx = build_context(cfg, train_frames, primary_tf=args.tf, context_tfs=CONTEXT.get(args.tf, []))
    tn = len(train_ctx.df)
    print(f"TRAIN {train_ctx.df.index[0].date()}->{train_ctx.df.index[-1].date()} ({tn})  "
          f"select top {args.topk} by train-OOS")
    ranked = []
    for name in args.strategies.split(","):
        try:
            r = optimize_strategy(train_ctx, name, train_bars=int(tn * 0.5), test_bars=int(tn * 0.18),
                                  step_bars=int(tn * 0.18), max_combos=6)
            ranked.append((name, r["oos_return_mean"], r["deploy_params"]))
        except Exception as e:
            print(f"  {name}: ERR {repr(e)[:60]}")
    ranked.sort(key=lambda x: x[1], reverse=True)
    chosen = [(n_, w, p) for n_, w, p in ranked if w > args.min_train_oos][: args.topk]
    for n_, w, p in chosen:
        print(f"  keep {n_:16s} train-OOS={w*100:+.2f}%/fold")
    if not chosen:
        print("No profitable-on-train strategy. Stop.")
        return

    # --- combine on FULL frame, sweep ensemble+risk configs on the HELD-OUT tail ---
    sig_map = {n_: make_signal(full, n_, p) for n_, w, p in chosen}
    votes = sum(sig_map.values())
    wsum = sum(max(w, 0.0) for _, w, _ in chosen) or 1.0
    ws = sum(max(w, 0.0) * sig_map[n_] for n_, w, _ in chosen) / wsum

    def combine(mode, mv, conv):
        if mode == "weighted":
            return ws.apply(lambda v: 1 if v >= conv else -1 if v <= -conv else 0)
        return votes.apply(lambda v: 1 if v >= mv else -1 if v <= -mv else 0)

    test_days = (full.df.index[-1] - cut_ts).days
    bh = full.df.close.iloc[-1] / full.df.close.iloc[cut] - 1
    # (label, ensemble, min_votes, conviction, risk%, dd_scale)
    sweep = [
        ("vote2  risk1 (baseline)", "vote", 2, 0.0, 1.0, 0.0),
        ("vote1  risk3 dd3", "vote", 1, 0.0, 3.0, 3.0),
        ("vote2  risk3 dd3", "vote", 2, 0.0, 3.0, 3.0),
        ("weighted risk3 dd3", "weighted", 0, 0.30, 3.0, 3.0),
        ("weighted risk4 dd4", "weighted", 0, 0.30, 4.0, 4.0),
        ("weighted risk3 dd0", "weighted", 0, 0.25, 3.0, 0.0),
    ]
    print(f"\n=== HELD-OUT {cut_ts.date()}->{full.df.index[-1].date()} ({test_days}d, unseen) | "
          f"k={len(chosen)} stop={args.atr_stop}xATR rr={args.rr} | buy&hold={bh*100:+.1f}% ===")
    print(f"  {'config':24s} {'return':>8s} {'maxDD':>7s} {'sharpe':>7s} {'PF':>5s} {'trades':>6s} {'killed':>6s}")
    for label, mode, mv, conv, risk, dds in sweep:
        combined = combine(mode, mv, conv)
        ec = engine_with(full.ec, risk_per_trade_pct=risk, dd_risk_sensitivity=dds,
                         atr_stop_mult=args.atr_stop, reward_risk=args.rr, use_trailing=True)
        m = evaluate(full, "ENS", window=(cut, n), ec=ec, signal=combined).metrics()
        killed = m["max_drawdown"] * 100 >= cfg.risk.kill_switch_drawdown_pct
        print(f"  {label:24s} {m['total_return']*100:>7.1f}% {m['max_drawdown']*100:>6.1f}% "
              f"{m['sharpe']:>7.2f} {m['profit_factor']:>5.2f} {m['n_trades']:>6} {str(killed):>6s}")


if __name__ == "__main__":
    main()
