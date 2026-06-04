#!/usr/bin/env python
"""Deep walk-forward optimization on long Binance history (Hyperliquid costs modeled).

Tests one configuration (timeframe + regime/vol filters + cost model) and reports
TRUE out-of-sample results: per-fold OOS return averaged across the walk-forward,
the fraction of folds that were profitable, and the best strategy.

  python scripts/optimize_deep.py --tf 5m
  python scripts/optimize_deep.py --tf 5m --adx-min 22 --atr-min 0.0012
  python scripts/optimize_deep.py --tf 15m --adx-min 22 --atr-min 0.0015 --maker
"""
import argparse
import json
import math
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tradewind.config import load_config  # noqa: E402
from tradewind.data import MarketDataFeed  # noqa: E402
from tradewind.backtest.runner import build_context  # noqa: E402
from tradewind.backtest.optimizer import optimize_strategy  # noqa: E402
from tradewind.backtest.metrics import format_metrics  # noqa: E402

CONTEXT = {"5m": ["15m", "1h"], "15m": ["1h", "4h"], "1h": ["4h", "1d"], "4h": ["1d"], "1d": []}
# downsample factor vs the primary TF, for sizing how many context bars to pull
_TF_MULT = {"5m": 1, "15m": 3, "1h": 12, "4h": 48, "1d": 288}
SUBSET = ["macd_momentum", "bollinger_breakout", "ema_trend", "donchian_breakout",
          "supertrend", "adx_di_trend", "keltner_squeeze", "vwap_reversion",
          "ema_ribbon", "stoch_rsi"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", default="5m")
    ap.add_argument("--adx-min", type=float, default=0.0)
    ap.add_argument("--atr-min", type=float, default=0.0)
    ap.add_argument("--conf-min", type=float, default=0.0)
    ap.add_argument("--maker", action="store_true")
    ap.add_argument("--bars", type=int, default=50000)
    ap.add_argument("--train", type=int, default=8000)
    ap.add_argument("--test", type=int, default=3000)
    ap.add_argument("--step", type=int, default=5000)
    ap.add_argument("--max-combos", type=int, default=6)
    ap.add_argument("--strategies", default=",".join(SUBSET))
    ap.add_argument("--symbol", default="BTC/USDT:USDT", help="perp symbol to optimize on")
    ap.add_argument("--exchange", default="binanceusdm", help="ccxt exchange id (binanceusdm | hyperliquid)")
    ap.add_argument("--save", default=None, help="write a deployable selection.json of profitable-OOS strategies")
    ap.add_argument("--min-oos", type=float, default=0.0, help="keep strategies with OOS ret/fold above this when saving")
    args = ap.parse_args()

    cfg = load_config()
    cfg.signals.adx_min = args.adx_min
    cfg.signals.atr_pct_min = args.atr_min
    cfg.signals.confluence_min = args.conf_min
    cfg.execution.post_only = args.maker

    tfs = [args.tf] + CONTEXT.get(args.tf, [])
    f = MarketDataFeed(symbol=args.symbol, exchange_id=args.exchange, cache_dir=cfg.data.cache_dir)
    pmult = _TF_MULT[args.tf]
    # same calendar span -> higher context TFs need proportionally fewer bars
    bars = {t: max(600, int(args.bars * pmult / _TF_MULT[t])) for t in tfs}
    frames = {t: f.load(t, bars=bars[t], refresh=False) for t in tfs}
    ctx = build_context(cfg, frames, primary_tf=args.tf, context_tfs=CONTEXT.get(args.tf, []))

    label = (f"tf={args.tf} adx>={args.adx_min} atr%>={args.atr_min} conf>={args.conf_min} "
             f"{'MAKER' if args.maker else 'taker'} | {len(ctx.df)} bars")
    print(f"\n=== {label} ===")
    results = []
    for name in args.strategies.split(","):
        try:
            r = optimize_strategy(ctx, name, train_bars=args.train, test_bars=args.test,
                                  step_bars=args.step, max_combos=args.max_combos)
            pos = sum(1 for fd in r["folds"] if fd["oos"]["total_return"] > 0)
            r["oos_pos_frac"] = pos / max(len(r["folds"]), 1)
            results.append(r)
        except Exception as e:
            print(f"  {name}: ERR {repr(e)[:80]}")
    results.sort(key=lambda r: r["oos_return_mean"], reverse=True)
    print(f"  {'strategy':18s} {'OOS ret/fold':>12s} {'OOS+folds':>10s} {'score':>6s}  full-sample")
    for r in results:
        print(f"  {r['strategy']:18s} {r['oos_return_mean']*100:+10.2f}%  "
              f"{r['oos_pos_frac']*100:8.0f}% {r['oos_score']:6.2f}  {format_metrics(r['full_sample_metrics'])}")
    best = results[0] if results else None
    if best:
        print(f"  >> BEST OOS: {best['strategy']} {best['oos_return_mean']*100:+.2f}%/fold "
              f"({best['oos_pos_frac']*100:.0f}% folds positive) params={best['deploy_params']} {best['deploy_engine']}")

    if args.save:
        def safe(v):
            if isinstance(v, float):
                return 999.0 if math.isinf(v) else (None if math.isnan(v) else v)
            if isinstance(v, dict):
                return {k: safe(x) for k, x in v.items()}
            return v
        keep = [r for r in results if r["oos_return_mean"] > args.min_oos]
        out = [{k: safe(r.get(k)) for k in ("strategy", "deploy_params", "deploy_engine",
                "oos_score", "oos_return_mean", "n_folds", "full_sample_metrics")} for r in keep]
        with open(args.save, "w") as fh:
            json.dump(out, fh, indent=2)
        print(f"  >> saved {len(out)} profitable-OOS strategies -> {args.save}")


if __name__ == "__main__":
    main()
