"""Tradewind command-line interface.

    python -m tradewind health                 # check data + AI + Telegram
    python -m tradewind fetch                   # download/cache candles
    python -m tradewind backtest [--bars N] [--strategy NAME] [--no-confluence]
    python -m tradewind optimize [--bars N] [--out reports/selection.json]
    python -m tradewind analyze                 # one-shot AI read of current market
    python -m tradewind signal [--iters N] [--sleep S]   # publish signals -> Telegram + DB
    python -m tradewind paper  [--once]         # DB-only tracking (no Telegram), for testing
    python -m tradewind web [--host H] [--port P]        # dashboard
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path

from .config import load_config


# --------------------------------------------------------------------------- #
def setup_logging(level=logging.INFO):
    try:
        from rich.logging import RichHandler
        logging.basicConfig(level=level, format="%(message)s", datefmt="[%X]",
                            handlers=[RichHandler(rich_tracebacks=False, show_path=False)])
    except Exception:
        logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def _json_safe(obj):
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float):
        if math.isinf(obj):
            return 999.0 if obj > 0 else -999.0
        if math.isnan(obj):
            return None
    return obj


def _feed(cfg):
    from .data import MarketDataFeed
    return MarketDataFeed(symbol=cfg.exchange.symbol, cache_dir=cfg.data.cache_dir)


# --------------------------------------------------------------------------- #
def cmd_health(cfg, args):
    log = logging.getLogger("tradewind")
    ok = True
    # data
    try:
        f = _feed(cfg)
        px = f.latest_price()
        log.info("✓ Hyperliquid data OK — %s last=%.1f funding/hr=%s",
                 cfg.exchange.symbol, px, f.funding_rate())
    except Exception as e:
        ok = False; log.error("✗ Hyperliquid data FAILED: %s", e)
    # AI (optional, advisory)
    try:
        from .ai import client_from_config
        c = client_from_config(cfg)
        log.info("✓ AI endpoint OK — model=%s health=%s", cfg.ai.model, c.health_check())
    except Exception as e:
        log.warning("• AI endpoint unavailable (advisory only): %s", repr(e)[:80])
    # Telegram
    try:
        from .notify import notifier_from_config
        nt = notifier_from_config(cfg)
        log.info("%s Telegram — enabled=%s health=%s", "✓" if nt.enabled else "•",
                 nt.enabled, nt.health() if nt.enabled else "not configured")
    except Exception as e:
        log.warning("• Telegram check failed: %s", repr(e)[:80])
    log.info("mode=%s | db=%s", cfg.execution.mode, cfg.storage.db_path)
    return 0 if ok else 1


def cmd_fetch(cfg, args):
    log = logging.getLogger("tradewind")
    f = _feed(cfg)
    bars = args.bars or cfg.data.backtest_bars
    for tf in cfg.data.timeframes:
        df = f.load(tf, bars=bars, refresh=True)
        log.info("%s: %d bars cached (%s -> %s)", tf, len(df),
                 df.index[0] if len(df) else "-", df.index[-1] if len(df) else "-")
    return 0


def cmd_backtest(cfg, args):
    from .data import MarketDataFeed
    from .backtest import build_context, evaluate
    from .backtest.metrics import format_metrics, robust_score
    from .strategies import available_strategies
    log = logging.getLogger("tradewind")
    f = _feed(cfg)
    bars = args.bars or cfg.data.backtest_bars
    frames = f.load_multi(cfg.data.timeframes, bars=bars, refresh=not args.cached)
    if args.no_confluence:
        cfg.signals.use_confluence = False
    ctx = build_context(cfg, frames)
    names = [args.strategy] if args.strategy else available_strategies()
    rows = []
    for name in names:
        res = evaluate(ctx, name, cfg.strategies.params.get(name, {}))
        m = res.metrics()
        rows.append((name, m, robust_score(m, cfg.backtest.min_trades)))
    rows.sort(key=lambda r: r[2], reverse=True)
    print(f"\nBacktest {cfg.exchange.symbol} {cfg.data.primary_timeframe} "
          f"| {len(ctx.df)} bars | confluence={ctx.use_confluence}")
    print(f"{'strategy':18s} {'score':>6s}  metrics")
    print("-" * 100)
    for name, m, sc in rows:
        print(f"{name:18s} {sc:6.2f}  {format_metrics(m)}")
    bh = ctx.df.close.iloc[-1] / ctx.df.close.iloc[0] - 1
    print(f"\nbuy&hold benchmark: {bh*100:.1f}%")
    return 0


def cmd_optimize(cfg, args):
    from .backtest import build_context, select_strategies, format_selection_report
    from .agent.scalper import selection_to_specs  # noqa: F401 (validates importability)
    log = logging.getLogger("tradewind")
    f = _feed(cfg)
    bars = args.bars or cfg.data.backtest_bars
    frames = f.load_multi(cfg.data.timeframes, bars=bars, refresh=not args.cached)
    ctx = build_context(cfg, frames)
    log.info("Walk-forward selection on %d bars (train=%d test=%d step=%d)...",
             len(ctx.df), cfg.backtest.walkforward_train_bars,
             cfg.backtest.walkforward_test_bars, cfg.backtest.walkforward_step_bars)
    res = select_strategies(
        ctx,
        train_bars=cfg.backtest.walkforward_train_bars,
        test_bars=cfg.backtest.walkforward_test_bars,
        step_bars=cfg.backtest.walkforward_step_bars,
        max_combos=args.max_combos,
        min_trades=cfg.backtest.min_trades,
        progress=lambda n: log.info("  optimizing %s", n),
    )
    print("\n" + format_selection_report(res, top=args.top))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    trimmed = [
        {k: _json_safe(r.get(k)) for k in
         ("strategy", "deploy_params", "deploy_engine", "oos_score",
          "oos_return_mean", "n_folds", "full_sample_metrics")}
        for r in res if "error" not in r
    ]
    out.write_text(json.dumps(trimmed, indent=2))
    log.info("Saved selection -> %s", out)
    return 0


def cmd_analyze(cfg, args):
    from .data import MarketDataFeed
    from .features.mtf import mtf_snapshot, mtf_trend
    from .ai import client_from_config, AIAnalyst
    from . import indicators as ta
    log = logging.getLogger("tradewind")
    f = _feed(cfg)
    frames = f.load_multi(cfg.data.timeframes, bars=cfg.data.history_bars, refresh=True)
    df = frames[cfg.data.primary_timeframe]
    conf = float(mtf_trend(frames, cfg.data.primary_timeframe, cfg.data.context_timeframes)["confluence"].iloc[-1])
    atr = float(ta.atr(df.high, df.low, df.close, 14).iloc[-1])
    price = float(df.close.iloc[-1])
    analyst = AIAnalyst(client_from_config(cfg), cfg)
    proposed = 1 if conf > 0 else -1 if conf < 0 else 0
    ctx = dict(symbol=cfg.exchange.symbol, price=price, funding=f.funding_rate(),
               proposed_dir=proposed, strategies=["confluence"], confluence=round(conf, 3),
               atr=round(atr, 1), stop=round(price - proposed * 1.5 * atr, 1),
               take_profit=round(price + proposed * 2.0 * atr, 1), snapshot=mtf_snapshot(frames))
    d = analyst.analyze(ctx)
    print(json.dumps({"price": price, "confluence": round(conf, 3), "atr": round(atr, 1),
                      "decision": d.as_dict()}, indent=2))
    return 0


def _load_specs(cfg, no_select=False):
    from .agent.scalper import selection_to_specs, StrategySpec
    sel_path = Path("reports/selection.json")
    if not no_select and sel_path.exists():
        sel = json.loads(sel_path.read_text())
        specs = selection_to_specs(sel)
        if specs:
            return specs
    return [StrategySpec(n, cfg.strategies.params.get(n, {}))
            for n in (cfg.strategies.enabled or [])]


def _run_agent(cfg, args, mode):
    from .agent.multi import MultiPairAgent
    from .ai import client_from_config, AIAnalyst
    from .storage import new_db
    from .notify import notifier_from_config
    log = logging.getLogger("tradewind")
    cfg.execution.mode = mode
    specs = _load_specs(cfg, no_select=args.no_select)
    db = new_db(cfg)
    # signal mode -> Telegram on; paper mode -> Telegram off (DB tracking only)
    if mode == "paper":
        cfg.notify.telegram_enabled = False
    notifier = notifier_from_config(cfg)
    if mode == "signal" and not notifier.enabled:
        log.warning("Telegram NOT configured — signals will only be logged + stored in the DB.")
    analyst = None
    # only spin up the AI when its result is actually USED: a binding role
    # (confirm/lead) or when its note is attached to signals. Advisory-and-unused
    # would just add ~30s latency per entry for nothing.
    need_ai = (cfg.ai.enabled and not args.no_ai
               and (cfg.ai.role in ("confirm", "lead") or cfg.notify.include_ai_note))
    if need_ai:
        try:
            analyst = AIAnalyst(client_from_config(cfg), cfg)
        except Exception as e:
            log.warning("AI disabled (%s)", e)
    pairs = cfg.exchange.pairs()
    log.info("mode=%s | pairs=%s | strategy=%s | DB=%s | telegram=%s",
             mode, pairs, [s.name for s in specs], cfg.storage.db_path, notifier.enabled)
    multi = MultiPairAgent(cfg, specs, db, notifier, analyst=analyst)
    if mode == "signal" and notifier.enabled and not args.once:
        notifier.info(f"Tradewind signal bot started — {cfg.data.primary_timeframe} "
                      f"{specs[0].name if specs else '?'} on {', '.join(pairs)}")
    if args.once:
        print(json.dumps(multi.step_all(), indent=2, default=str))
    else:
        multi.run(max_iters=args.iters, sleep=args.sleep)
    return 0


def cmd_signal(cfg, args):
    return _run_agent(cfg, args, "signal")


def cmd_paper(cfg, args):
    return _run_agent(cfg, args, "paper")


def cmd_web(cfg, args):
    from .web.app import serve
    serve(cfg, host=args.host or cfg.web.host, port=args.port or cfg.web.port)
    return 0


# --------------------------------------------------------------------------- #
def build_parser():
    # common flags accepted BEFORE or AFTER the subcommand
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=None, help="path to config.yaml")
    common.add_argument("-v", "--verbose", action="store_true")

    p = argparse.ArgumentParser(prog="tradewind",
                                description="AI-assisted BTC scalping on Hyperliquid", parents=[common])
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("health", parents=[common]).set_defaults(func=cmd_health)

    sp = sub.add_parser("fetch", parents=[common]); sp.add_argument("--bars", type=int, default=0); sp.set_defaults(func=cmd_fetch)

    sp = sub.add_parser("backtest", parents=[common])
    sp.add_argument("--bars", type=int, default=0); sp.add_argument("--strategy", default=None)
    sp.add_argument("--no-confluence", action="store_true"); sp.add_argument("--cached", action="store_true")
    sp.set_defaults(func=cmd_backtest)

    sp = sub.add_parser("optimize", parents=[common])
    sp.add_argument("--bars", type=int, default=0); sp.add_argument("--max-combos", type=int, default=18)
    sp.add_argument("--top", type=int, default=99); sp.add_argument("--out", default="reports/selection.json")
    sp.add_argument("--cached", action="store_true")
    sp.set_defaults(func=cmd_optimize)

    sub.add_parser("analyze", parents=[common]).set_defaults(func=cmd_analyze)

    # signal = publish to Telegram + DB ; paper = DB-only tracking (no Telegram)
    for name, fn in (("signal", cmd_signal), ("paper", cmd_paper)):
        sp = sub.add_parser(name, parents=[common])
        sp.add_argument("--iters", type=int, default=None); sp.add_argument("--sleep", type=int, default=None)
        sp.add_argument("--once", action="store_true"); sp.add_argument("--no-ai", action="store_true")
        sp.add_argument("--no-select", action="store_true")
        sp.set_defaults(func=fn)

    sp = sub.add_parser("web", parents=[common])
    sp.add_argument("--host", default=None); sp.add_argument("--port", type=int, default=None)
    sp.set_defaults(func=cmd_web)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    setup_logging(logging.DEBUG if args.verbose else logging.INFO)
    cfg = load_config(args.config)
    try:
        return args.func(cfg, args)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
