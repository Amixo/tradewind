"""Parameter optimization + walk-forward strategy selection.

For each strategy we grid-search its params (and a few engine knobs) on each
walk-forward TRAIN window, lock the best by robust_score, then measure it on the
following unseen TEST window. The reported selection score is the mean
OUT-OF-SAMPLE robust_score across folds — an overfit-resistant ranking. The
params actually deployed are the combo chosen most often across folds.

Signals are cached per strategy-param set and sliced per fold, so the search is
mostly engine-loop bound.
"""
from __future__ import annotations

import itertools
from collections import Counter
from typing import Dict, List, Optional, Tuple

from tradewind.strategies import available_strategies, get_strategy
from .engine import EngineConfig
from .metrics import robust_score, format_metrics
from .runner import BacktestContext, evaluate, make_signal, engine_with

# default engine-knob search space (kept small; these matter a lot empirically)
DEFAULT_ENGINE_GRID = {
    "atr_stop_mult": [1.5, 2.2],
    "reward_risk": [1.8, 2.6],
    "use_trailing": [True, False],
}


def expand_grid(grid: Optional[Dict[str, list]]) -> List[dict]:
    if not grid:
        return [{}]
    keys = list(grid.keys())
    return [dict(zip(keys, vals)) for vals in itertools.product(*[grid[k] for k in keys])]


def cap_combos(combos: List[dict], max_combos: int) -> List[dict]:
    """Evenly-spaced deterministic subsample so big grids stay tractable."""
    if len(combos) <= max_combos:
        return combos
    step = len(combos) / max_combos
    return [combos[int(i * step)] for i in range(max_combos)]


def walkforward_windows(
    n: int, train: int, test: int, step: int
) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    folds = []
    start = 0
    while start + train + test <= n:
        folds.append(((start, start + train), (start + train, start + train + test)))
        start += step
    return folds


def _key(d: dict) -> tuple:
    return tuple(sorted(d.items()))


def optimize_strategy(
    ctx: BacktestContext,
    name: str,
    train_bars: int = 2000,
    test_bars: int = 500,
    step_bars: int = 500,
    max_combos: int = 18,
    engine_grid: Optional[Dict[str, list]] = DEFAULT_ENGINE_GRID,
    min_trades: int = 20,
) -> dict:
    grid = get_strategy(name).param_grid()
    sparam_combos = cap_combos(expand_grid(grid), max_combos)
    eparam_combos = expand_grid(engine_grid)

    # cache signals per strategy-param set (confluence applied inside make_signal)
    sig_cache = {_key(sp): make_signal(ctx, name, sp) for sp in sparam_combos}

    n = len(ctx.df)
    folds = walkforward_windows(n, train_bars, test_bars, step_bars)
    fallback = False
    if not folds:
        # not enough data for proper walk-forward: 70/30 single split
        fallback = True
        split = int(n * 0.7)
        folds = [((0, split), (split, n))]

    oos_scores: List[float] = []
    oos_returns: List[float] = []
    chosen: List[Tuple[tuple, tuple]] = []
    fold_detail = []

    for (tr, te) in folds:
        best = None
        for sp in sparam_combos:
            sig = sig_cache[_key(sp)]
            for ep in eparam_combos:
                ec = engine_with(ctx.ec, **ep) if ep else ctx.ec
                m = evaluate(ctx, name, sp, window=tr, ec=ec, signal=sig).metrics()
                sc = robust_score(m, min_trades)
                if best is None or sc > best[0]:
                    best = (sc, sp, ep)
        _, sp, ep = best
        ec = engine_with(ctx.ec, **ep) if ep else ctx.ec
        mo = evaluate(ctx, name, sp, window=te, ec=ec, signal=sig_cache[_key(sp)]).metrics()
        oos_scores.append(robust_score(mo, max(min_trades // 2, 5)))
        oos_returns.append(mo["total_return"])
        chosen.append((_key(sp), _key(ep)))
        fold_detail.append({"train": tr, "test": te, "params": sp, "engine": ep, "oos": mo})

    # deploy = most frequently chosen combo across folds
    deploy_key = Counter(chosen).most_common(1)[0][0]
    deploy_sp = dict(deploy_key[0])
    deploy_ep = dict(deploy_key[1])
    ec_deploy = engine_with(ctx.ec, **deploy_ep) if deploy_ep else ctx.ec
    full_m = evaluate(ctx, name, deploy_sp, ec=ec_deploy).metrics()

    return {
        "strategy": name,
        "deploy_params": deploy_sp,
        "deploy_engine": deploy_ep,
        "oos_score": sum(oos_scores) / len(oos_scores),
        "oos_return_mean": sum(oos_returns) / len(oos_returns),
        "n_folds": len(folds),
        "fallback_split": fallback,
        "full_sample_metrics": full_m,
        "folds": fold_detail,
    }


def select_strategies(
    ctx: BacktestContext,
    names: Optional[List[str]] = None,
    train_bars: int = 2000,
    test_bars: int = 500,
    step_bars: int = 500,
    max_combos: int = 18,
    engine_grid: Optional[Dict[str, list]] = DEFAULT_ENGINE_GRID,
    min_trades: int = 20,
    progress=None,
) -> List[dict]:
    names = names or available_strategies()
    results = []
    for name in names:
        if progress:
            progress(name)
        try:
            results.append(
                optimize_strategy(
                    ctx, name, train_bars, test_bars, step_bars,
                    max_combos, engine_grid, min_trades,
                )
            )
        except Exception as e:  # keep selection going if one strategy errors
            results.append({"strategy": name, "error": repr(e)[:200], "oos_score": -999})
    results.sort(key=lambda r: r.get("oos_score", -999), reverse=True)
    return results


def format_selection_report(results: List[dict], top: int = 99) -> str:
    lines = [
        f"{'rank':>4} {'strategy':18s} {'OOS score':>9s} {'OOS ret':>8s} "
        f"{'folds':>5s}  deploy params / full-sample",
        "-" * 110,
    ]
    for i, r in enumerate(results[:top], 1):
        if "error" in r:
            lines.append(f"{i:>4} {r['strategy']:18s}  ERROR: {r['error']}")
            continue
        fm = r["full_sample_metrics"]
        params = {**r["deploy_params"], **r["deploy_engine"]}
        lines.append(
            f"{i:>4} {r['strategy']:18s} {r['oos_score']:9.2f} "
            f"{r['oos_return_mean']*100:7.1f}% {r['n_folds']:>5}  {params}"
        )
        lines.append(f"       full-sample: {format_metrics(fm)}")
    return "\n".join(lines)
