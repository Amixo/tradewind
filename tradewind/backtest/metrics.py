"""Performance metrics + a robust composite score used for strategy selection."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .engine import BacktestResult


def _max_drawdown(equity: pd.Series) -> tuple[float, int]:
    """Return (max drawdown fraction in [0,1], longest drawdown duration in bars)."""
    if len(equity) < 2:
        return 0.0, 0
    running_max = equity.cummax()
    dd = equity / running_max - 1.0
    max_dd = float(-dd.min())
    # duration: longest stretch below a prior peak
    under = (equity < running_max).to_numpy()
    longest = cur = 0
    for u in under:
        cur = cur + 1 if u else 0
        longest = max(longest, cur)
    return max_dd, longest


def compute_metrics(result: "BacktestResult") -> dict:
    trades = result.trades
    eq = result.equity_curve
    cfg = result.cfg
    init = cfg.initial_equity if cfg else (eq.iloc[0] if len(eq) else 1.0)

    n_trades = len(trades)
    final_eq = float(eq.iloc[-1]) if len(eq) else init
    total_return = final_eq / init - 1.0

    pnls = np.array([t.pnl for t in trades], dtype=float)
    rets = np.array([t.return_pct for t in trades], dtype=float)
    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]
    win_rate = len(wins) / n_trades if n_trades else 0.0
    gross_win = float(wins.sum())
    gross_loss = float(-losses.sum())
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (math.inf if gross_win > 0 else 0.0)
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(losses.mean()) if len(losses) else 0.0
    expectancy = float(pnls.mean()) if n_trades else 0.0
    expectancy_r = float(rets.mean()) if n_trades else 0.0

    max_dd, dd_dur = _max_drawdown(eq)

    # annualization from per-bar returns
    bar_min = cfg.bar_minutes if cfg else 5.0
    bars_per_year = (365.0 * 24.0 * 60.0) / bar_min
    br = result.bar_returns.to_numpy() if len(result.bar_returns) else np.zeros(1)
    mean_br, std_br = float(np.mean(br)), float(np.std(br, ddof=0))
    sharpe = (mean_br / std_br * math.sqrt(bars_per_year)) if std_br > 1e-12 else 0.0
    downside = br[br < 0]
    dstd = float(np.std(downside, ddof=0)) if len(downside) else 0.0
    sortino = (mean_br / dstd * math.sqrt(bars_per_year)) if dstd > 1e-12 else 0.0

    n_bars = len(eq)
    years = n_bars / bars_per_year if bars_per_year else 0.0
    # CAGR is only meaningful over a non-trivial span; annualizing a few bars
    # explodes (and overflows). Require >= ~1 day of data, else report total_return.
    if years >= (1.0 / 365.0) and final_eq > 0 and init > 0:
        try:
            cagr = math.exp(math.log(final_eq / init) / years) - 1.0
            if not math.isfinite(cagr):
                cagr = total_return
            cagr = max(min(cagr, 1e6), -1.0)
        except (ValueError, OverflowError):
            cagr = total_return
    else:
        cagr = total_return
    calmar = (cagr / max_dd) if max_dd > 1e-9 else 0.0

    exposure = (
        sum(t.bars_held for t in trades) / n_bars if n_bars else 0.0
    )
    avg_bars_held = float(np.mean([t.bars_held for t in trades])) if n_trades else 0.0
    total_fees = float(sum(t.fees for t in trades))
    total_funding = float(sum(t.funding for t in trades))

    reasons: dict[str, int] = {}
    for t in trades:
        reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1

    return {
        "n_trades": n_trades,
        "total_return": total_return,
        "final_equity": final_eq,
        "cagr": cagr,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "expectancy": expectancy,
        "expectancy_r": expectancy_r,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "payoff": (avg_win / -avg_loss) if avg_loss < 0 else 0.0,
        "max_drawdown": max_dd,
        "max_dd_duration_bars": dd_dur,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "exposure": exposure,
        "avg_bars_held": avg_bars_held,
        "total_fees": total_fees,
        "total_funding": total_funding,
        "exit_reasons": reasons,
    }


def robust_score(metrics: dict, min_trades: int = 20) -> float:
    """Single overfit-resistant score for ranking strategies/params.

    Blends Sharpe, profit factor and total return, penalizes drawdown and thin
    samples. Designed for out-of-sample / walk-forward comparison, not curve fits.
    """
    n = metrics["n_trades"]
    if n < min_trades:
        # heavy penalty but not disqualifying for slightly-thin samples
        thin_penalty = n / max(min_trades, 1)
    else:
        thin_penalty = 1.0

    pf = metrics["profit_factor"]
    pf = 3.0 if (pf == math.inf or pf > 3.0) else pf  # cap
    sharpe = max(min(metrics["sharpe"], 6.0), -3.0)
    ret = metrics["total_return"]
    dd = metrics["max_drawdown"]

    dd_term = 1.0 / (1.0 + 5.0 * dd)        # 0..1, lower with bigger DD
    pf_term = max(pf - 1.0, -1.0)            # >0 profitable
    score = (0.45 * sharpe + 0.35 * pf_term * 2.0 + 0.20 * np.tanh(ret * 3.0) * 3.0)
    score *= dd_term * thin_penalty
    # negative expectancy can't score positive
    if metrics["expectancy"] <= 0:
        score = min(score, 0.0)
    return float(score)


def format_metrics(metrics: dict) -> str:
    m = metrics
    pf = m["profit_factor"]
    pf_s = "inf" if pf == math.inf else f"{pf:.2f}"
    return (
        f"trades={m['n_trades']} ret={m['total_return']*100:.1f}% "
        f"win={m['win_rate']*100:.0f}% PF={pf_s} sharpe={m['sharpe']:.2f} "
        f"maxDD={m['max_drawdown']*100:.1f}% exp/trade=${m['expectancy']:.2f} "
        f"avg_hold={m['avg_bars_held']:.0f}bars"
    )
