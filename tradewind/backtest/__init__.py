"""Backtesting: engine, metrics, runner, optimizer/selection."""
from .engine import EngineConfig, Trade, BacktestResult, run_backtest  # noqa: F401
from .metrics import compute_metrics, robust_score, format_metrics  # noqa: F401
from .runner import BacktestContext, build_context, evaluate, make_signal  # noqa: F401
from .optimizer import (  # noqa: F401
    select_strategies, optimize_strategy, format_selection_report,
    walkforward_windows, expand_grid,
)
