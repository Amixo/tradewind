"""Strategy framework + registry (see base.py)."""
from .base import (  # noqa: F401
    Strategy, register, build_position, clean_signal,
    load_all_strategies, get_strategy, available_strategies,
    LONG, FLAT, SHORT,
)
