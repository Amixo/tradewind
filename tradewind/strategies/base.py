"""Strategy contract + stateful position helper + auto-discovering registry.

CONTRACT
========
A strategy implements `generate(df) -> pd.Series` returning the *target position
direction* in {-1, 0, +1} for every bar, decided using ONLY information available
at that bar's close (causal — no future leakage).

    -1  = want to be short
     0  = want to be flat
    +1  = want to be long

The backtest engine and live agent execute a CHANGE in target at the NEXT bar's
open (they shift internally), so strategies MUST NOT pre-shift. Stops/targets and
intrabar exits are owned by the risk layer / engine, not the strategy — a strategy
only expresses directional intent.

`df` is the canonical OHLCV frame: UTC DatetimeIndex, float cols
open/high/low/close/volume (see tradewind.data.feed).

Register a strategy with the @register decorator; it is then auto-discovered by
`load_all_strategies()` — no central list to edit.
"""
from __future__ import annotations

import importlib
import pkgutil
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Type

import numpy as np
import pandas as pd

LONG, FLAT, SHORT = 1, 0, -1

_REGISTRY: Dict[str, Type["Strategy"]] = {}


def register(cls: Type["Strategy"]) -> Type["Strategy"]:
    """Class decorator: add a Strategy to the global registry by its `name`."""
    name = getattr(cls, "name", None)
    if not name or name == "base":
        raise ValueError(f"Strategy {cls.__name__} must set a unique `name`")
    _REGISTRY[name] = cls
    return cls


class Strategy(ABC):
    name: str = "base"
    # default params; concrete strategies override
    default_params: Dict[str, object] = {}

    def __init__(self, **params):
        self.params = {**self.default_params, **params}

    @abstractmethod
    def generate(self, df: pd.DataFrame) -> pd.Series:
        """Return target-position series in {-1,0,1} aligned to df.index."""
        raise NotImplementedError

    @classmethod
    def param_grid(cls) -> Dict[str, List]:
        """Optional: parameter search space for the optimizer."""
        return {}

    def __repr__(self) -> str:
        return f"{self.name}({self.params})"


# --------------------------------------------------------------------------- #
# Stateful position builder — turn entry/exit events into a held -1/0/1 series.
# --------------------------------------------------------------------------- #
def _as_bool_array(s: Optional[pd.Series], index: pd.Index) -> np.ndarray:
    if s is None:
        return np.zeros(len(index), dtype=bool)
    return s.reindex(index).fillna(False).to_numpy(dtype=bool)


def build_position(
    index: pd.Index,
    long_entry: pd.Series,
    short_entry: Optional[pd.Series] = None,
    long_exit: Optional[pd.Series] = None,
    short_exit: Optional[pd.Series] = None,
    allow_short: bool = True,
) -> pd.Series:
    """Build a held target-position series from entry/exit event booleans.

    Semantics per bar (evaluated in order):
      flat  + long_entry          -> long
      flat  + short_entry         -> short (if allow_short)
      long  + long_exit           -> flat
      long  + short_entry         -> reverse to short (if allow_short) else flat
      short + short_exit          -> flat
      short + long_entry          -> reverse to long
    A bar with conflicting long & short entry while flat prefers long.
    """
    le = _as_bool_array(long_entry, index)
    se = _as_bool_array(short_entry, index)
    lx = _as_bool_array(long_exit, index)
    sx = _as_bool_array(short_exit, index)

    pos = np.zeros(len(index), dtype=np.int8)
    cur = 0
    for i in range(len(index)):
        if cur == 0:
            if le[i]:
                cur = LONG
            elif se[i] and allow_short:
                cur = SHORT
        elif cur == LONG:
            if se[i]:
                cur = SHORT if allow_short else FLAT
            elif lx[i]:
                cur = FLAT
        elif cur == SHORT:
            if le[i]:
                cur = LONG
            elif sx[i]:
                cur = FLAT
        pos[i] = cur
    return pd.Series(pos, index=index, name="signal")


def clean_signal(sig: pd.Series, index: pd.Index, allow_short: bool = True) -> pd.Series:
    """Coerce any strategy output to a valid {-1,0,1} int series on `index`."""
    s = sig.reindex(index).fillna(0)
    s = s.clip(-1, 1).round().astype(np.int8)
    if not allow_short:
        s = s.clip(lower=0)
    return s.rename("signal")


# --------------------------------------------------------------------------- #
# Registry access
# --------------------------------------------------------------------------- #
def load_all_strategies() -> Dict[str, Type[Strategy]]:
    """Import every module under tradewind.strategies so @register fires."""
    import tradewind.strategies as pkg

    for mod in pkgutil.iter_modules(pkg.__path__):
        if mod.name in ("base", "registry"):
            continue
        importlib.import_module(f"tradewind.strategies.{mod.name}")
    return dict(_REGISTRY)


def get_strategy(name: str, **params) -> Strategy:
    if not _REGISTRY:
        load_all_strategies()
    if name not in _REGISTRY:
        raise KeyError(f"Unknown strategy '{name}'. Available: {sorted(_REGISTRY)}")
    return _REGISTRY[name](**params)


def available_strategies() -> List[str]:
    if not _REGISTRY:
        load_all_strategies()
    return sorted(_REGISTRY)
