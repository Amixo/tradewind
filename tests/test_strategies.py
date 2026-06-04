import numpy as np
import pandas as pd
import pytest
from tradewind.strategies import available_strategies, get_strategy

ALL = available_strategies()


def test_registry_has_all():
    # 2 reference + 10 fan-out strategies
    assert len(ALL) >= 12


@pytest.mark.parametrize("name", ALL)
def test_signal_valid_and_causal(name, df):
    s = get_strategy(name)
    sig = s.generate(df)
    assert len(sig) == len(df)
    assert set(int(x) for x in sig.dropna().unique()) <= {-1, 0, 1}
    # causality: truncating the future must not change past signals
    trim = s.generate(df.iloc[:-8])
    assert (sig.iloc[:-8].to_numpy() == trim.to_numpy()).all(), f"{name} look-ahead"


@pytest.mark.parametrize("name", ALL)
def test_param_grid_instantiable(name, df):
    grid = get_strategy(name).param_grid()
    assert isinstance(grid, dict)
    # build one combo from first values
    if grid:
        params = {k: v[0] for k, v in grid.items()}
        sig = get_strategy(name, **params).generate(df)
        assert set(int(x) for x in sig.dropna().unique()) <= {-1, 0, 1}
