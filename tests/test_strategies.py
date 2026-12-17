import numpy as np
import pandas as pd
import pytest

from pairs_trading.config import CointegrationConfig
from pairs_trading.strategies import (
    cointegration_signals,
    distance_signals,
    formation_universe,
    select_cointegrated,
    select_distance,
)


def ar1(rng, n, phi, scale):
    out = np.zeros(n)
    for t in range(1, n):
        out[t] = phi * out[t - 1] + rng.normal(0, scale)
    return out


def synthetic_logs(n=252, seed=0):
    rng = np.random.default_rng(seed)
    common = np.cumsum(rng.normal(0, 0.01, n))
    other = np.cumsum(rng.normal(0, 0.01, n))
    return pd.DataFrame({
        "A": common,
        "B": 0.9 * common + ar1(rng, n, 0.7, 0.004),
        "C": np.cumsum(rng.normal(0, 0.01, n)),
        "D": np.cumsum(rng.normal(0, 0.01, n)),
        "E": other,
        "F": other + ar1(rng, n, 0.7, 0.004),
    }, index=pd.bdate_range("2010-01-04", periods=n))


SECTORS = pd.Series({"A": "S1", "B": "S1", "C": "S1", "D": "S1", "E": "S1", "F": "S2"})


def test_select_cointegrated_finds_planted_pair_within_sector_only():
    pairs, info = select_cointegrated(synthetic_logs(), SECTORS, CointegrationConfig())
    assert info["tests"] == 10
    assert info["raw_5pct"] >= info["discoveries"] >= 1
    assert [set(p) for p in zip(pairs["y"], pairs["x"])] == [{"A", "B"}]
    row = pairs.iloc[0]
    assert row["sector"] == "S1"
    assert 0 < row["half_life"] < 5
    assert row["resid_var"] > 0


def test_select_cointegrated_respects_half_life_limits_and_max_pairs():
    config = CointegrationConfig(min_half_life=10, max_half_life=63)
    pairs, info = select_cointegrated(synthetic_logs(), SECTORS, config)
    assert pairs.empty
    assert info["discoveries"] >= 1
    assert info["selected"] == 0


def test_select_cointegrated_without_sectors_returns_empty():
    pairs, info = select_cointegrated(synthetic_logs(), pd.Series(dtype=object), CointegrationConfig())
    assert pairs.empty
    assert info["tests"] == 0


def test_universe_dedupes_symbol_and_cik_and_requires_full_history():
    days = pd.bdate_range("2009-01-01", "2010-01-29")
    panel = pd.DataFrame({s: np.linspace(10, 20, len(days)) for s in ["GOOG", "GOOGL", "T", "GAP", "MMM"]}, index=days)
    panel.loc["2009-06-01":"2009-06-30", "GAP"] = np.nan
    membership = pd.DataFrame({
        "date": pd.Timestamp("2010-01-01"),
        "ticker": ["GOOG", "GOOGL", "SBC", "T", "GAP", "MMM", "GONE", ""],
        "symbol": ["GOOG", "GOOGL", "T", "T", "GAP", "MMM", "GONE", ""],
        "sector": ["Tech", "Tech", "Tel", "Tel", "Retail", None, "X", None],
        "cik": pd.array([1652044, 1652044, None, None, 1, 66740, 2, None], dtype="Int64"),
    })
    universe = formation_universe(membership, panel, pd.Timestamp("2010-01-01"), pd.Timestamp("2009-01-01"))
    assert sorted(universe["symbol"]) == ["GOOG", "MMM", "T"]
    assert universe.set_index("symbol").loc["MMM", "sector"] is None


def two_paths(n=252, seed=1):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    base = 1 + np.cumsum(rng.normal(0, 0.01, n))
    far = 1.5 + 0.3 * np.sin(6 * np.pi * t / n)
    s1, s2 = np.sin(2 * np.pi * t / n), np.sin(4 * np.pi * t / n)
    return pd.DataFrame({
        "A": base,
        "B": base + 0.01 * s1,
        "C": base + 0.012 * s2,
        "D": far,
        "E": far + 0.03 * s1,
    }, index=pd.bdate_range("2010-01-04", periods=n))


def test_select_distance_uses_matching_partner_rule():
    prices = two_paths()
    pairs = select_distance(prices, 3)
    assert {frozenset(p) for p in zip(pairs["y"], pairs["x"])} == {frozenset("AB"), frozenset("AC"), frozenset("DE")}
    assert list(pairs["ssd"]) == sorted(pairs["ssd"])
    assert (pairs["sigma"] > 0).all()


def test_distance_signals_renormalize_at_trading_start():
    prices = two_paths()
    trading = pd.DataFrame({"A": [11.0, 12.0], "B": [20.0, 20.0]})
    pair = pd.Series({"y": "A", "x": "B", "sigma": 0.05})
    z, hedge = distance_signals(pair, trading, base=pd.Series({"A": 10.0, "B": 20.0}))
    assert z.tolist() == pytest.approx([(1.1 - 1.0) / 0.05, (1.2 - 1.0) / 0.05])
    assert hedge.tolist() == [1.0, 1.0]


def test_cointegration_signals_cover_trading_period_only():
    logs = synthetic_logs(n=378, seed=4)
    formation, trading = logs.iloc[:252], logs.iloc[252:]
    pairs, _ = select_cointegrated(formation, SECTORS, CointegrationConfig())
    z, hedge = cointegration_signals(pairs.iloc[0], formation, trading, CointegrationConfig())
    assert len(z) == len(trading) == len(hedge)
    assert np.isfinite(z).all()
    assert np.abs(np.nanmean(z)) < 1
    assert (hedge > 0).all()
