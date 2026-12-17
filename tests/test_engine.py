import numpy as np
import pandas as pd

from pairs_trading.config import Config
from pairs_trading.engine import cohort_starts, run_backtest


def world(sectors, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2010-01-01", "2011-12-30")
    n = len(days)
    common = np.cumsum(rng.normal(0, 0.01, n))
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = 0.85 * spread[t - 1] + rng.normal(0, 0.01)
    logs = pd.DataFrame({
        "AAA": common,
        "BBB": common + spread,
        "CCC": np.cumsum(rng.normal(0, 0.01, n)),
        "DDD": np.cumsum(rng.normal(0, 0.01, n)),
    }, index=days)
    months = pd.date_range("2010-01-01", "2011-12-01", freq="MS")
    membership = pd.DataFrame(
        [{"date": month, "ticker": s, "symbol": s, "sector": sectors[s]} for month in months for s in logs],
    )
    membership["cik"] = pd.array([None] * len(membership), dtype="Int64")
    return membership, 50 * np.exp(logs)


def config():
    return Config(start="2010-01-01", end="2011-12-31")


def test_cohorts_start_monthly_after_formation_and_end_inside_sample():
    assert cohort_starts(config()) == list(pd.date_range("2011-01-01", "2011-07-01", freq="MS"))


def test_end_to_end_backtest_trades_planted_pair_profitably():
    membership, panel = world({"AAA": "S", "BBB": "S", "CCC": "S", "DDD": "S"})
    result = run_backtest(membership, panel, config())
    assert result.daily.index.min() == pd.Timestamp("2011-01-03")
    assert result.daily.index.max() == pd.Timestamp("2011-12-30")
    assert np.isfinite(result.daily.to_numpy()).all()
    expected = {f"{s}_{b}_{k}" for s in ["cointegration", "distance_lag0", "distance_lag1"]
                for b in ["committed", "employed"] for k in ["gross", "net"]}
    assert set(result.daily.columns) == expected
    assert len(result.cohorts) == 7
    assert (result.cohorts["selected"] >= 1).all()
    coint = result.trades[result.trades["strategy"] == "cointegration"]
    assert len(coint) > 0
    assert set(zip(coint["y"], coint["x"])) <= {("AAA", "BBB"), ("BBB", "AAA")}
    assert result.daily["cointegration_committed_gross"].sum() > 0
    assert result.daily["cointegration_committed_net"].sum() < result.daily["cointegration_committed_gross"].sum()
    assert (result.trades["exit"] >= result.trades["entry"]).all()
    assert set(result.selection["method"]) == {"cointegration", "distance"}


def test_cohort_without_pairs_returns_zero():
    membership, panel = world({"AAA": "S1", "BBB": "S2", "CCC": "S3", "DDD": None})
    result = run_backtest(membership, panel, config())
    assert (result.cohorts["tests"] == 0).all()
    assert (result.cohorts["selected"] == 0).all()
    coint = result.daily["cointegration_committed_net"]
    assert len(coint) == len(panel.loc["2011"])
    assert (coint == 0).all()
    assert (result.daily["distance_lag1_committed_gross"] != 0).any()
