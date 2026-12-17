import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from pairs_trading.metrics import PERIODS, crisis_share, newey_west, period_table, summarize


def daily(values, start="2010-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def test_summarize_computes_annualized_statistics():
    returns = daily([0.01, -0.005, 0.002, 0.0, 0.003] * 50)
    stats = summarize(returns)
    assert stats["days"] == 250
    assert stats["ann_return"] == pytest.approx(returns.mean() * 252)
    assert stats["ann_vol"] == pytest.approx(returns.std() * np.sqrt(252))
    assert stats["sharpe"] == pytest.approx(returns.mean() / returns.std() * np.sqrt(252))
    assert stats["cumulative"] == pytest.approx(np.prod(1 + returns) - 1)


def test_max_drawdown_uses_compounded_wealth():
    assert summarize(daily([0.1, -0.5, 0.2]))["max_drawdown"] == pytest.approx(-0.5)


def test_zero_returns_have_undefined_sharpe_and_t_stat():
    stats = summarize(daily([0.0] * 30))
    assert stats["ann_return"] == 0
    assert np.isnan(stats["sharpe"]) and np.isnan(stats["nw_t"])


def test_newey_west_matches_statsmodels_hac():
    rng = np.random.default_rng(0)
    returns = rng.normal(0.0005, 0.01, 1000)
    returns[1:] += 0.3 * returns[:-1]
    t, p = newey_west(returns, lags=5)
    fit = sm.OLS(returns, np.ones(len(returns))).fit(cov_type="HAC", cov_kwds={"maxlags": 5, "use_correction": False})
    assert t == pytest.approx(fit.tvalues[0])
    assert p == pytest.approx(fit.pvalues[0])


def test_newey_west_default_lag_rule():
    rng = np.random.default_rng(1)
    returns = rng.normal(0.001, 0.01, 2500)
    fit = sm.OLS(returns, np.ones(len(returns))).fit(cov_type="HAC", cov_kwds={"maxlags": 8, "use_correction": False})
    assert newey_west(returns)[0] == pytest.approx(fit.tvalues[0])


def test_crisis_share_is_fraction_of_total_pnl_from_2008_09():
    returns = pd.Series(0.0, index=pd.bdate_range("2006-01-02", "2011-12-30"))
    returns["2008-06-02"] = 0.03
    returns["2011-06-01"] = 0.01
    assert crisis_share(returns) == pytest.approx(0.75)
    assert np.isnan(crisis_share(-returns))


def test_period_table_reports_each_series_and_period():
    index = pd.bdate_range("2006-01-02", "2023-12-29")
    rng = np.random.default_rng(2)
    frame = pd.DataFrame({"a": rng.normal(0, 0.01, len(index)), "b": rng.normal(0, 0.01, len(index))}, index=index)
    table = period_table(frame)
    assert len(table) == 2 * len(PERIODS)
    assert list(table["period"].unique()) == [name for name, _, _ in PERIODS]
    row = table[(table["series"] == "b") & (table["period"] == "2008-2009")].iloc[0]
    assert row["days"] == len(frame.loc["2008":"2009"])
    assert row["sharpe"] == pytest.approx(summarize(frame.loc["2008":"2009", "b"])["sharpe"])
