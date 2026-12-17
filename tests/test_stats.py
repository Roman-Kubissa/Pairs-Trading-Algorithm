import numpy as np
import pytest
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.adfvalues import mackinnonp
from statsmodels.tsa.stattools import coint

from pairs_trading.stats import benjamini_hochberg, engle_granger, fit_ou, mackinnon_pvalue


def cointegrated_pair(rng, n=252, beta=1.3, phi=0.8):
    x = np.cumsum(rng.normal(0, 0.01, n))
    noise = np.zeros(n)
    for t in range(1, n):
        noise[t] = phi * noise[t - 1] + rng.normal(0, 0.005)
    return 0.2 + beta * x + noise, x


def random_walks(rng, n=252):
    return np.cumsum(rng.normal(0, 0.01, n)), np.cumsum(rng.normal(0, 0.01, n))


def test_mackinnon_pvalue_matches_statsmodels():
    stats = np.linspace(-9, 3, 61)
    expected = [mackinnonp(s, regression="c", N=2) for s in stats]
    assert np.allclose(mackinnon_pvalue(stats), expected, atol=1e-12)


def test_engle_granger_matches_statsmodels_coint():
    rng = np.random.default_rng(0)
    for maker in (cointegrated_pair, random_walks, cointegrated_pair, random_walks):
        y, x = maker(rng)
        for lags in (0, 1, 2):
            result = engle_granger(y, x, lags=lags)
            stat, pvalue, _ = coint(y, x, trend="c", maxlag=lags, autolag=None)
            assert result.stat[0] == pytest.approx(stat, rel=1e-9)
            assert result.pvalue[0] == pytest.approx(pvalue, rel=1e-7, abs=1e-12)


def test_engle_granger_columns_are_independent_tests():
    rng = np.random.default_rng(1)
    pairs = [cointegrated_pair(rng), random_walks(rng), cointegrated_pair(rng, beta=0.7)]
    y = np.column_stack([p[0] for p in pairs])
    x = np.column_stack([p[1] for p in pairs])
    joint = engle_granger(y, x)
    for column, (yi, xi) in enumerate(pairs):
        single = engle_granger(yi, xi)
        assert joint.stat[column] == pytest.approx(single.stat[0])
        assert joint.beta[column] == pytest.approx(single.beta[0])
        assert joint.alpha[column] == pytest.approx(single.alpha[0])


def test_engle_granger_recovers_hedge_ratio_and_separates_cases():
    rng = np.random.default_rng(2)
    y, x = cointegrated_pair(rng, n=2000, beta=1.3, phi=0.5)
    found = engle_granger(y, x)
    assert found.pvalue[0] < 0.001
    assert found.beta[0] == pytest.approx(1.3, abs=0.05)
    walks = [random_walks(rng) for _ in range(200)]
    pvalues = engle_granger(np.column_stack([w[0] for w in walks]), np.column_stack([w[1] for w in walks])).pvalue
    assert np.mean(pvalues < 0.05) < 0.12


def test_engle_granger_degenerate_pair_gives_nan():
    x = np.cumsum(np.random.default_rng(3).normal(0, 0.01, 100))
    result = engle_granger(2 * x + 1, x)
    assert np.isnan(result.pvalue[0])


def test_benjamini_hochberg_matches_statsmodels():
    rng = np.random.default_rng(4)
    pvalues = np.concatenate([rng.uniform(0, 1, 900), rng.uniform(0, 1e-4, 40)])
    rng.shuffle(pvalues)
    expected = multipletests(pvalues, alpha=0.05, method="fdr_bh")[0]
    got = benjamini_hochberg(pvalues, 0.05)
    assert got.sum() >= 40
    assert np.array_equal(got, expected)


def test_benjamini_hochberg_handles_empty_and_nan():
    assert benjamini_hochberg(np.array([]), 0.05).size == 0
    assert not benjamini_hochberg(np.full(10, 0.5), 0.05).any()
    assert list(benjamini_hochberg(np.array([1e-6, np.nan, 0.9]), 0.05)) == [True, False, False]


def test_fit_ou_recovers_half_life_mean_and_spread_volatility():
    rng = np.random.default_rng(5)
    b, mu, sigma = 0.5 ** (1 / 10), 0.5, 0.01
    s = np.empty(20000)
    s[0] = mu
    for t in range(1, s.size):
        s[t] = mu + b * (s[t - 1] - mu) + rng.normal(0, sigma)
    fit = fit_ou(s)
    assert fit.half_life == pytest.approx(10, rel=0.1)
    assert fit.mu == pytest.approx(mu, abs=0.01)
    assert fit.sigma_eq == pytest.approx(sigma / np.sqrt(1 - b * b), rel=0.05)
    assert fit.theta == pytest.approx(np.log(2) / 10, rel=0.1)


def test_fit_ou_rejects_non_mean_reverting_spreads():
    rng = np.random.default_rng(6)
    walk = np.cumsum(rng.normal(0, 1, 5000)) + np.linspace(0, 500, 5000)
    assert fit_ou(walk).half_life > 1000
    alternating = np.tile([1.0, -1.0], 50) + rng.normal(0, 0.01, 100)
    assert np.isinf(fit_ou(alternating).half_life)
