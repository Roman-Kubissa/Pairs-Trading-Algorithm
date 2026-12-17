import numpy as np
import pytest

from pairs_trading.kalman import kalman_hedge


def simulate(rng, betas, alpha=0.1, noise=0.01):
    x = np.cumsum(rng.normal(0, 0.02, len(betas)))
    y = alpha + betas * x + rng.normal(0, noise, len(betas))
    return y, x


def test_kalman_tracks_a_change_in_hedge_ratio():
    rng = np.random.default_rng(0)
    betas = np.r_[np.full(400, 1.0), np.full(400, 1.5)]
    y, x = simulate(rng, betas)
    out = kalman_hedge(y, x, beta0=1.0, alpha0=0.1, ve=1e-4, delta=0.1, p0=np.eye(2) * 1e-4)
    assert abs(out.beta[350:400].mean() - 1.0) < 0.05
    assert abs(out.beta[650:800].mean() - 1.5) < 0.05


def test_kalman_without_drift_equals_recursive_least_squares():
    rng = np.random.default_rng(3)
    y, x = simulate(rng, np.full(300, 0.9))
    out = kalman_hedge(y, x, beta0=0.0, alpha0=0.0, ve=1e-4, delta=0.0, p0=np.eye(2) * 1e6)
    for t in (30, 150, 299):
        design = np.column_stack([x[: t + 1], np.ones(t + 1)])
        slope, intercept = np.linalg.lstsq(design, y[: t + 1], rcond=None)[0]
        assert out.beta[t] == pytest.approx(slope, abs=1e-6)
        assert out.alpha[t] == pytest.approx(intercept, abs=1e-6)


def test_kalman_innovations_are_standardized():
    rng = np.random.default_rng(1)
    y, x = simulate(rng, np.full(3000, 0.8))
    out = kalman_hedge(y, x, beta0=0.8, alpha0=0.1, ve=1e-4, delta=1e-4, p0=np.eye(2) * 1e-4)
    z = out.innovation / np.sqrt(out.variance)
    assert z.mean() == pytest.approx(0, abs=0.05)
    assert z.std() == pytest.approx(1, abs=0.1)


def test_kalman_skips_missing_observations():
    rng = np.random.default_rng(2)
    y, x = simulate(rng, np.full(50, 1.0))
    y[10] = np.nan
    out = kalman_hedge(y, x, beta0=1.0, alpha0=0.1, ve=1e-4, delta=1e-4, p0=np.eye(2) * 1e-4)
    assert np.isnan(out.innovation[10])
    assert out.beta[10] == out.beta[9]
    assert np.isfinite(out.innovation[11])
