from dataclasses import dataclass

import numpy as np
from scipy.stats import norm
from statsmodels.tsa.adfvalues import _tau_largeps, _tau_maxs, _tau_mins, _tau_smallps, _tau_stars


@dataclass
class EngleGranger:
    stat: np.ndarray
    pvalue: np.ndarray
    beta: np.ndarray
    alpha: np.ndarray


@dataclass
class OUFit:
    b: float
    theta: float
    mu: float
    sigma_eq: float
    half_life: float


def mackinnon_pvalue(stat, regression: str = "c", n: int = 2) -> np.ndarray:
    stat = np.asarray(stat, dtype=float)
    small = np.polyval(np.asarray(_tau_smallps[regression][n - 1])[::-1], stat)
    large = np.polyval(np.asarray(_tau_largeps[regression][n - 1])[::-1], stat)
    pvalue = norm.cdf(np.where(stat <= _tau_stars[regression][n - 1], small, large))
    pvalue = np.where(stat > _tau_maxs[regression][n - 1], 1.0, pvalue)
    return np.where(stat < _tau_mins[regression][n - 1], 0.0, pvalue)


def adf_statistic(residuals: np.ndarray, lags: int = 1) -> np.ndarray:
    diffs = np.diff(residuals, axis=0)
    rows = diffs.shape[0]
    target = diffs[lags:]
    regressors = [residuals[lags:rows]] + [diffs[lags - j:rows - j] for j in range(1, lags + 1)]
    design = np.stack(regressors, axis=-1)
    k = design.shape[-1]
    gram = np.einsum("tnk,tnl->nkl", design, design)
    moment = np.einsum("tnk,tn->nk", design, target)
    with np.errstate(divide="ignore", invalid="ignore"):
        inverse = np.linalg.pinv(gram)
        coef = np.einsum("nkl,nl->nk", inverse, moment)
        errors = target - np.einsum("tnk,nk->tn", design, coef)
        variance = (errors ** 2).sum(axis=0) / (target.shape[0] - k)
        stat = coef[:, 0] / np.sqrt(variance * inverse[:, 0, 0])
    scale = np.abs(residuals).max(axis=0)
    return np.where(scale > 1e-12, stat, np.nan)


def engle_granger(y, x, lags: int = 1) -> EngleGranger:
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if y.ndim == 1:
        y, x = y[:, None], x[:, None]
    x_centered = x - x.mean(axis=0)
    y_centered = y - y.mean(axis=0)
    beta = (x_centered * y_centered).sum(axis=0) / (x_centered ** 2).sum(axis=0)
    alpha = y.mean(axis=0) - beta * x.mean(axis=0)
    residuals = y - alpha - beta * x
    stat = adf_statistic(residuals, lags)
    return EngleGranger(stat, mackinnon_pvalue(stat), beta, alpha)


def benjamini_hochberg(pvalues, q: float = 0.05) -> np.ndarray:
    pvalues = np.asarray(pvalues, dtype=float)
    reject = np.zeros(pvalues.size, dtype=bool)
    if pvalues.size == 0:
        return reject
    order = np.argsort(pvalues)
    ranked = pvalues[order]
    passing = np.nonzero(ranked <= q * np.arange(1, pvalues.size + 1) / pvalues.size)[0]
    if passing.size:
        reject[order[: passing.max() + 1]] = True
    return reject


def fit_ou(spread) -> OUFit:
    spread = np.asarray(spread, dtype=float)
    lagged, current = spread[:-1], spread[1:]
    lagged_centered = lagged - lagged.mean()
    b = float((lagged_centered * (current - current.mean())).sum() / (lagged_centered ** 2).sum())
    a = current.mean() - b * lagged.mean()
    sigma = float(np.std(current - a - b * lagged, ddof=2))
    if not 0 < b < 1:
        return OUFit(b, np.nan, np.nan, np.nan, np.inf)
    theta = -np.log(b)
    return OUFit(b, theta, a / (1 - b), sigma / np.sqrt(1 - b * b), np.log(2) / theta)
