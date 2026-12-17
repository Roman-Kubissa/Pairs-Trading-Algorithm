from dataclasses import dataclass

import numpy as np


@dataclass
class KalmanOut:
    beta: np.ndarray
    alpha: np.ndarray
    innovation: np.ndarray
    variance: np.ndarray


def kalman_hedge(y, x, beta0: float, alpha0: float, ve: float, delta: float, p0) -> KalmanOut:
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    n = len(y)
    state = np.array([beta0, alpha0], dtype=float)
    cov = np.array(p0, dtype=float)
    drift = delta * ve * np.eye(2)
    beta, alpha = np.empty(n), np.empty(n)
    innovation, variance = np.full(n, np.nan), np.full(n, np.nan)
    for t in range(n):
        cov = cov + drift
        if np.isfinite(y[t]) and np.isfinite(x[t]):
            h = np.array([x[t], 1.0])
            q = float(h @ cov @ h) + ve
            error = y[t] - float(h @ state)
            gain = cov @ h / q
            state = state + gain * error
            cov = cov - np.outer(gain, h @ cov)
            innovation[t], variance[t] = error, q
        beta[t], alpha[t] = state
    return KalmanOut(beta, alpha, innovation, variance)
