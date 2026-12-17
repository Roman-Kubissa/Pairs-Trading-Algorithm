import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .config import CointegrationConfig
from .kalman import kalman_hedge
from .stats import benjamini_hochberg, engle_granger, fit_ou

COINTEGRATION_COLUMNS = ["sector", "y", "x", "stat", "pvalue", "beta", "alpha", "resid_var", "half_life"]
DISTANCE_COLUMNS = ["y", "x", "ssd", "sigma"]


def formation_universe(membership: pd.DataFrame, panel: pd.DataFrame, trading_start, formation_start) -> pd.DataFrame:
    trading_start, formation_start = pd.Timestamp(trading_start), pd.Timestamp(formation_start)
    members = membership[(membership["date"] == trading_start) & (membership["symbol"].fillna("") != "")]
    window = panel.loc[formation_start:trading_start - pd.Timedelta(days=1)]
    complete = window.columns[window.notna().all().to_numpy()] if len(window) else []
    members = members[members["symbol"].isin(complete)].sort_values("symbol").drop_duplicates("symbol")
    with_cik = members["cik"].notna()
    members = pd.concat([members[with_cik].drop_duplicates("cik"), members[~with_cik]]).sort_values("symbol")
    return members[["symbol", "ticker", "sector", "cik"]].reset_index(drop=True)


def _sector_tests(values: np.ndarray, lags: int, chunk: int):
    first, second = np.triu_indices(values.shape[1], 1)
    for start in range(0, len(first), chunk):
        a, b = first[start:start + chunk], second[start:start + chunk]
        forward = engle_granger(values[:, a], values[:, b], lags)
        backward = engle_granger(values[:, b], values[:, a], lags)
        use_forward = forward.stat <= backward.stat
        yield {
            "y": np.where(use_forward, a, b),
            "x": np.where(use_forward, b, a),
            "stat": np.where(use_forward, forward.stat, backward.stat),
            "pvalue": np.maximum(forward.pvalue, backward.pvalue),
            "beta": np.where(use_forward, forward.beta, backward.beta),
            "alpha": np.where(use_forward, forward.alpha, backward.alpha),
        }


def select_cointegrated(logp: pd.DataFrame, sectors: pd.Series, config: CointegrationConfig, chunk: int = 4000):
    sectors = sectors.reindex(logp.columns).dropna()
    frames = []
    for sector in sorted(sectors.unique()):
        symbols = np.asarray(sectors.index[sectors == sector])
        if len(symbols) < 2:
            continue
        for block in _sector_tests(logp[symbols].to_numpy(dtype=float), config.adf_lags, chunk):
            block["y"], block["x"] = symbols[block["y"]], symbols[block["x"]]
            frames.append(pd.DataFrame({"sector": sector, **block}))
    tests = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COINTEGRATION_COLUMNS[:7])
    found = tests[benjamini_hochberg(tests["pvalue"].to_numpy(dtype=float), config.fdr_q)].copy()
    resid_var, half_life = [], []
    for row in found.itertuples():
        residual = logp[row.y].to_numpy() - row.alpha - row.beta * logp[row.x].to_numpy()
        resid_var.append(float(residual.var(ddof=2)))
        half_life.append(fit_ou(residual).half_life)
    found["resid_var"], found["half_life"] = resid_var, half_life
    keep = (found["beta"] > 0) & found["half_life"].between(config.min_half_life, config.max_half_life)
    eligible = found[keep].sort_values(["pvalue", "half_life", "y", "x"])
    pairs = eligible.head(config.max_pairs)[COINTEGRATION_COLUMNS].reset_index(drop=True)
    info = {
        "tests": len(tests),
        "raw_5pct": int((tests["pvalue"].to_numpy(dtype=float) < 0.05).sum()),
        "discoveries": len(found),
        "eligible": len(eligible),
        "selected": len(pairs),
    }
    return pairs, info


def select_distance(prices: pd.DataFrame, n: int) -> pd.DataFrame:
    if prices.shape[1] < 2 or len(prices) < 2:
        return pd.DataFrame(columns=DISTANCE_COLUMNS)
    values = (prices / prices.iloc[0]).to_numpy(dtype=float)
    ssd = cdist(values.T, values.T, "sqeuclidean")
    np.fill_diagonal(ssd, np.inf)
    partners = {tuple(sorted((i, int(j)))) for i, j in enumerate(ssd.argmin(axis=1))}
    rows = []
    for i, j in sorted(partners):
        sigma = float(np.std(values[:, i] - values[:, j], ddof=1))
        if sigma > 0:
            rows.append({"y": prices.columns[i], "x": prices.columns[j], "ssd": float(ssd[i, j]), "sigma": sigma})
    pairs = pd.DataFrame(rows, columns=DISTANCE_COLUMNS)
    return pairs.sort_values(["ssd", "y", "x"]).head(n).reset_index(drop=True)


def cointegration_signals(pair, formation: pd.DataFrame, trading: pd.DataFrame, config: CointegrationConfig):
    x_formation = formation[pair["x"]].to_numpy(dtype=float)
    design = np.column_stack([x_formation, np.ones(len(x_formation))])
    ve = float(pair["resid_var"])
    out = kalman_hedge(
        trading[pair["y"]].to_numpy(dtype=float), trading[pair["x"]].to_numpy(dtype=float),
        float(pair["beta"]), float(pair["alpha"]), ve, config.kalman_delta, ve * np.linalg.inv(design.T @ design),
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        z = out.innovation / np.sqrt(out.variance)
    return z, out.beta


def distance_signals(pair, trading: pd.DataFrame, base: pd.Series):
    spread = trading[pair["y"]] / base[pair["y"]] - trading[pair["x"]] / base[pair["x"]]
    z = (spread / pair["sigma"]).to_numpy(dtype=float)
    return z, np.ones(len(z))
