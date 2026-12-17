import numpy as np
import pandas as pd
from scipy.stats import norm

TRADING_DAYS = 252
PERIODS = [
    ("Full sample", None, None),
    ("2006-2007", "2006", "2007"),
    ("2008-2009", "2008", "2009"),
    ("2010-2012", "2010", "2012"),
    ("2013-2023", "2013", "2023"),
]


def newey_west(returns, lags: int | None = None) -> tuple[float, float]:
    values = np.asarray(returns, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n < 3:
        return np.nan, np.nan
    if lags is None:
        lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    errors = values - values.mean()
    variance = errors @ errors / n
    for lag in range(1, min(lags, n - 1) + 1):
        variance += 2 * (1 - lag / (lags + 1)) * (errors[lag:] @ errors[:-lag]) / n
    if variance <= 0:
        return np.nan, np.nan
    t = values.mean() / np.sqrt(variance / n)
    return float(t), float(2 * norm.sf(abs(t)))


def summarize(returns: pd.Series) -> dict:
    returns = returns.dropna()
    mean, std = returns.mean(), returns.std()
    wealth = (1 + returns).cumprod()
    t, p = newey_west(returns)
    return {
        "days": len(returns),
        "ann_return": mean * TRADING_DAYS,
        "ann_vol": std * np.sqrt(TRADING_DAYS),
        "sharpe": mean / std * np.sqrt(TRADING_DAYS) if std > 0 else np.nan,
        "max_drawdown": float((wealth / wealth.cummax().clip(lower=1) - 1).min()) if len(returns) else np.nan,
        "cumulative": float(wealth.iloc[-1] - 1) if len(returns) else np.nan,
        "nw_t": t,
        "nw_p": p,
    }


def crisis_share(returns: pd.Series) -> float:
    total = returns.sum()
    return float(returns.loc["2008":"2009"].sum() / total) if total > 0 else np.nan


def period_table(daily: pd.DataFrame, periods=PERIODS) -> pd.DataFrame:
    rows = []
    for column in daily.columns:
        for name, first, last in periods:
            rows.append({"series": column, "period": name, **summarize(daily[column].loc[first:last])})
    return pd.DataFrame(rows)
