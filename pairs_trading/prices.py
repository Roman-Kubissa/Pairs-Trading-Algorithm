import logging
import time
from pathlib import Path

import pandas as pd

DATE_COLUMNS = ("date", "datetime", "timestamp")
SYMBOL_COLUMNS = ("symbol", "ticker")
PRICE_COLUMNS = ("adj close", "adj_close", "adjclose", "adjusted_close", "close", "price")


def yahoo_symbol(symbol: str) -> str:
    return symbol.replace(".", "-")


def normalize_symbol(symbol) -> str:
    return str(symbol).strip().upper().replace("-", ".").replace("/", ".")


def _yfinance_close(symbols: list[str], start, end) -> pd.DataFrame:
    import yfinance as yf

    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    data = yf.download(
        symbols, start=str(start), end=str(end), auto_adjust=True, actions=False,
        progress=False, threads=True, group_by="column",
    )
    if data is None or data.empty:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        close = data["Close"]
    else:
        close = data[["Close"]].set_axis(symbols[:1], axis=1)
    if close.index.tz is not None:
        close.index = close.index.tz_localize(None)
    return close


def _cache_path(cache_dir: Path, symbol: str, start, end) -> Path:
    return cache_dir / f"px_{yahoo_symbol(symbol)}_{pd.Timestamp(start):%Y%m%d}_{pd.Timestamp(end):%Y%m%d}.csv"


def download_yahoo(symbols, start, end, cache_dir, batch: int = 50, pause: float = 1.0, passes: int = 2, downloader=None):
    downloader = downloader or _yfinance_close
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    wanted = list(dict.fromkeys(symbol for symbol in symbols if symbol))
    series = {}
    for symbol in wanted:
        path = _cache_path(cache_dir, symbol, start, end)
        if path.exists():
            series[symbol] = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    for _ in range(passes):
        todo = [symbol for symbol in wanted if symbol not in series]
        for first in range(0, len(todo), batch):
            chunk = todo[first:first + batch]
            try:
                close = downloader([yahoo_symbol(symbol) for symbol in chunk], start, end)
            except Exception:
                close = pd.DataFrame()
            for symbol in chunk:
                column = yahoo_symbol(symbol)
                if column not in close.columns:
                    continue
                values = close[column].dropna().rename("close")
                if len(values):
                    values.to_frame().to_csv(_cache_path(cache_dir, symbol, start, end))
                    series[symbol] = values
            time.sleep(pause)
    missing = [symbol for symbol in wanted if symbol not in series]
    return series, missing


def _pick(columns, options):
    lookup = {str(column).strip().lower(): column for column in columns}
    return next((lookup[option] for option in options if option in lookup), None)


def _series(frame: pd.DataFrame, date_column, price_column) -> pd.Series:
    values = pd.Series(frame[price_column].astype(float).values, index=pd.to_datetime(frame[date_column]))
    return values[~values.index.duplicated(keep="last")].sort_index().dropna()


def load_csv_prices(path) -> dict[str, pd.Series]:
    path = Path(path)
    if path.is_dir():
        series = {}
        for file in sorted(path.glob("*.csv")):
            frame = pd.read_csv(file)
            date_column, price_column = _pick(frame.columns, DATE_COLUMNS), _pick(frame.columns, PRICE_COLUMNS)
            if date_column is None or price_column is None:
                raise ValueError(f"{file.name} needs a date column and a close or adj close column")
            series[normalize_symbol(file.stem)] = _series(frame, date_column, price_column)
        return series
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    date_column = _pick(frame.columns, DATE_COLUMNS)
    symbol_column = _pick(frame.columns, SYMBOL_COLUMNS)
    price_column = _pick(frame.columns, PRICE_COLUMNS)
    if date_column is None or symbol_column is None or price_column is None:
        raise ValueError("price file needs date, symbol (or ticker) and close (or adj close) columns")
    keys = frame[symbol_column].map(normalize_symbol)
    return {symbol: _series(group, date_column, price_column) for symbol, group in frame.groupby(keys)}


def build_panel(series: dict, start, end, max_gap: int = 5, min_coverage: float = 0.5) -> pd.DataFrame:
    if not series:
        return pd.DataFrame()
    panel = pd.concat(series, axis=1).sort_index()
    panel.index = pd.to_datetime(panel.index)
    panel = panel.loc[pd.Timestamp(start):pd.Timestamp(end)]
    counts = panel.notna().sum(axis=1)
    typical = counts.rolling(63, center=True, min_periods=1).median()
    panel = panel[counts >= min_coverage * typical]
    return panel.ffill(limit=max_gap, limit_area="inside").astype(float)


def coverage(membership: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for date, group in membership.groupby("date"):
        position = panel.index.searchsorted(date)
        priced = set()
        if position < len(panel):
            day = panel.iloc[position]
            priced = set(day.index[day.notna()])
        rows.append({
            "date": date,
            "members": len(group),
            "with_ticker": int((group["ticker"] != "").sum()),
            "with_prices": int(group["symbol"].isin(priced).sum()),
        })
    return pd.DataFrame(rows)
