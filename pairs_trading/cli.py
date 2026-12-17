import argparse
from pathlib import Path

import pandas as pd

from .config import Config, load_config
from .engine import run_backtest
from .membership import build_membership, month_starts
from .prices import build_panel, download_yahoo, load_csv_prices
from .report import write_report
from .wikipedia import RevisionStore


def build_membership_file(config: Config) -> Path:
    data = Path(config.data.dir)
    data.mkdir(parents=True, exist_ok=True)
    membership = build_membership(RevisionStore(data / "wikipedia"), month_starts(config.start, config.end))
    path = data / "membership.parquet"
    membership.to_parquet(path)
    symbols = set(membership["symbol"]) - {""}
    print(f"membership: {membership['date'].nunique()} monthly snapshots, {len(symbols)} price symbols -> {path}")
    return path


def build_price_file(config: Config) -> Path:
    data = Path(config.data.dir)
    membership = pd.read_parquet(data / "membership.parquet")
    symbols = sorted(set(membership["symbol"]) - {""})
    if config.data.source == "yahoo":
        start = (pd.Timestamp(config.start) - pd.DateOffset(months=1)).date()
        end = (pd.Timestamp(config.end) + pd.Timedelta(days=1)).date()
        series, missing = download_yahoo(symbols, start, end, data / "yahoo")
    elif config.data.source == "csv":
        if not config.data.csv_path:
            raise ValueError("data.csv_path must point to a price file or folder when data.source is csv")
        loaded = load_csv_prices(config.data.csv_path)
        series = {symbol: loaded[symbol] for symbol in symbols if symbol in loaded}
        missing = [symbol for symbol in symbols if symbol not in loaded]
    else:
        raise ValueError(f"unknown data.source {config.data.source!r}; use yahoo or csv")
    panel = build_panel(series, config.start, config.end)
    path = data / "prices.parquet"
    panel.to_parquet(path)
    (data / "missing_symbols.txt").write_text("\n".join(missing) + "\n", encoding="utf-8")
    print(f"prices: {len(series)} of {len(symbols)} symbols priced, {len(missing)} missing, "
          f"{len(panel)} trading days -> {path}")
    return path


def _progress(row: dict) -> None:
    if row["cohort"].month == 1:
        print(f"  {row['cohort']:%Y-%m}: universe {row['universe']}, tests {row['tests']}, "
              f"BH discoveries {row['discoveries']}, cointegrated pairs {row['selected']}")


def backtest(config: Config) -> Path:
    data = Path(config.data.dir)
    membership = pd.read_parquet(data / "membership.parquet")
    panel = pd.read_parquet(data / "prices.parquet")
    result = run_backtest(membership, panel, config, progress=_progress)
    out = write_report(result, membership, panel, config, config.results_dir)
    print(f"results -> {out / 'summary.md'}")
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="pairs-trading", description="S&P 500 pairs trading research pipeline")
    parser.add_argument("command", choices=["membership", "prices", "backtest", "all"])
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.command in ("membership", "all"):
        build_membership_file(config)
    if args.command in ("prices", "all"):
        build_price_file(config)
    if args.command in ("backtest", "all"):
        backtest(config)
    return 0
