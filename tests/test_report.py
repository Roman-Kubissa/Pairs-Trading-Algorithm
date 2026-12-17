import pandas as pd
import yaml

from pairs_trading.cli import main
from pairs_trading.config import Config
from pairs_trading.engine import run_backtest
from pairs_trading.report import write_report
from test_engine import world

SECTORS = {"AAA": "S", "BBB": "S", "CCC": "S", "DDD": "S"}


def test_write_report_creates_tables_figure_and_summary(tmp_path):
    membership, panel = world(SECTORS)
    config = Config(start="2010-01-01", end="2011-12-31")
    result = run_backtest(membership, panel, config)
    write_report(result, membership, panel, config, tmp_path)
    for name in ["daily_returns.csv", "cohorts.csv", "trades.csv", "selection.csv", "coverage.csv", "periods.csv"]:
        assert (tmp_path / name).exists()
    assert (tmp_path / "figures" / "cumulative_returns.png").stat().st_size > 10_000
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "Cointegration" in summary and "GGR distance" in summary
    assert "| Before costs |" in summary and "| After costs |" in summary
    daily = pd.read_csv(tmp_path / "daily_returns.csv", index_col=0, parse_dates=True)
    assert daily.shape == result.daily.shape


def test_cli_backtest_reads_data_dir_and_writes_results(tmp_path):
    membership, panel = world(SECTORS)
    data = tmp_path / "data"
    data.mkdir()
    membership.to_parquet(data / "membership.parquet")
    panel.to_parquet(data / "prices.parquet")
    config = {"start": "2010-01-01", "end": "2011-12-31", "results_dir": str(tmp_path / "results"),
              "data": {"dir": str(data)}}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert main(["backtest", "--config", str(path)]) == 0
    assert (tmp_path / "results" / "summary.md").exists()
