import numpy as np
import pandas as pd
import pytest

from pairs_trading.prices import build_panel, coverage, download_yahoo, load_csv_prices, yahoo_symbol


def business_days(start, periods):
    return pd.bdate_range(start, periods=periods)


def test_yahoo_symbol_uses_dashes_for_share_classes():
    assert yahoo_symbol("BRK.B") == "BRK-B"
    assert yahoo_symbol("MMM") == "MMM"


def test_build_panel_fills_short_interior_gaps_but_not_delisting_tail():
    days = business_days("2010-01-04", 20)
    a = pd.Series(np.arange(20, dtype=float) + 100, index=days)
    a.iloc[5:8] = np.nan
    b = pd.Series(np.arange(20, dtype=float) + 50, index=days)
    b.iloc[12:] = np.nan
    c = pd.Series(np.arange(20, dtype=float) + 10, index=days)
    panel = build_panel({"A": a, "B": b, "C": c}, "2010-01-01", "2010-12-31")
    assert panel["A"].iloc[5:8].tolist() == [104.0, 104.0, 104.0]
    assert panel["B"].iloc[12:].isna().all()
    assert panel["B"].iloc[11] == 61.0


def test_build_panel_leaves_long_gaps_partly_missing():
    days = business_days("2010-01-04", 30)
    a = pd.Series(1.0, index=days)
    a.iloc[5:15] = np.nan
    other = pd.Series(2.0, index=days)
    panel = build_panel({"A": a, "B": other, "C": other}, "2010-01-01", "2010-12-31", max_gap=5)
    assert panel["A"].iloc[5:10].notna().all()
    assert panel["A"].iloc[10:15].isna().all()


def test_build_panel_drops_dates_with_sparse_data():
    days = business_days("2010-01-04", 10)
    full = {name: pd.Series(1.0, index=days) for name in "ABCD"}
    holiday = pd.Timestamp("2010-01-09")
    full["A"] = pd.concat([full["A"], pd.Series([1.0], index=[holiday])]).sort_index()
    panel = build_panel(full, "2010-01-01", "2010-12-31")
    assert holiday not in panel.index
    assert len(panel) == 10


def test_build_panel_respects_date_range():
    days = business_days("2010-01-04", 10)
    panel = build_panel({"A": pd.Series(1.0, index=days), "B": pd.Series(1.0, index=days)}, "2010-01-06", "2010-01-08")
    assert list(panel.index) == list(pd.to_datetime(["2010-01-06", "2010-01-07", "2010-01-08"]))


def test_load_csv_long_format_normalizes_columns_and_symbols(tmp_path):
    path = tmp_path / "prices.csv"
    pd.DataFrame({
        "Date": ["2010-01-04", "2010-01-05", "2010-01-04"],
        "Ticker": ["brk-b", "brk-b", "MMM"],
        "Adj Close": [70.0, 71.0, 80.0],
    }).to_csv(path, index=False)
    series = load_csv_prices(path)
    assert set(series) == {"BRK.B", "MMM"}
    assert series["BRK.B"].tolist() == [70.0, 71.0]


def test_load_csv_directory_of_files(tmp_path):
    pd.DataFrame({"date": ["2010-01-04", "2010-01-05"], "close": [1.0, 2.0]}).to_csv(tmp_path / "MMM.csv", index=False)
    series = load_csv_prices(tmp_path)
    assert list(series) == ["MMM"]
    assert series["MMM"].index[0] == pd.Timestamp("2010-01-04")


def test_load_csv_rejects_unknown_layout(tmp_path):
    path = tmp_path / "prices.csv"
    pd.DataFrame({"when": ["2010-01-04"], "what": [1.0]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_csv_prices(path)


def test_download_yahoo_caches_and_records_missing_symbols(tmp_path):
    days = business_days("2010-01-04", 3)
    calls = []

    def fake(symbols, start, end):
        calls.append(list(symbols))
        frame = pd.DataFrame(index=days)
        for symbol in symbols:
            if symbol in ("MMM", "BRK-B"):
                frame[symbol] = [1.0, 2.0, 3.0]
        return frame

    series, missing = download_yahoo(["MMM", "BRK.B", "GONE"], "2010-01-01", "2010-02-01", tmp_path, downloader=fake, pause=0)
    assert set(series) == {"MMM", "BRK.B"}
    assert missing == ["GONE"]
    assert series["BRK.B"].tolist() == [1.0, 2.0, 3.0]
    calls.clear()
    series, missing = download_yahoo(["MMM", "BRK.B", "GONE"], "2010-01-01", "2010-02-01", tmp_path, downloader=fake, pause=0)
    assert set(series) == {"MMM", "BRK.B"}
    assert all("MMM" not in batch and "BRK-B" not in batch for batch in calls)


def test_download_yahoo_survives_downloader_errors(tmp_path):
    def broken(symbols, start, end):
        raise RuntimeError("rate limited")

    series, missing = download_yahoo(["MMM"], "2010-01-01", "2010-02-01", tmp_path, downloader=broken, pause=0)
    assert series == {}
    assert missing == ["MMM"]


def test_coverage_counts_members_tickers_and_priced_symbols():
    days = business_days("2010-01-04", 5)
    panel = pd.DataFrame({"MMM": 1.0}, index=days)
    membership = pd.DataFrame({
        "date": pd.to_datetime(["2010-01-01"] * 3),
        "ticker": ["MMM", "GONE", ""],
        "symbol": ["MMM", "GONE", ""],
    })
    table = coverage(membership, panel)
    row = table.iloc[0]
    assert (row["members"], row["with_ticker"], row["with_prices"]) == (3, 2, 1)


def test_download_yahoo_refetches_when_the_date_range_changes(tmp_path):
    calls = []

    def fake(symbols, start, end):
        calls.append((str(start), str(end)))
        days = pd.bdate_range(start, end, inclusive="left")
        return pd.DataFrame({symbol: range(1, len(days) + 1) for symbol in symbols}, index=days, dtype=float)

    download_yahoo(["MMM"], "2010-01-01", "2010-02-01", tmp_path, downloader=fake, pause=0)
    series, _ = download_yahoo(["MMM"], "2010-01-01", "2010-03-01", tmp_path, downloader=fake, pause=0)
    assert calls == [("2010-01-01", "2010-02-01"), ("2010-01-01", "2010-03-01")]
    assert series["MMM"].index.max() == pd.Timestamp("2010-02-26")
