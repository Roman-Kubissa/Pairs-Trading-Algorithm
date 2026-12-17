import pandas as pd

from pairs_trading.membership import build_membership, canonical_sector, month_starts, normalize_name

CIK_HEADER = ["Symbol", "Security", "GICS Sector", "CIK"]
SECTOR_HEADER = ["Symbol", "Security", "GICS Sector"]
EARLY_HEADER = ["Company", "Ticker symbol", "Industry"]


class FakeStore:
    def __init__(self, revisions):
        self.frame = pd.DataFrame({
            "revid": [revid for revid, _, _ in revisions],
            "timestamp": pd.to_datetime([stamp for _, stamp, _ in revisions]),
        })
        self.texts = {revid: text for revid, _, text in revisions}

    def revisions(self):
        return self.frame

    def content(self, revid):
        return self.texts[revid]


def table(header, rows):
    lines = ['{| class="wikitable sortable"', "! " + " !! ".join(header)]
    for row in rows:
        lines += ["|-", "| " + " || ".join(row)]
    lines.append("|}")
    return "\n".join(lines)


def names(*items):
    return "==List==\n" + "\n".join(f"*[[{item}]]" for item in items) + "\n==Source==\n"


def build(revisions, dates):
    return build_membership(FakeStore(revisions), pd.to_datetime(dates), min_size=2, max_size=10)


def at(frame, date):
    return frame[frame["date"] == pd.Timestamp(date)]


def test_month_starts():
    assert month_starts("2005-01-01", "2005-03-31") == list(pd.to_datetime(["2005-01-01", "2005-02-01", "2005-03-01"]))


def test_normalize_name_drops_legal_suffixes_and_punctuation():
    assert normalize_name("Williams Cos.") == normalize_name("Williams Companies") == "williams"
    assert normalize_name("Louisiana-Pacific Corp.") == "louisiana pacific"


def test_canonical_sector():
    assert canonical_sector("Telecommunications Services") == "Telecommunication Services"
    assert canonical_sector(" information technology ") == "Information Technology"
    assert canonical_sector("Business Support Services") is None
    assert canonical_sector(None) is None


def test_snapshot_uses_latest_revision_before_date():
    first = table(SECTOR_HEADER, [("MMM", "3M", "Industrials"), ("ABT", "Abbott", "Health Care")])
    second = table(SECTOR_HEADER, [("MMM", "3M", "Industrials"), ("AAPL", "Apple Inc.", "Information Technology")])
    m = build([(1, "2010-01-15", first), (2, "2010-02-20", second)], ["2010-02-01", "2010-03-01"])
    assert set(at(m, "2010-02-01")["ticker"]) == {"MMM", "ABT"}
    assert set(at(m, "2010-03-01")["ticker"]) == {"MMM", "AAPL"}
    assert set(at(m, "2010-03-01")["revid"]) == {2}
    assert set(m["source"]) == {"table"}


def test_snapshot_walks_back_past_invalid_revision():
    good = table(SECTOR_HEADER, [("MMM", "3M", "Industrials"), ("ABT", "Abbott", "Health Care"), ("AAPL", "Apple", "Information Technology")])
    truncated = table(SECTOR_HEADER, [("MMM", "3M", "Industrials")])
    m = build([(1, "2010-01-10", good), (2, "2010-01-20", truncated)], ["2010-02-01"])
    assert set(m["revid"]) == {1}
    assert len(m) == 3


def test_dates_before_first_revision_are_backfilled():
    listing = names("3M Company", "Abbott Labs")
    later = table(EARLY_HEADER, [("3M Company", "MMM", "Industrial Conglomerates"), ("Abbott Labs", "ABT", "Pharmaceuticals")])
    m = build([(5, "2005-09-14", listing), (6, "2007-03-06", later)], ["2005-01-01", "2007-04-01"])
    early = at(m, "2005-01-01")
    assert set(early["source"]) == {"backfill"}
    assert set(early["revid"]) == {5}
    assert set(early["ticker"]) == {"MMM", "ABT"}


def test_name_list_mapped_to_tickers_with_aliases_and_unmatched_names():
    listing = names("3M Company", "Apple Computer", "Gone Corp.", "AT&T Corp.")
    later = table(EARLY_HEADER, [
        ("3M Company", "MMM", "Industrial Conglomerates"),
        ("Apple Inc.", "AAPL", "Computer Hardware"),
        ("AT&T Inc.", "T", "Integrated Telecommunication Services"),
    ])
    m = build([(1, "2006-01-10", listing), (2, "2007-03-06", later)], ["2006-02-01"])
    assert dict(zip(m["name"], m["ticker"])) == {"3M Company": "MMM", "Apple Computer": "AAPL", "Gone Corp.": "", "AT&T Corp.": ""}
    assert set(m["source"]) == {"names"}
    assert m.loc[m["ticker"] == "", "symbol"].eq("").all()


def test_sector_filled_from_sub_industry_then_neighbors():
    early = table(EARLY_HEADER, [("3M Company", "MMM", "Industrial Conglomerates"), ("Widget Co", "WID", "Widgets")])
    later = table(["Symbol", "Security", "GICS Sector", "GICS Sub Industry"], [
        ("MMM", "3M", "Industrials", "Industrial Conglomerates"),
        ("WID", "Widget", "Materials", "Specialty Chemicals"),
    ])
    m = build([(1, "2007-03-06", early), (2, "2015-01-05", later)], ["2007-04-01", "2015-02-01"])
    first = at(m, "2007-04-01").set_index("ticker")
    assert first.at["MMM", "sector"] == "Industrials"
    assert first.at["WID", "sector"] == "Materials"


def test_cik_rename_maps_symbol_to_latest_ticker():
    old = table(CIK_HEADER, [("FB", "Facebook", "Communication Services", "0001326801"), ("MMM", "3M", "Industrials", "0000066740")])
    new = table(CIK_HEADER, [("META", "Meta Platforms", "Communication Services", "0001326801"), ("MMM", "3M", "Industrials", "0000066740")])
    m = build([(1, "2021-01-01", old), (2, "2023-01-01", new)], ["2021-02-01", "2023-02-01"])
    assert set(m.loc[m["ticker"] == "FB", "symbol"]) == {"META"}
    assert set(m.loc[m["ticker"] == "META", "symbol"]) == {"META"}
    assert set(m.loc[m["ticker"] == "MMM", "symbol"]) == {"MMM"}


def test_dual_class_tickers_keep_their_own_symbols():
    shares = table(CIK_HEADER, [
        ("GOOGL", "Alphabet A", "Communication Services", "0001652044"),
        ("GOOG", "Alphabet C", "Communication Services", "0001652044"),
    ])
    m = build([(1, "2020-01-01", shares)], ["2020-02-01"])
    assert dict(zip(m["ticker"], m["symbol"])) == {"GOOGL": "GOOGL", "GOOG": "GOOG"}


def test_reference_revision_updates_symbols_but_is_not_a_snapshot():
    old = table(CIK_HEADER, [("FLT", "Fleetcor", "Information Technology", "0001175454"), ("MMM", "3M", "Industrials", "0000066740")])
    new = table(CIK_HEADER, [("CPAY", "Corpay", "Financials", "0001175454"), ("MMM", "3M", "Industrials", "0000066740")])
    m = build([(1, "2023-01-01", old), (2, "2025-01-01", new)], ["2023-02-01"])
    assert set(m["date"]) == {pd.Timestamp("2023-02-01")}
    assert dict(zip(m["ticker"], m["symbol"]))["FLT"] == "CPAY"


def test_cik_carried_to_earlier_rows_in_same_spell():
    no_cik = table(SECTOR_HEADER, [("FB", "Facebook", "Information Technology"), ("MMM", "3M", "Industrials")])
    with_cik = table(CIK_HEADER, [("FB", "Facebook", "Information Technology", "0001326801"), ("MMM", "3M", "Industrials", "0000066740")])
    renamed = table(CIK_HEADER, [("META", "Meta", "Communication Services", "0001326801"), ("MMM", "3M", "Industrials", "0000066740")])
    m = build([(1, "2013-12-15", no_cik), (2, "2014-01-15", with_cik), (3, "2022-07-01", renamed)], ["2014-01-01", "2014-02-01"])
    row = m[(m["date"] == pd.Timestamp("2014-01-01")) & (m["ticker"] == "FB")].iloc[0]
    assert row["cik"] == 1326801
    assert row["symbol"] == "META"


def test_reused_ticker_does_not_borrow_another_companys_prices():
    early = table(SECTOR_HEADER, [
        ("WM", "Washington Mutual", "Financials"),
        ("WMI", "Waste Management Inc.", "Industrials"),
        ("MMM", "3M", "Industrials"),
    ])
    late = table(CIK_HEADER, [("WM", "Waste Management Inc.", "Industrials", "0000823768"), ("MMM", "3M", "Industrials", "0000066740")])
    m = build([(1, "2008-01-01", early), (2, "2010-01-01", late)], ["2008-02-01", "2010-02-01"])
    first = at(m, "2008-02-01").set_index("ticker")
    assert first.loc["WM", "symbol"] == ""
    assert first.loc["WMI", "symbol"] == "WM"
    assert first.loc["WMI", "cik"] == 823768
    assert first.loc["MMM", "symbol"] == "MMM"
    assert at(m, "2010-02-01").set_index("ticker").loc["WM", "symbol"] == "WM"


def test_member_with_another_cik_than_the_current_holder_gets_no_symbol():
    before = table(CIK_HEADER, [("CB", "Chubb Corp.", "Financials", "0000020171"), ("ACE", "ACE Limited", "Financials", "0000896159")])
    after = table(CIK_HEADER, [("CB", "Chubb Limited", "Financials", "0000896159"), ("MMM", "3M", "Industrials", "0000066740")])
    m = build([(1, "2015-01-01", before), (2, "2016-02-01", after)], ["2015-02-01", "2016-03-01"])
    first = at(m, "2015-02-01").set_index("ticker")
    assert first.loc["CB", "symbol"] == ""
    assert first.loc["ACE", "symbol"] == "CB"
    assert at(m, "2016-03-01").set_index("ticker").loc["CB", "symbol"] == "CB"


def test_holding_company_reorganization_keeps_the_symbol():
    old = table(CIK_HEADER, [("BLK", "BlackRock", "Financials", "0001364742"), ("MMM", "3M", "Industrials", "0000066740")])
    new = table(CIK_HEADER, [("BLK", "BlackRock", "Financials", "0002012383"), ("MMM", "3M", "Industrials", "0000066740")])
    m = build([(1, "2020-01-01", old), (2, "2025-01-01", new)], ["2020-02-01"])
    assert at(m, "2020-02-01").set_index("ticker").loc["BLK", "symbol"] == "BLK"


def test_renamed_member_without_cik_keeps_the_symbol_when_holder_arrived_later():
    early = table(SECTOR_HEADER, [("TEL", "Tyco Electronics", "Information Technology"), ("MMM", "3M", "Industrials")])
    late = table(CIK_HEADER, [("TEL", "TE Connectivity", "Information Technology", "0001385157"), ("MMM", "3M", "Industrials", "0000066740")])
    m = build([(1, "2009-01-01", early), (2, "2015-01-01", late)], ["2009-02-01", "2015-02-01"])
    assert at(m, "2009-02-01").set_index("ticker").loc["TEL", "symbol"] == "TEL"


def test_known_reused_ticker_gets_no_symbol():
    early = table(SECTOR_HEADER, [("MNST", "Monster Worldwide", "Industrials"), ("MMM", "3M", "Industrials")])
    late = table(CIK_HEADER, [("MNST", "Monster Beverage", "Consumer Staples", "0000865752"), ("MMM", "3M", "Industrials", "0000066740")])
    m = build([(1, "2008-01-01", early), (2, "2015-01-01", late)], ["2008-02-01", "2015-02-01"])
    assert at(m, "2008-02-01").set_index("ticker").loc["MNST", "symbol"] == ""
    assert at(m, "2015-02-01").set_index("ticker").loc["MNST", "symbol"] == "MNST"
