import re

import pandas as pd

from pairs_trading.wikitext import parse_constituents, parse_name_list

OUTPUT = ["date", "ticker", "name", "sector", "sub_industry", "cik", "symbol", "revid", "revision_time", "source"]

SECTORS = {
    "communication services": "Communication Services",
    "consumer discretionary": "Consumer Discretionary",
    "consumer staples": "Consumer Staples",
    "energy": "Energy",
    "financials": "Financials",
    "health care": "Health Care",
    "industrials": "Industrials",
    "information technology": "Information Technology",
    "materials": "Materials",
    "real estate": "Real Estate",
    "utilities": "Utilities",
    "telecommunication services": "Telecommunication Services",
    "telecommunications services": "Telecommunication Services",
}

NAME_ALIASES = {
    "Apple Computer": "AAPL",
    "Amerada Hess": "HES",
    "Computer Associates Intl.": "CA",
    "PNC Bank Corp.": "PNC",
    "SBC Communications Inc.": "T",
    "AT&T Corp.": "",
    "St. Paul Travelers Cos.": "TRV",
    "Thermo Electron": "TMO",
    "UnumProvident Corp.": "UNM",
    "ITT Industries, Inc.": "ITT",
    "Starwood Hotel and Resorts Worldwide": "HOT",
    "Apartment Investment & Mgmt'A'": "AIV",
    "Health Management Assoc.": "HMA",
}

NO_PRICE_NAMES = {"Monster Worldwide", "Trane Inc."}
LEGAL_WORDS = {
    "inc", "incorporated", "corp", "corporation", "co", "company", "companies", "cos",
    "ltd", "limited", "plc", "the", "llc", "lp", "sa", "nv", "ag",
}

SPELL_GAP = pd.Timedelta(days=45)


def month_starts(start, end) -> list[pd.Timestamp]:
    return list(pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="MS"))


def normalize_name(name) -> str:
    text = str(name or "").lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return " ".join(word for word in text.split() if word not in LEGAL_WORDS)


def canonical_sector(value) -> str | None:
    if not isinstance(value, str):
        return None
    return SECTORS.get(" ".join(value.lower().split()))


def _parse_revision(text: str) -> tuple[str, pd.DataFrame]:
    table = parse_constituents(text)
    if len(table):
        return "table", table
    listing = parse_name_list(text)
    frame = pd.DataFrame({
        "ticker": [""] * len(listing),
        "name": listing,
        "sector": [None] * len(listing),
        "sub_industry": [None] * len(listing),
        "cik": pd.array([pd.NA] * len(listing), dtype="Int64"),
    })
    return "names", frame


class _Resolver:
    def __init__(self, store, min_size: int, max_size: int, max_walk: int = 60):
        self.store = store
        self.revisions = store.revisions().sort_values("timestamp").reset_index(drop=True)
        self.min_size = min_size
        self.max_size = max_size
        self.max_walk = max_walk
        self.cache = {}

    def parsed(self, revid) -> tuple[str, pd.DataFrame]:
        if revid not in self.cache:
            self.cache[revid] = _parse_revision(self.store.content(revid))
        return self.cache[revid]

    def valid(self, revid) -> bool:
        return self.min_size <= len(self.parsed(revid)[1]) <= self.max_size

    def candidates(self, dates) -> list[int]:
        stamps = self.revisions["timestamp"]
        picks = []
        for date in dates:
            earlier = self.revisions.index[stamps < date]
            index = earlier[-1] if len(earlier) else 0
            picks.append(int(self.revisions.at[index, "revid"]))
        return picks

    def resolve(self, date) -> tuple[int, bool]:
        stamps = self.revisions["timestamp"]
        for index in list(self.revisions.index[stamps < date][::-1])[: self.max_walk]:
            if self.valid(self.revisions.at[index, "revid"]):
                return index, False
        for index in list(self.revisions.index[stamps >= date])[: self.max_walk]:
            if self.valid(self.revisions.at[index, "revid"]):
                return index, True
        raise RuntimeError(f"no valid revision found near {pd.Timestamp(date).date()}")


def _spells(m: pd.DataFrame) -> pd.Series:
    order = m.sort_values(["ticker", "date"])
    breaks = order.groupby("ticker")["date"].diff() > SPELL_GAP
    return breaks.groupby(order["ticker"]).cumsum().reindex(m.index)


def _nearest(m: pd.DataFrame, column: str, keys: list[str]) -> pd.Series:
    values = m[column].copy()
    eligible = m["ticker"] != ""
    known = m[eligible & m[column].notna()][keys + ["date", column]].sort_values("date")
    missing = m[eligible & m[column].isna()][keys + ["date"]].sort_values("date")
    if known.empty or missing.empty:
        return values
    filled = pd.merge_asof(missing.reset_index(), known, on="date", by=keys, direction="nearest").set_index("index")
    values.loc[filled.index] = filled[column]
    return values


def _map_names(m: pd.DataFrame, reference: pd.DataFrame | None) -> pd.DataFrame:
    sources = [m[m["kind"] == "table"].sort_values("date")[["name", "ticker"]]]
    if reference is not None:
        sources.append(reference[["name", "ticker"]])
    lookup = {}
    for frame in sources:
        for name, ticker in zip(frame["name"], frame["ticker"]):
            key = normalize_name(name)
            if key and key not in lookup:
                lookup[key] = ticker
    lists = m["kind"] == "names"
    m.loc[lists, "ticker"] = [
        NAME_ALIASES.get(name, lookup.get(normalize_name(name), "")) for name in m.loc[lists, "name"]
    ]
    repeated = lists & (m["ticker"] != "") & m.duplicated(["date", "ticker"])
    m.loc[repeated, "ticker"] = ""
    return m


def _fill_sectors(m: pd.DataFrame) -> pd.DataFrame:
    m["sector"] = m["sector"].map(canonical_sector)
    known = m.dropna(subset=["sector", "sub_industry"])
    by_sub = known.groupby(known["sub_industry"].str.lower().str.strip())["sector"].agg(lambda s: s.mode().iloc[0])
    missing = m["sector"].isna() & m["sub_industry"].notna()
    m.loc[missing, "sector"] = m.loc[missing, "sub_industry"].str.lower().str.strip().map(by_sub)
    m["sector"] = _nearest(m, "sector", ["ticker", "spell"])
    m["sector"] = _nearest(m, "sector", ["ticker"])
    return m


def _symbols(m: pd.DataFrame, reference: pd.DataFrame | None) -> list[str]:
    frames = [m[["date", "ticker", "cik"]]]
    if reference is not None:
        frames.append(reference[["date", "ticker", "cik"]])
    rows = pd.concat(frames, ignore_index=True).dropna(subset=["cik"])
    rows = rows[rows["ticker"] != ""]
    newest = rows["date"] == rows.groupby("cik")["date"].transform("max")
    latest = rows[newest].groupby("cik")["ticker"].agg(lambda s: sorted(set(s)))

    def pick(ticker, cik):
        if not ticker:
            return ""
        if pd.isna(cik) or cik not in latest.index:
            return ticker
        current = latest[cik]
        return ticker if ticker in current else current[0]

    return [pick(ticker, cik) for ticker, cik in zip(m["ticker"], m["cik"])]


def _with_reference(m: pd.DataFrame, reference: pd.DataFrame | None, columns: list[str]) -> pd.DataFrame:
    frames = [m[columns]]
    if reference is not None:
        frames.append(reference.assign(symbol=reference["ticker"])[columns])
    return pd.concat(frames, ignore_index=True)


def _cik_from_names(m: pd.DataFrame, reference: pd.DataFrame | None) -> pd.Series:
    known = _with_reference(m, reference, ["name", "cik"]).dropna(subset=["cik"])
    choices = known.groupby(known["name"].map(normalize_name))["cik"].agg(lambda s: set(s))
    unique = {key: next(iter(values)) for key, values in choices.items() if key and len(values) == 1}
    missing = m["cik"].isna() & (m["ticker"] != "")
    cik = m["cik"].astype("Int64")
    cik.loc[missing] = pd.array([unique.get(normalize_name(name)) for name in m.loc[missing, "name"]], dtype="Int64")
    return cik


def _drop_borrowed(m: pd.DataFrame, reference: pd.DataFrame | None) -> list[str]:
    rows = _with_reference(m, reference, ["date", "symbol", "name", "cik"])
    known = rows.dropna(subset=["cik"])
    first_seen = known.groupby("cik")["date"].min()
    last_seen = known.groupby("cik")["date"].max()
    names = known.groupby("cik")["name"].agg(lambda s: {normalize_name(name) for name in s})
    priced = rows[rows["symbol"] != ""]
    last = priced[priced["date"] == priced.groupby("symbol")["date"].transform("max")].dropna(subset=["cik"])
    holder = last.groupby("symbol")["cik"].first()

    def keep(symbol, name, cik, date):
        if name in NO_PRICE_NAMES:
            return ""
        if not symbol or symbol not in holder.index:
            return symbol
        owner = holder[symbol]
        if pd.notna(cik):
            return "" if cik != owner and first_seen[owner] <= last_seen[cik] else symbol
        if normalize_name(name) in names.get(owner, set()):
            return symbol
        return "" if first_seen[owner] <= date else symbol

    return [keep(*row) for row in zip(m["symbol"], m["name"], m["cik"], m["date"])]


def build_membership(store, dates, min_size: int = 440, max_size: int = 520, reference_date=None) -> pd.DataFrame:
    resolver = _Resolver(store, min_size, max_size)
    revisions = resolver.revisions
    dates = [pd.Timestamp(date) for date in dates]
    if reference_date is None:
        reference_date = revisions["timestamp"].max() + pd.Timedelta(seconds=1)
    if hasattr(store, "prefetch"):
        store.prefetch(resolver.candidates(dates + [pd.Timestamp(reference_date)]))
    snapshots = []
    for date in dates:
        index, backfill = resolver.resolve(date)
        revid = int(revisions.at[index, "revid"])
        kind, frame = resolver.parsed(revid)
        snapshots.append(frame.assign(
            date=date,
            revid=revid,
            revision_time=revisions.at[index, "timestamp"],
            kind=kind,
            source="backfill" if backfill else kind,
        ))
    index, _ = resolver.resolve(pd.Timestamp(reference_date))
    kind, reference = resolver.parsed(int(revisions.at[index, "revid"]))
    reference = reference.assign(date=revisions.at[index, "timestamp"]) if kind == "table" else None
    m = pd.concat(snapshots, ignore_index=True)
    m = _map_names(m, reference)
    m["spell"] = _spells(m)
    m = _fill_sectors(m)
    m["cik"] = _nearest(m, "cik", ["ticker", "spell"]).astype("Int64")
    m["cik"] = _cik_from_names(m, reference)
    m["cik"] = _nearest(m, "cik", ["ticker", "spell"]).astype("Int64")
    m["symbol"] = _symbols(m, reference)
    m["symbol"] = _drop_borrowed(m, reference)
    return m[OUTPUT].sort_values(["date", "ticker"]).reset_index(drop=True)
