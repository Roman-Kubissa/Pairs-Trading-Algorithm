import html
import re

import pandas as pd

COLUMNS = ["ticker", "name", "sector", "sub_industry", "cik"]

COMMENT = re.compile(r"<!--.*?-->", re.S)
REF_SINGLE = re.compile(r"<ref[^>]*/>", re.I)
REF_PAIR = re.compile(r"<ref[^>]*>.*?</ref\s*>", re.I | re.S)
TEMPLATE = re.compile(r"\{\{([^{}]*)\}\}")
FILE_LINK = re.compile(r"\[\[(?:File|Image):[^\]]*\]\]", re.I)
WIKI_LINK = re.compile(r"\[\[([^\[\]|]*)(?:\|([^\[\]]*))?\]\]")
EXT_LINK = re.compile(r"\[(?:https?:)?//[^\s\]]+(?:\s+([^\]]*))?\]")
BREAK = re.compile(r"<br\s*/?>", re.I)
TAG = re.compile(r"</?[a-zA-Z][^>]*>")
TICKER = re.compile(r"^[A-Z][A-Z0-9]{0,5}(?:\.[A-Z0-9]{1,3})?$")
TICKER_TEMPLATES = {"nyse", "nasdaq", "amex", "nyseamerican", "bats", "cboe", "otcpink"}


def strip_refs_and_comments(text: str) -> str:
    text = COMMENT.sub("", text)
    text = REF_SINGLE.sub("", text)
    return REF_PAIR.sub("", text)


def _expand_template(match: re.Match) -> str:
    parts = [part.strip() for part in match.group(1).split("|")]
    name = parts[0].lower().replace(" ", "").replace("_", "")
    args = [part for part in parts[1:] if "=" not in part]
    if name.endswith("symbol") or name in TICKER_TEMPLATES or name in ("nowrap", "nobr"):
        return args[0] if args else ""
    if name == "sort":
        return args[-1] if args else ""
    return ""


def clean_cell(text: str) -> str:
    text = strip_refs_and_comments(text)
    text = FILE_LINK.sub("", text)
    text = WIKI_LINK.sub(lambda m: m.group(2) if m.group(2) is not None else m.group(1), text)
    while True:
        expanded = TEMPLATE.sub(_expand_template, text)
        if expanded == text:
            break
        text = expanded
    text = EXT_LINK.sub(lambda m: m.group(1) or "", text)
    text = text.replace("'''", "").replace("''", "")
    text = BREAK.sub(" ", text)
    text = TAG.sub("", text)
    return " ".join(html.unescape(text).split())


def _split_top(text: str, sep: str) -> list[str]:
    parts, start, i, links, templates = [], 0, 0, 0, 0
    while i < len(text):
        pair = text[i:i + 2]
        if pair == "[[":
            links += 1
            i += 2
        elif pair == "]]" and links:
            links -= 1
            i += 2
        elif pair == "{{":
            templates += 1
            i += 2
        elif pair == "}}" and templates:
            templates -= 1
            i += 2
        elif links == 0 and templates == 0 and text.startswith(sep, i):
            parts.append(text[start:i])
            i += len(sep)
            start = i
        else:
            i += 1
    parts.append(text[start:])
    return parts


def _strip_attributes(cell: str) -> str:
    parts = _split_top(cell, "|")
    head = parts[0]
    if len(parts) > 1 and "=" in head and "[[" not in head and "{{" not in head:
        return "|".join(parts[1:])
    return cell


def _cells(content: str, header: bool) -> list[str]:
    pieces = _split_top(content, "!!") if header else [content]
    return [cell for piece in pieces for cell in _split_top(piece, "||")]


def _table_rows(lines: list[str]) -> list[list[tuple[bool, str]]]:
    rows, cells = [], None
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|+"):
            continue
        if stripped.startswith("|-"):
            if cells:
                rows.append(cells)
            cells = []
            continue
        if cells is None:
            cells = []
        if stripped.startswith("!"):
            cells.extend((True, cell) for cell in _cells(stripped[1:], True))
        elif stripped.startswith("|"):
            cells.extend((False, cell) for cell in _cells(stripped[1:], False))
        elif cells:
            is_header, raw = cells[-1]
            cells[-1] = (is_header, raw + " " + stripped)
    if cells:
        rows.append(cells)
    return rows


def _table(lines: list[str]) -> tuple[list[str], list[list[str]]]:
    header, data = None, []
    for cells in _table_rows(lines):
        texts = [clean_cell(_strip_attributes(raw)) for _, raw in cells]
        if all(is_header for is_header, _ in cells):
            if header is None and not data:
                header = texts
            continue
        data.append(texts)
    return header or [], data


def parse_tables(text: str) -> list[tuple[list[str], list[list[str]]]]:
    tables, current, depth = [], None, 0
    for line in strip_refs_and_comments(text).splitlines():
        stripped = line.strip()
        if stripped.startswith("{|"):
            depth += 1
            if depth == 1:
                current = []
            continue
        if stripped.startswith("|}") and depth:
            depth -= 1
            if depth == 0:
                tables.append(_table(current))
                current = None
            continue
        if depth == 1:
            current.append(line)
    return tables


def _column_roles(header: list[str]) -> dict[str, int]:
    roles = {}
    for index, title in enumerate(header):
        key = title.lower()
        if "ticker" in key or "symbol" in key:
            roles.setdefault("ticker", index)
        elif "company" in key or "security" in key:
            roles.setdefault("name", index)
        elif "sub" in key and "industry" in key:
            roles.setdefault("sub_industry", index)
        elif "sector" in key:
            roles.setdefault("sector", index)
        elif key == "industry":
            roles.setdefault("sub_industry", index)
        elif "cik" in key or "central index key" in key:
            roles.setdefault("cik", index)
    return roles


def normalize_ticker(value: str) -> str:
    tokens = (value or "").split()
    if not tokens:
        return ""
    ticker = tokens[0].upper().replace("-", ".").replace("/", ".")
    return ticker if TICKER.match(ticker) else ""


def _parse_cik(value: str | None):
    match = re.search(r"\d+", value or "")
    return int(match.group()) if match else None


def _empty() -> pd.DataFrame:
    frame = pd.DataFrame(columns=COLUMNS)
    frame["cik"] = frame["cik"].astype("Int64")
    return frame


def parse_constituents(text: str) -> pd.DataFrame:
    for header, rows in parse_tables(text):
        roles = _column_roles(header)
        if "ticker" not in roles:
            continue
        records = []
        for row in rows:
            values = {role: row[index] if index < len(row) else "" for role, index in roles.items()}
            ticker = normalize_ticker(values.get("ticker", ""))
            if not ticker:
                continue
            records.append({
                "ticker": ticker,
                "name": values.get("name") or None,
                "sector": values.get("sector") or None,
                "sub_industry": values.get("sub_industry") or None,
                "cik": _parse_cik(values.get("cik")),
            })
        if not records:
            continue
        frame = pd.DataFrame(records, columns=COLUMNS)
        frame["cik"] = frame["cik"].astype("Int64")
        return frame.drop_duplicates("ticker").reset_index(drop=True)
    return _empty()


def parse_name_list(text: str) -> list[str]:
    names, in_list = [], False
    for line in strip_refs_and_comments(text).splitlines():
        stripped = line.strip()
        if stripped.startswith("=="):
            in_list = stripped.strip("= ").lower() == "list"
            continue
        if in_list and stripped.startswith("*"):
            name = clean_cell(stripped.lstrip("*"))
            if name:
                names.append(name)
    return names
