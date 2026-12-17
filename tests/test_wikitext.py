import pandas as pd

from pairs_trading.wikitext import clean_cell, parse_constituents, parse_name_list, parse_tables

LAYOUT_2007 = """List of companies

{|  class="wikitable sortable"
|+ S & P 500 component stocks <ref>{{cite web | url = http://example.com | title = x}}</ref>
! Company !! [[Ticker symbol]] !! [[SEC filing|SEC filings]] !! Industry
|-
|	[[3M Company]]	 || 	MMM	 || 	[http://www.sec.gov/cgi-bin/browse-edgar?CIK=MMM&action=getcompany reports]	 || 	Industrial Conglomerates
|-
|	[[ACE Limited]]	 || 	ACE	 || 	[http://www.sec.gov/cgi-bin/browse-edgar?CIK=ACE&action=getcompany reports]	 || 	Property & Casualty Insurance
|}
"""

LAYOUT_2009 = """{|  class="wikitable sortable"
|+ S&P 500 component stocks
! [[Ticker symbol]] !! Company !! [[SEC filing]]s !! [[GICS]] Sector
|-
|	{{NyseSymbol|MMM}}	||	[[3M Company]]	||	[http://www.sec.gov/x reports]	||	Industrials
|-
|	{{NasdaqSymbol|ADBE}}	||	[[Adobe Systems]]	||	[http://www.sec.gov/x reports]	||	Information Technology
|}
"""

LAYOUT_2015 = """{|  class="wikitable sortable"
|-
! [[Ticker symbol]] !! Security !! [[SEC filing]]s !! [[Global Industry Classification Standard|GICS]] Sector !! GICS Sub Industry !! Address of Headquarters !! Date first added !! [[Central Index Key|CIK]]
|-
|	{{NyseSymbol|MMM}}	||	[[3M|3M Company]]	||	[http://www.sec.gov/x reports]	||	Industrials     ||		Industrial Conglomerates	||     [[St. Paul, Minnesota]] || || 0000066740
|-
|	{{NyseSymbol|BRK.B}}	||	[[Berkshire Hathaway]]	||	[http://www.sec.gov/x reports]	||	Financials     ||		Multi-Sector Holdings	||     [[Omaha, Nebraska]] || || 0001067983
|}
"""

LAYOUT_2024 = """==S&P 500 component stocks==
{| class="wikitable sortable" id="constituents"
|- class="is-sticky"
![[Ticker symbol|Symbol]]
! Security !! [[Global Industry Classification Standard|GICS]] Sector !! GICS Sub-Industry !! Headquarters Location !! Date added !! [[Central Index Key|CIK]] !! Founded
|-
|{{NyseSymbol|MMM}}
|[[3M]]|| Industrials || Industrial Conglomerates || [[Saint Paul, Minnesota]] || 1957-03-04 || 0000066740 || 1902
|-
|{{NasdaqSymbol|ADBE}}
|[[Adobe Inc.]]<ref name="a">{{cite web|url=https://example.com|title=t}}</ref>|| Information Technology || Application Software || [[San Jose, California]] || 1997-05-05 || 0000796343 || 1982 ([[Adobe Systems]])
|-
| || [[Broken Row]] || Industrials || Widgets || [[Nowhere]] || 2000-01-01 || 1 || 1900
|}

==Selected changes to the list of S&P 500 components==
{|  class="wikitable sortable" id="changes"
|-
! data-sort-type="date" rowspan="2" | Date
! colspan="2" | Added
! colspan="2" | Removed
! rowspan="2" | Reason
|-
! Ticker || Security || Ticker || Security
|-
|December 18, 2023 || UBER || [[Uber]] || SEE || [[Sealed Air]] || Market capitalization change.
|}
"""

NAME_LIST = """List of [[corporation]]s that are components of the [[S&P 500]]

==List==
As of October 30, 2005
<!-- Note: this is the list as it comes from S&P. -->
<div style="float:left; width:50%;">
*[[3M Company]]
*[[ACE Limited]]
* [[Apple Computer|Apple]]
</div><br clear="all">

==Source==
* [http://www2.standardandpoors.com/spf/xls/index/sp500.xls List of companies in the S&P 500]
"""


def test_clean_cell_unwraps_ticker_templates():
    assert clean_cell("{{NyseSymbol|MMM}}") == "MMM"
    assert clean_cell("  {{NasdaqSymbol|ADBE}} ") == "ADBE"
    assert clean_cell("{{NYSE|BRK.B}}") == "BRK.B"


def test_clean_cell_strips_links_refs_and_markup():
    assert clean_cell("[[3M|3M Company]]<ref name=x>{{cite web|url=y}}</ref>") == "3M Company"
    assert clean_cell("[http://www.sec.gov/x reports]") == "reports"
    assert clean_cell("'''Bold''' &amp; co<br/>x") == "Bold & co x"
    assert clean_cell("<!-- note --> [[Abbott Laboratories]]") == "Abbott Laboratories"
    assert clean_cell('<ref name="b" />[[Apple Inc.]]') == "Apple Inc."


def test_parse_tables_reads_header_and_rows():
    tables = parse_tables(LAYOUT_2009)
    assert len(tables) == 1
    header, rows = tables[0]
    assert header == ["Ticker symbol", "Company", "SEC filings", "GICS Sector"]
    assert rows[0] == ["MMM", "3M Company", "reports", "Industrials"]


def test_parse_constituents_2007_layout_uses_industry_as_sub_industry():
    frame = parse_constituents(LAYOUT_2007)
    assert list(frame["ticker"]) == ["MMM", "ACE"]
    assert list(frame["name"]) == ["3M Company", "ACE Limited"]
    assert list(frame["sub_industry"]) == ["Industrial Conglomerates", "Property & Casualty Insurance"]
    assert frame["sector"].isna().all()
    assert frame["cik"].isna().all()


def test_parse_constituents_2009_layout_reads_sector():
    frame = parse_constituents(LAYOUT_2009)
    assert list(frame["ticker"]) == ["MMM", "ADBE"]
    assert list(frame["sector"]) == ["Industrials", "Information Technology"]


def test_parse_constituents_2015_layout_reads_cik_and_class_shares():
    frame = parse_constituents(LAYOUT_2015)
    assert list(frame["ticker"]) == ["MMM", "BRK.B"]
    assert list(frame["cik"]) == [66740, 1067983]
    assert list(frame["sub_industry"]) == ["Industrial Conglomerates", "Multi-Sector Holdings"]


def test_parse_constituents_multiline_rows_and_second_table_ignored():
    frame = parse_constituents(LAYOUT_2024)
    assert list(frame["ticker"]) == ["MMM", "ADBE"]
    assert list(frame["name"]) == ["3M", "Adobe Inc."]
    assert list(frame["cik"]) == [66740, 796343]
    assert "UBER" not in set(frame["ticker"])


def test_parse_constituents_without_table_is_empty():
    frame = parse_constituents(NAME_LIST)
    assert frame.empty
    assert list(frame.columns) == ["ticker", "name", "sector", "sub_industry", "cik"]


def test_parse_name_list_reads_only_the_list_section():
    assert parse_name_list(NAME_LIST) == ["3M Company", "ACE Limited", "Apple"]


def test_parse_name_list_empty_for_table_revisions():
    assert parse_name_list(LAYOUT_2024) == []
