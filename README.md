# S&P 500 Pairs Trading Research Pipeline

A reproducible research pipeline for pairs trading on S&P 500 stocks from 2005 to 2023. It rebuilds index membership
for every month from Wikipedia's revision history, so companies that later left the index (acquired, delisted,
bankrupt) are part of the universe while they were members. It then runs two strategies on the same data:

- **Cointegration**: every pair inside a GICS sector is tested for cointegration, the Benjamini-Hochberg procedure
  controls the false discovery rate across the thousands of tests, the spread of each surviving pair is modelled as an
  Ornstein-Uhlenbeck process whose half-life sets the holding limit, and a Kalman filter supplies a time-varying hedge
  ratio.
- **Distance (Gatev, Goetzmann and Rouwenhorst, 2006)**: the classic minimum-distance rule on normalized prices,
  as a replication benchmark.

Pairs are chosen on 12 months of prices and traded over the following 6 months, which the selection never saw. A new
cohort starts every month, so six cohorts overlap at any time. Every result is reported before and after trading
costs.

## Results

From a full run of `python -m pairs_trading all` with the settings in `config.yaml`: 211 monthly cohorts whose
trading windows start between January 2006 and July 2023, daily returns from 2006-01-03 to 2023-12-29, costs of
5 basis points per leg per trade and 0.5% a year to borrow the short leg. The tables come from
[`results/summary.md`](results/summary.md), which the pipeline writes; the figures in the notes below also come from
the CSV files next to it.

| Strategy | Costs | Ann. return | Volatility | Sharpe | Newey-West t (p) |
|---|---|---|---|---|---|
| Cointegration (BH, OU, Kalman) | Before | 0.7% | 2.2% | 0.31 | 1.51 (0.130) |
| Cointegration (BH, OU, Kalman) | After | 0.4% | 2.2% | 0.18 | 0.86 (0.387) |
| GGR distance, same-day execution | Before | 1.3% | 2.9% | 0.44 | 1.86 (0.063) |
| GGR distance, same-day execution | After | 0.4% | 2.9% | 0.14 | 0.58 (0.561) |
| GGR distance, 1-day lag | Before | 1.0% | 2.9% | 0.36 | 1.52 (0.130) |
| GGR distance, 1-day lag | After | 0.1% | 2.9% | 0.05 | 0.21 (0.830) |

Sharpe ratio by period, before costs / after costs:

| Strategy | 2006-2007 | 2008-2009 | 2010-2012 | 2013-2023 |
|---|---|---|---|---|
| Cointegration (BH, OU, Kalman) | 0.44 / 0.34 | 0.72 / 0.62 | 1.44 / 1.28 | -0.07 / -0.26 |
| GGR distance, same-day execution | -0.92 / -1.22 | 1.50 / 1.26 | 0.90 / 0.51 | 0.32 / -0.01 |
| GGR distance, 1-day lag | -0.93 / -1.24 | 1.21 / 0.97 | 0.76 / 0.37 | 0.29 / -0.04 |

![Cumulative returns of the three strategies before and after costs](results/figures/cumulative_returns.png)

What the run shows:

- **Small profits before costs, close to none after.** Before costs the Sharpe ratios are 0.31 to 0.44, and none is
  significant at the 5% level over 2006-2023. Costs cut them to 0.05 to 0.18, with t-statistics below 1. GGR report
  annualized excess returns of up to about 11% on liquid US stocks in 1962-2002; on S&P 500 members in 2006-2023
  the same rule earns 1.3% a year before costs, on committed and on employed capital alike.
- **The crisis did most of the work.** 2008-2009 is the distance strategy's best period (Sharpe 1.50 before costs,
  Newey-West p = 0.047) and produced 59% of its profit before costs. After costs the share is 160%: outside the
  crisis the strategy lost money once costs are paid. The cointegration strategy earned 57% of its before-cost
  profit in 2008-2009.
- **After 2012 nothing is distinguishable from zero.** For 2013-2023 the Newey-West p-values are 0.25 or higher for
  every strategy before costs, and the after-cost Sharpe ratios are zero or negative.
- **Benjamini-Hochberg leaves almost nothing to trade.** A cohort runs 8,442 within-sector tests on average. 299 of
  them (3.5%) pass at the unadjusted 5% level, no more than chance alone would produce, and 2.9 survive the false
  discovery rate control (median 0). 158 of the 211 cohorts have no pair to trade, so the cointegration strategy
  is idle most of the time. Its profit comes from a handful of cohorts trading in 2009-2010 and 2019-2020, and its
  strong 2010-2012 result (Newey-West p = 0.014 before costs) rests on them.
- **In-sample half-lives do not hold out of sample.** The selected pairs have a median formation half-life of 3.5
  trading days, but only 63 of 926 trades (7%) converge before the time stop at twice the half-life. 817 (88%) hit
  the time stop, with an average profit of 0.03% before costs; the trades that do converge earn 6.9%.
- **Distance trades often never converge.** 45% of the distance trades close when the prices cross; the other 55%
  are still open when the 6-month window ends and lose 4.4% to 4.6% on average before costs.
- **The universe is incomplete, especially early on.** Yahoo has prices for 589 of the 853 price symbols that were
  ever in the index; see the data limitations below. No open position was ever closed because a stock stopped
  trading, since the stocks that would have are mostly the ones without data.

Rerunning later can shift these numbers a little: Yahoo revises adjusted prices and drops symbols after
acquisitions, and the Wikipedia history keeps growing.

## Method

**Index membership.** The pipeline downloads the revision history of the Wikipedia page *List of S&P 500 companies*
and takes, for the first day of each month, the last revision saved before it. Revisions whose constituent list has
fewer than 440 or more than 520 rows (vandalism, half-finished edits) are rejected and the previous revision is used.
The page has changed format several times: before March 2007 it was a plain list of company names, which are mapped
to tickers by matching names against later ticker tables (plus a short alias list for renamed companies); from 2007
it is a table with tickers, later with GICS sectors and SEC CIK numbers. Months before the first revision
(2005-09-14) use that first revision. A ticker that later changed (FB to META) is mapped to the price symbol of the
same company through its CIK.

**Prices.** Split- and dividend-adjusted daily closes from Yahoo Finance by default, or your own file (see below).
Gaps of up to 5 trading days are forward-filled; longer gaps stay missing.

**Universe of a cohort.** Index members on the first trading day of the cohort that have a complete price history
over the 12-month formation window. When several members share one price series or one CIK (dual share classes),
one is kept.

**Cointegration strategy.**
1. Within each GICS sector, every pair is tested with the Engle-Granger procedure on log prices: OLS of one stock on
   the other with a constant, then an ADF test without constant and one lagged difference on the residuals, with
   MacKinnon p-values. Each pair is tested in both directions and its p-value is the larger of the two.
2. Benjamini-Hochberg at q = 0.05 over all tests of the cohort (all sectors pooled).
3. Each discovery's formation spread is fitted as an AR(1), the discrete form of an OU process. Pairs need a
   positive hedge ratio and a half-life between 1 and 63 trading days. The 20 pairs with the smallest p-values trade.
4. A Kalman filter with state (hedge ratio, intercept) following a random walk starts from the formation regression
   and updates daily through the trading window. The trading signal is the filter's one-step prediction error divided
   by its predicted standard deviation.
5. Open when the signal passes 2 (sell the spread) or -2 (buy it), close when it crosses 0, and close after
   twice the half-life if it has not converged. After a time stop the pair waits until the signal falls back inside
   the band before it can reopen. Orders fill at the next day's close.

**Distance strategy (GGR replication).** Prices are normalized to 1 at the start of formation. Each stock is matched
with the partner that has the smallest sum of squared differences; the 20 closest of these pairs trade. In the trading
window prices are renormalized at the last formation day, a position opens when the normalized spread exceeds two
formation standard deviations and closes when the prices cross. The strategy runs with same-day execution, as in GGR's
main results, and with a one-day wait, their check against bid-ask bounce.

**Positions and costs.** One unit of capital per pair: buying the spread means a long position of 2/(1+b) in one
stock and a short position of 2b/(1+b) in the other, where b is the hedge ratio (b = 1 for the distance strategy, so
one unit long and one short). Positions are held without rebalancing until they close. Costs are 5 basis points of
traded value per leg each time a position opens or closes, plus a 0.5% annual borrow fee on the short leg charged
daily. If a stock stops trading while a position is open, the position closes at its last price.

**Portfolio returns.** A cohort's daily return is the profit of its pairs divided by the number of pairs selected
(return on committed capital; a cohort without pairs earns zero). The strategy's daily return is the average over the
cohorts active that day. GGR's return on employed capital, which divides by the number of pairs that actually traded,
is in `results/summary.md` too.

**Statistics.** Annualized mean return and volatility from daily returns (252 days), Sharpe ratio without a risk-free
deduction (the positions are self-financing), maximum drawdown of compounded returns, and Newey-West t-statistics
with lags of 4(T/100)^(2/9).

## Data limitations

- **Yahoo Finance has no prices for most companies that no longer trade.** The index membership includes them, but
  only 589 of the 853 price symbols that were ever members have Yahoo prices: 52% of the members in January 2005,
  58% in 2008, 69% in 2012 and 94% in 2023 (`results/coverage.csv` has every month,
  `data/missing_symbols.txt` the missing symbols). Members without prices cannot be selected, so the tested universe
  leans toward survivors, most strongly in the early years. Swap in a complete price source (CRSP or similar) through
  the CSV loader to close this gap.
- Prices are matched by ticker, and Yahoo files a ticker's whole history under the company that uses it today.
  Renames and holding-company reorganizations are followed through the SEC CIK and, where the old tables have no CIK,
  through an exact company-name match. A member whose ticker passed to a company that was in the index at the same
  time (Washington Mutual's WM, Chubb Corp.'s CB, Johnson Controls' JCI before the Tyco merger) gets no prices
  instead of the wrong ones, as do two listed cases where the new holder arrived later (Monster Worldwide, Trane
  Inc.). Other reused tickers outside the index cannot be detected this way.
- Between September 2005 and March 2007 Wikipedia lists names only. Names that never appear in a later ticker table,
  mostly companies acquired in 2005 and 2006, stay unmapped and count as members without data. Months before
  September 2005 use the first available revision.
- Sector labels are those shown on Wikipedia at each date, so the 2016 (Real Estate) and 2018 (Communication
  Services) GICS changes appear when the page adopted them.
- Trades fill at daily closes with a fixed cost; there is no market-impact model, no short-sale constraint beyond the
  borrow fee, and no interest on cash.

## Quickstart

Requires Python 3.10 or newer.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
python -m pairs_trading all
```

On Linux or macOS activate with `source .venv/bin/activate`. `all` runs the three steps below; each can also run on
its own:

| Command | What it does | Writes |
|---|---|---|
| `python -m pairs_trading membership` | Downloads the Wikipedia revision history (cached; the first run takes a while because the API is rate limited) and builds monthly membership | `data/membership.parquet` |
| `python -m pairs_trading prices` | Downloads prices for every symbol that was ever a member (cached per symbol) and builds the daily price panel | `data/prices.parquet`, `data/missing_symbols.txt` |
| `python -m pairs_trading backtest` | Runs all cohorts and both strategies and writes the report | `results/` |

All settings live in `config.yaml` (sample period, formation and trading months, costs, test and trading thresholds).
Pass another file with `--config path.yaml`. Downloads are cached under `data/`: prices are stored per date range, so a
new range downloads them again, and deleting `data/wikipedia/revisions.csv` refreshes the revision list.

## Using your own price data

Set `data.source: csv` and `data.csv_path` in `config.yaml`, then run `python -m pairs_trading prices` and
`python -m pairs_trading backtest`. Two layouts are accepted:

- One CSV or Parquet file in long format with a `date` column, a `symbol` (or `ticker`) column and an `adj close`
  (or `close`) column.
- A folder of CSV files, one per stock, named after the symbol (`AAPL.csv`, `BRK.B.csv`), each with a `date` column
  and an `adj close` or `close` column.

Symbols are matched to the membership in upper case with `-` and `/` read as `.` (so `BRK-B` matches `BRK.B`). Use
split- and dividend-adjusted prices, and include delisted stocks up to their last trading day.

## Outputs

| File | Contents |
|---|---|
| `results/summary.md` | All tables: full sample, periods, crisis share, employed capital, pair selection, trades, coverage |
| `results/daily_returns.csv` | Daily returns of every strategy, before and after costs, on committed and employed capital |
| `results/periods.csv` | Statistics of every return series for each period |
| `results/cohorts.csv` | One row per cohort: universe size, tests, discoveries, pairs, trades, cohort return |
| `results/selection.csv` | Every selected pair with its p-value, hedge ratio, half-life or distance |
| `results/trades.csv` | Every trade with entry and exit dates, side, profit before and after costs, and exit reason |
| `results/coverage.csv` | Index members, members with a ticker and members with prices, per month |
| `results/figures/cumulative_returns.png` | Cumulative returns of the three strategies |

## Project layout

```
src/pairs_trading/
  wikipedia.py    revision history download and cache
  wikitext.py     wikitext table and list parsing
  membership.py   monthly membership, ticker mapping, sectors, CIK-based symbols
  prices.py       Yahoo download, CSV/Parquet loader, price panel, coverage
  stats.py        Engle-Granger test, MacKinnon p-values, Benjamini-Hochberg, OU fit
  kalman.py       Kalman filter hedge ratio
  simulate.py     trading rules, positions, costs
  strategies.py   cohort universe, pair selection, trading signals
  engine.py       cohorts and portfolio returns
  metrics.py      Sharpe ratio, drawdown, Newey-West statistics, periods
  report.py       tables, figure, summary
  cli.py          command line
tests/            unit and end-to-end tests on synthetic data (no network)
```

Run the tests with `pytest -q`.

## References

- Gatev, E., Goetzmann, W. N. and Rouwenhorst, K. G. (2006). Pairs trading: Performance of a relative-value
  arbitrage rule. *Review of Financial Studies* 19(3), 797-827.
- Engle, R. F. and Granger, C. W. J. (1987). Co-integration and error correction: Representation, estimation, and
  testing. *Econometrica* 55(2), 251-276.
- MacKinnon, J. G. (1994). Approximate asymptotic distribution functions for unit-root and cointegration tests.
  *Journal of Business and Economic Statistics* 12(2), 167-176.
- Benjamini, Y. and Hochberg, Y. (1995). Controlling the false discovery rate: A practical and powerful approach to
  multiple testing. *Journal of the Royal Statistical Society, Series B* 57(1), 289-300.
- Newey, W. K. and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation
  consistent covariance matrix. *Econometrica* 55(3), 703-708.
- Do, B. and Faff, R. (2010). Does simple pairs trading still work? *Financial Analysts Journal* 66(4), 83-95.
- Krauss, C. (2017). Statistical arbitrage pairs trading strategies: Review and outlook. *Journal of Economic
  Surveys* 31(2), 513-545.
- Chan, E. P. (2013). *Algorithmic Trading: Winning Strategies and Their Rationale*. Wiley.

## License

MIT, see [LICENSE](LICENSE).
