import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config
from .simulate import simulate_pair
from .strategies import (
    COINTEGRATION_COLUMNS,
    DISTANCE_COLUMNS,
    cointegration_signals,
    distance_signals,
    formation_universe,
    select_cointegrated,
    select_distance,
)

EMPTY_INFO = {"tests": 0, "raw_5pct": 0, "discoveries": 0, "eligible": 0, "selected": 0}
TRADE_COLUMNS = ["strategy", "cohort", "y", "x", "entry", "exit", "days", "side", "gross", "net", "reason"]


@dataclass
class BacktestResult:
    daily: pd.DataFrame
    cohorts: pd.DataFrame
    trades: pd.DataFrame
    selection: pd.DataFrame


@dataclass
class _Leg:
    name: str
    pairs: pd.DataFrame
    signals: list
    max_hold: list
    entry: float
    exit: float
    lag: int


def cohort_starts(config: Config) -> list[pd.Timestamp]:
    first = pd.Timestamp(config.start) + pd.DateOffset(months=config.formation_months)
    last = pd.Timestamp(config.end) + pd.Timedelta(days=1) - pd.DateOffset(months=config.trading_months)
    return list(pd.date_range(first, last, freq=f"{config.step_months}MS"))


def _simulate(leg: _Leg, trading: pd.DataFrame, cohort, cost: float, borrow: float):
    days = trading.index
    gross = np.zeros((len(leg.pairs), len(days)))
    net = np.zeros_like(gross)
    traded, trades = 0, []
    for k, ((_, pair), (z, hedge)) in enumerate(zip(leg.pairs.iterrows(), leg.signals)):
        run = simulate_pair(
            z, trading[pair["y"]].to_numpy(dtype=float), trading[pair["x"]].to_numpy(dtype=float), hedge,
            leg.entry, leg.exit, leg.max_hold[k], leg.lag, cost, borrow,
        )
        gross[k], net[k] = run.gross, run.net
        traded += bool(run.trades)
        trades += [
            [leg.name, cohort, pair["y"], pair["x"], days[t.entry], days[t.exit], t.exit - t.entry, t.side,
             t.gross, t.net, t.reason]
            for t in run.trades
        ]
    columns = {}
    for kind, values in (("gross", gross), ("net", net)):
        total = values.sum(axis=0)
        columns[f"{leg.name}_committed_{kind}"] = total / max(len(leg.pairs), 1)
        columns[f"{leg.name}_employed_{kind}"] = total / max(traded, 1)
    return pd.DataFrame(columns, index=days), trades


def run_cohort(membership: pd.DataFrame, panel: pd.DataFrame, trading_start, config: Config):
    trading_start = pd.Timestamp(trading_start)
    formation_start = trading_start - pd.DateOffset(months=config.formation_months)
    trading_end = trading_start + pd.DateOffset(months=config.trading_months)
    universe = formation_universe(membership, panel, trading_start, formation_start)
    symbols = list(universe["symbol"])
    formation = panel.loc[formation_start:trading_start - pd.Timedelta(days=1), symbols]
    trading = panel.loc[trading_start:trading_end - pd.Timedelta(days=1), symbols]
    if trading.index.empty:
        return None
    coint_config = config.cointegration
    coint_pairs, info = pd.DataFrame(columns=COINTEGRATION_COLUMNS), dict(EMPTY_INFO)
    distance_pairs = pd.DataFrame(columns=DISTANCE_COLUMNS)
    coint_signals, distance_sigs = [], []
    if len(symbols) >= 2 and len(formation) > coint_config.adf_lags + 3:
        base = formation.iloc[0]
        log_formation, log_trading = np.log(formation / base), np.log(trading / base)
        coint_pairs, info = select_cointegrated(log_formation, universe.set_index("symbol")["sector"], coint_config)
        coint_signals = [
            cointegration_signals(pair, log_formation, log_trading, coint_config) for _, pair in coint_pairs.iterrows()
        ]
        distance_pairs = select_distance(formation, config.distance.pairs)
        distance_sigs = [distance_signals(pair, trading, formation.iloc[-1]) for _, pair in distance_pairs.iterrows()]
    legs = [_Leg(
        "cointegration", coint_pairs, coint_signals,
        [math.ceil(coint_config.holding_multiple * h) for h in coint_pairs["half_life"]],
        coint_config.entry_z, coint_config.exit_z, coint_config.execution_lag,
    )]
    for lag in config.distance.execution_lags:
        legs.append(_Leg(
            f"distance_lag{lag}", distance_pairs, distance_sigs, [math.inf] * len(distance_pairs),
            config.distance.entry_sd, 0.0, lag,
        ))
    cost, borrow = config.costs.per_trade_bps / 1e4, config.costs.borrow_annual
    frames, trades = [], []
    row = {"cohort": trading_start, "universe": len(symbols), **info, "distance_pairs": len(distance_pairs)}
    for leg in legs:
        frame, leg_trades = _simulate(leg, trading, trading_start, cost, borrow)
        frames.append(frame)
        trades += leg_trades
        row[f"{leg.name}_trades"] = len(leg_trades)
        row[f"{leg.name}_net"] = frame[f"{leg.name}_committed_net"].sum()
    selection = pd.concat(
        [coint_pairs.assign(method="cointegration"), distance_pairs.assign(method="distance")], ignore_index=True,
    ).assign(cohort=trading_start)
    return pd.concat(frames, axis=1), row, trades, selection


def run_backtest(membership: pd.DataFrame, panel: pd.DataFrame, config: Config, progress=None) -> BacktestResult:
    frames, rows, trades, selections = [], [], [], []
    for trading_start in cohort_starts(config):
        out = run_cohort(membership, panel, trading_start, config)
        if out is None:
            continue
        frame, row, cohort_trades, selection = out
        frames.append(frame)
        rows.append(row)
        trades += cohort_trades
        selections.append(selection)
        if progress:
            progress(row)
    if not frames:
        raise ValueError("no cohort has trading days inside the price panel")
    daily = pd.concat(frames, keys=range(len(frames))).groupby(level=1).mean()
    selection = pd.concat(selections, ignore_index=True)
    return BacktestResult(daily, pd.DataFrame(rows), pd.DataFrame(trades, columns=TRADE_COLUMNS), selection)
