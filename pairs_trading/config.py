from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    source: str = "yahoo"
    csv_path: str | None = None
    dir: str = "data"


@dataclass
class CostConfig:
    per_trade_bps: float = 5.0
    borrow_annual: float = 0.005


@dataclass
class CointegrationConfig:
    adf_lags: int = 1
    fdr_q: float = 0.05
    min_half_life: float = 1.0
    max_half_life: float = 63.0
    max_pairs: int = 20
    entry_z: float = 2.0
    exit_z: float = 0.0
    holding_multiple: float = 2.0
    kalman_delta: float = 1e-4
    execution_lag: int = 1


@dataclass
class DistanceConfig:
    pairs: int = 20
    entry_sd: float = 2.0
    execution_lags: list[int] = field(default_factory=lambda: [0, 1])


@dataclass
class Config:
    start: str = "2005-01-01"
    end: str = "2023-12-31"
    formation_months: int = 12
    trading_months: int = 6
    step_months: int = 1
    results_dir: str = "results"
    data: DataConfig = field(default_factory=DataConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    cointegration: CointegrationConfig = field(default_factory=CointegrationConfig)
    distance: DistanceConfig = field(default_factory=DistanceConfig)


def _build(cls, values):
    values = values or {}
    known = {f.name: f for f in fields(cls)}
    unknown = sorted(set(values) - set(known))
    if unknown:
        raise ValueError(f"unknown keys in {cls.__name__}: {', '.join(unknown)}")
    kwargs = {}
    for name, value in values.items():
        kind = known[name].type
        kwargs[name] = _build(kind, value) if is_dataclass(kind) else value
    return cls(**kwargs)


def load_config(path: str | Path = "config.yaml") -> Config:
    with open(path, encoding="utf-8") as handle:
        values = yaml.safe_load(handle)
    return _build(Config, values)
