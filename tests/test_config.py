from pathlib import Path

import pytest

from pairs_trading.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_load_config_defaults():
    cfg = load_config(ROOT / "config.yaml")
    assert cfg.costs.per_trade_bps == 5
    assert cfg.costs.borrow_annual == 0.005
    assert cfg.cointegration.fdr_q == 0.05
    assert cfg.distance.pairs == 20
    assert cfg.formation_months == 12
    assert cfg.trading_months == 6
    assert cfg.distance.execution_lags == [0, 1]


def test_missing_sections_fall_back_to_defaults(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("costs:\n  per_trade_bps: 10\n")
    cfg = load_config(path)
    assert cfg.costs.per_trade_bps == 10
    assert cfg.costs.borrow_annual == 0.005
    assert cfg.cointegration.max_pairs == 20


def test_unknown_key_rejected(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("costs:\n  per_trade_bp: 5\n")
    with pytest.raises(ValueError, match="per_trade_bp"):
        load_config(path)
