import numpy as np
import pytest

from pairs_trading.simulate import simulate_pair

FLAT = np.full(10, 100.0)


def run(z, py=FLAT, px=FLAT, hedge=1.0, entry=2.0, exit=0.0, max_hold=100, lag=1, cost=0.0, borrow=0.0):
    z = np.asarray(z, dtype=float)
    hedge = np.full(len(z), hedge) if np.isscalar(hedge) else np.asarray(hedge, dtype=float)
    return simulate_pair(z, np.asarray(py, float), np.asarray(px, float), hedge, entry, exit, max_hold, lag, cost, borrow)


def test_enters_and_exits_on_signal_with_one_day_lag():
    py = [100, 100, 100, 110, 121, 121, 121, 121, 121, 121]
    result = run([0, -2.5, -1, 0.5, 0, 0, 0, 0, 0, 0], py=py, cost=0.0005)
    trade = result.trades[0]
    assert (trade.entry, trade.exit, trade.side, trade.reason) == (2, 4, 1, "signal")
    assert result.gross.tolist() == pytest.approx([0, 0, 0, 0.1, 0.11, 0, 0, 0, 0, 0])
    assert trade.gross == pytest.approx(0.21)
    assert result.net.sum() == pytest.approx(0.21 - 0.001 - 0.0005 * 2.21)
    assert trade.net == pytest.approx(result.net.sum())


def test_zero_lag_executes_on_signal_day():
    py = [100, 100, 100, 110, 121, 121, 121, 121, 121, 121]
    result = run([0, -2.5, -1, 0.5, 0, 0, 0, 0, 0, 0], py=py, lag=0)
    trade = result.trades[0]
    assert (trade.entry, trade.exit) == (1, 3)
    assert trade.gross == pytest.approx(0.1)


def test_short_spread_uses_hedge_ratio_weights():
    px = [100, 101, 101, 101, 101, 101, 101, 101, 101, 101]
    result = run([2.5, 1, 1, 1, 1, 1, 1, 1, 1, 1], px=px, hedge=3.0, lag=0, cost=0.001)
    assert result.trades[0].side == -1
    assert result.gross[1] == pytest.approx(1.5 * 0.01)
    assert result.net[0] == pytest.approx(-0.001 * 2.0)


def test_time_stop_closes_and_requires_rearm_before_new_entry():
    z = [-3, -3, -3, -3, -3, -3, -1, -3, -3, -3]
    result = run(z, max_hold=2, lag=0)
    first, second = result.trades[0], result.trades[1]
    assert (first.entry, first.exit, first.reason) == (0, 2, "time")
    assert second.entry == 7


def test_forced_close_at_period_end():
    result = run([-3, -2, -1.5, -1, -1, -1, -1, -1, -1, -1], lag=0)
    trade = result.trades[-1]
    assert (trade.entry, trade.exit, trade.reason) == (0, 9, "end")


def test_delisting_closes_position_at_last_valid_price():
    py = [100, 100, 101, 102, 103, np.nan, np.nan, np.nan, np.nan, np.nan]
    result = run([-3, -3, -3, -3, -3, -3, -3, -3, -3, -3], py=py, lag=0, cost=0.001)
    trade = result.trades[0]
    assert (trade.entry, trade.exit, trade.reason) == (0, 4, "delisted")
    assert np.isfinite(result.gross).all() and np.isfinite(result.net).all()
    assert len(result.trades) == 1
    assert result.gross[5:].tolist() == [0] * 5


def test_borrow_cost_accrues_on_short_leg_each_held_day():
    result = run([-3, -3, -3, -3, 0.5, 0, 0, 0, 0, 0], lag=0, borrow=0.0252)
    assert result.trades[0].exit == 4
    assert result.net.sum() == pytest.approx(-4 * 0.0001)
    assert result.gross.sum() == 0


def test_invalid_hedge_ratio_skips_entry():
    assert run([-3] * 10, hedge=-0.5, lag=0).trades == []
    assert run([-3] * 10, hedge=np.nan, lag=0).trades == []


def test_missing_signal_is_ignored():
    result = run([np.nan, np.nan, -3, 0, 0, 0, 0, 0, 0, 0], lag=0)
    assert [(t.entry, t.exit) for t in result.trades] == [(2, 3)]
