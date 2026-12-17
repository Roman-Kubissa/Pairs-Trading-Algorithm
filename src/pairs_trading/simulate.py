from dataclasses import dataclass, field

import numpy as np

TRADING_DAYS = 252


@dataclass
class Trade:
    entry: int
    exit: int
    side: int
    gross: float
    net: float
    reason: str


@dataclass
class PairRun:
    gross: np.ndarray
    net: np.ndarray
    trades: list = field(default_factory=list)


class _Book:
    def __init__(self, n: int, cost: float, borrow: float):
        self.gross = np.zeros(n)
        self.net = np.zeros(n)
        self.trades = []
        self.cost = cost
        self.daily_borrow = borrow / TRADING_DAYS
        self.side = 0
        self.dollars = np.zeros(2)
        self.opened = -1
        self.held = 0
        self.trade_gross = 0.0
        self.trade_net = 0.0

    def accrue(self, t: int, returns: np.ndarray) -> None:
        pnl = float(self.dollars @ returns)
        carry = self.daily_borrow * float(-self.dollars[self.dollars < 0].sum())
        self.gross[t] += pnl
        self.net[t] += pnl - carry
        self.trade_gross += pnl
        self.trade_net += pnl - carry
        self.dollars = self.dollars * (1 + returns)
        self.held += 1

    def open(self, t: int, side: int, beta: float) -> None:
        self.side = side
        self.dollars = side * np.array([2 / (1 + beta), -2 * beta / (1 + beta)])
        fee = self.cost * np.abs(self.dollars).sum()
        self.net[t] -= fee
        self.trade_gross, self.trade_net = 0.0, -fee
        self.opened, self.held = t, 0

    def close(self, t: int, reason: str) -> None:
        fee = self.cost * np.abs(self.dollars).sum()
        self.net[t] -= fee
        self.trade_net -= fee
        self.trades.append(Trade(self.opened, t, self.side, self.trade_gross, self.trade_net, reason))
        self.side = 0
        self.dollars = np.zeros(2)


def simulate_pair(z, price_y, price_x, hedge, entry: float, exit: float, max_hold: float,
                  lag: int, cost: float, borrow: float) -> PairRun:
    n = len(z)
    book = _Book(n, cost, borrow)
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(price_y) & np.isfinite(price_x) & (price_y > 0) & (price_x > 0)
    pending = None
    armed = True
    for t in range(n):
        if book.side:
            if not valid[t]:
                book.close(t - 1, "delisted")
                break
            book.accrue(t, np.array([price_y[t] / price_y[t - 1] - 1, price_x[t] / price_x[t - 1] - 1]))
        if not valid[t]:
            pending = None
            continue
        if pending is not None and pending[0] == t:
            armed = armed and _execute(book, t, pending, hedge, n) != "time"
            pending = None
        if pending is None:
            if not book.side and not armed and np.isfinite(z[t]) and abs(z[t]) < entry:
                armed = True
            action = _decide(book, z[t], entry, exit, max_hold, armed)
            if action is not None:
                pending = (t + lag, *action)
                if lag == 0:
                    armed = armed and _execute(book, t, pending, hedge, n) != "time"
                    pending = None
        if t == n - 1 and book.side:
            book.close(t, "end")
    return PairRun(book.gross, book.net, book.trades)


def _decide(book: _Book, signal: float, entry: float, exit: float, max_hold: float, armed: bool):
    if book.side:
        if np.isfinite(signal) and ((book.side > 0 and signal >= -exit) or (book.side < 0 and signal <= exit)):
            return "close", "signal"
        if book.held >= max_hold:
            return "close", "time"
        return None
    if not armed or not np.isfinite(signal):
        return None
    if signal <= -entry:
        return "open", 1
    if signal >= entry:
        return "open", -1
    return None


def _execute(book: _Book, t: int, pending: tuple, hedge, n: int):
    _, kind, value = pending
    if kind == "close" and book.side:
        book.close(t, value)
        return value
    if kind == "open" and not book.side and t < n - 1:
        beta = hedge[t]
        if np.isfinite(beta) and beta > 0:
            book.open(t, value, float(beta))
    return None
