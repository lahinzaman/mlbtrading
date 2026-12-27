"""Simulate resting a bid and an offer in one game's home-team market.

Prices are on the home-yes scale. The quote in force when a trade happens uses
only trades at least `latency` seconds older, so fast moves can pick us off.
strict fills need a trade THROUGH our price; being merely touched may mean that
people ahead of us in line got the fill.
"""
import numpy as np

from .fees import MAKER


def quotes(ts, taker_home, yes, latency):
    """Last ask (taker bought home) and bid (taker sold home) known at each trade."""
    out = []
    for leg in (taker_home, ~taker_home):
        t, y = ts[leg], yes[leg]
        j = np.searchsorted(t, ts - latency, side="right") - 1
        fresh = (j >= 0) & (len(t) > 0)
        if len(t):
            fresh &= ts - latency - t[np.maximum(j, 0)] <= 120
            out.append(np.where(fresh, y[np.maximum(j, 0)], np.nan))
        else:
            out.append(np.full(len(ts), np.nan))
    return out


def simulate(ts, taker_home, yes, size, active, shift, latency=1.0, width=.01, qty=10,
             cap=30, strict=True):
    """Return fills as (index, side, price, contracts); side +1 bought home, -1 sold home.

    active: whether we are quoting at each trade. shift: model's correction to the mid.
    """
    ask, bid = quotes(ts, taker_home, yes, latency)
    mid = (ask + bid) / 2
    fair = np.clip(mid + shift, .01, .99)
    edge = width + MAKER * fair * (1 - fair)
    eps = 1e-9
    # Post-only: never quote at or beyond the other side's last known price.
    b = np.minimum(np.floor((fair - edge) * 100 + eps) / 100, ask - .01)
    a = np.maximum(np.ceil((fair + edge) * 100 - eps) / 100, bid + .01)
    live = active & (mid >= .05) & (mid <= .95)
    slack = .005 if strict else -.005
    hit = live & np.where(taker_home, yes > a + slack, yes < b - slack)
    fills, pos = [], 0.0
    left, until = {1: 0.0, -1: 0.0}, {1: -np.inf, -1: -np.inf}
    for i in np.flatnonzero(hit):
        s = -1 if taker_home[i] else 1
        if ts[i] >= until[s]:  # order was replaced since the last fill
            left[s], until[s] = qty, ts[i] + max(latency, 1.0)
        n = min(left[s], size[i], cap - s * pos)
        if n <= 0:
            continue
        left[s] -= n
        pos += s * n
        fills.append((i, s, a[i] if s < 0 else b[i], n))
    return fills
