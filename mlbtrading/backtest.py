"""Delay sweep: buy when the model disagrees with the price, hold to settlement.

events: game, ts, p_home, home_win. ts is when the play ENDED.
prints: game, ts, side ("home"/"away"), price, size. Each row is a trade in
        which a taker BOUGHT that side, i.e. a price a buyer really paid.

At ts + delay the bot sends an immediate limit order. We use the first print at
or after that moment as the available price, never an earlier one. At most one
entry per game, so each game is one independent sample.
"""
import numpy as np
import pandas as pd

from .fees import fee

DELAYS = (0, 1, 2, 5, 10, 20, 30)
COLUMNS = ["game", "ts", "side", "price", "contracts", "pnl", "cost"]


def run(events, prints, delay, min_edge=0.03, slippage=0.01, contracts=10,
        max_wait=30, multiplier=1.0):
    books = {k: (g.ts.to_numpy(float), g.price.to_numpy(float), g["size"].to_numpy(float))
             for k, g in prints.sort_values("ts", kind="stable").groupby(["game", "side"])}
    trades = []
    for game, plays in events.sort_values("ts", kind="stable").groupby("game"):
        best = None
        for e in plays.itertuples():
            arrive = e.ts + delay
            if best and arrive > best["ts"]:
                break  # an earlier signal has already filled
            for side, p in (("home", e.p_home), ("away", 1 - e.p_home)):
                if (game, side) not in books:
                    continue
                ts, price, size = books[game, side]
                i = np.searchsorted(ts, arrive, side="left")
                if i == len(ts) or ts[i] > arrive + max_wait:
                    continue
                px = price[i] + slippage
                n = int(min(contracts, size[i]))
                if n < 1 or not 0 < px < 1:
                    continue
                cost = px * n + fee(px, n, multiplier=multiplier)
                if p - cost / n < min_edge or (best and ts[i] >= best["ts"]):
                    continue
                won = bool(e.home_win) == (side == "home")
                best = dict(game=game, ts=ts[i], side=side, price=px, contracts=n,
                            pnl=n * won - cost, cost=cost)
        if best:
            trades.append(best)
    return pd.DataFrame(trades, columns=COLUMNS)


def summarize(trades, n_boot=5000, seed=0):
    """ROI on money risked, with a 95% interval from resampling games."""
    if trades.empty:
        return dict(games=0, pnl=0.0, roi=np.nan, lo=np.nan, hi=np.nan, max_drawdown=0.0)
    pnl, cost = trades.pnl.to_numpy(), trades.cost.to_numpy()
    pick = np.random.default_rng(seed).integers(0, len(pnl), (n_boot, len(pnl)))
    roi = pnl[pick].sum(1) / cost[pick].sum(1)
    curve = np.r_[0, trades.sort_values("ts").pnl.cumsum()]
    return dict(games=len(pnl), pnl=pnl.sum(), roi=pnl.sum() / cost.sum(),
                lo=np.quantile(roi, .025), hi=np.quantile(roi, .975),
                max_drawdown=(np.maximum.accumulate(curve) - curve).max())


def sweep(events, prints, delays=DELAYS, **kw):
    return pd.DataFrame([dict(delay=d, **summarize(run(events, prints, d, **kw)))
                         for d in delays])
