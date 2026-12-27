"""Feasibility test: does a baseline model beat Kalshi's price after costs?

Train on games before the test month, test on the test month only. The settings
below were chosen before looking at any result. August 2026 onward is reserved
for a final test and must not be loaded here.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from collect import load_games
from mlbtrading import backtest, kalshi, mlb, winprob

LOCKED_FROM = "2026-08-01"
STATE = ["game", "ts", "inning", "is_top", "outs", "on1", "on2", "on3", "score_diff", "runs"]


def logit(p):
    p = np.clip(p, .01, .99)
    return np.log(p / (1 - p))


def training(games):
    parts = []
    for g in games.itertuples():
        s, _ = mlb.states(g.pk)
        if len(s):
            parts.append(s.assign(prior=g.elo, home_win=g.home_win))
    return pd.concat(parts, ignore_index=True)


def testing(matched):
    ev, pr = [], []
    for g in matched.itertuples():
        if not (kalshi.CACHE / "trades" / f"{g.ticker}.csv.gz").exists():
            continue
        s, first = mlb.states(g.pk)
        t = kalshi.trades(g.ticker, first - 1800, s.ts.max() + 600)
        pre = t[t.ts < first - 60].tail(50)
        if len(pre) < 10:
            continue
        # Pregame prior is Kalshi's own last pregame price.
        ev.append(s.assign(prior=np.average(pre.yes, weights=pre["size"]), home_win=g.home_win))
        pr.append(t.assign(game=g.pk))
    return pd.concat(ev, ignore_index=True), pd.concat(pr, ignore_index=True)


def market_at(events, prints, delay, max_wait=30):
    """Kalshi's home price (yes scale) in the first trade at or after ts + delay."""
    out = np.full(len(events), np.nan)
    books = {k: (g.ts.to_numpy(), g.yes.to_numpy()) for k, g in prints.groupby("game")}
    at = events.ts.to_numpy() + delay
    for game, i in events.groupby("game").indices.items():
        ts, yes = books[game]
        j = np.searchsorted(ts, at[i])
        ok = j < len(ts)
        jj = np.minimum(j, len(ts) - 1)
        out[i] = np.where(ok & (ts[jj] <= at[i] + max_wait), yes[jj], np.nan)
    return out


def model_adds_information(events, prints, delay, n_boot=300, seed=0):
    """Weight on the model when outcomes are regressed on market AND model.
    Zero means Kalshi's price already contains everything the model knows."""
    e = events.assign(mkt=market_at(events, prints, delay)).dropna(subset=["mkt"])
    X = np.c_[logit(e.mkt), logit(e.p_home)]
    y, idx = e.home_win.to_numpy(), list(e.reset_index(drop=True).groupby("game").indices.values())
    fit = lambda i: LogisticRegression(alpha=1e-6).fit(X[i], y[i]).coef_[0][1]
    rng = np.random.default_rng(seed)
    boots = [fit(np.concatenate([idx[k] for k in rng.integers(0, len(idx), len(idx))]))
             for _ in range(n_boot)]
    return dict(delay=delay, n=len(e), brier_market=brier_score_loss(y, e.mkt),
                brier_model=brier_score_loss(y, e.p_home), model_weight=fit(np.arange(len(e))),
                lo=np.quantile(boots, .025), hi=np.quantile(boots, .975))


def reaction(events, prints, offsets=(-30, -20, -15, -10, -5, -2, 0, 2, 5, 10, 20, 30, 60)):
    """Share of the price move after scoring plays that is done by each offset."""
    e = events[events.runs != 0].reset_index(drop=True)
    sign = np.sign(e.runs)
    before = market_at(e, prints, -60)
    after = market_at(e, prints, 90)
    total = np.nanmean(sign * (after - before))
    rows = []
    for o in offsets:
        ok = ~np.isnan(m := market_at(e, prints, o)) & ~np.isnan(before) & ~np.isnan(after)
        rows.append(dict(seconds=o, move=np.mean((sign * (m - before))[ok]), n=ok.sum()))
    return total, pd.DataFrame(rows)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--start", default="2026-07-01")
    a.add_argument("--end", default="2026-07-31")
    a = a.parse_args()
    if a.end >= LOCKED_FROM:
        raise SystemExit("That range is locked for the final test.")
    games = load_games(a.end)
    tr = training(games[games.date < a.start])
    model = winprob.train(tr, tr.home_win)
    matched = kalshi.match(games[games.date.between(a.start, a.end)], kalshi.markets(a.start))
    events, prints = testing(matched)
    events["p_home"] = winprob.predict(model, events)
    pd.set_option("display.width", 200)
    print(f"train: {tr.game.nunique()} games, {len(tr):,} states")
    print(f"test:  {events.game.nunique()} games, {len(events):,} states, {len(prints):,} trades")
    total, r = reaction(events, prints)
    print(f"\nPRICE REACTION to scoring plays (0 = MLB play end time; full move {total:.3f})")
    print(r.assign(share=r.move / total).round(3).to_string(index=False))
    print("\nDOES THE MODEL KNOW ANYTHING THE PRICE DOESN'T?")
    print(pd.DataFrame([model_adds_information(events, prints, d) for d in (0, 5, 10, 30)])
          .round(4).to_string(index=False))
    print("\nPRIMARY BACKTEST (3c edge, 1c slippage, 10 contracts, one entry per game)")
    print(backtest.sweep(events, prints).round(3).to_string(index=False))
    print("\nSENSITIVITY at 5 s delay (exploratory: picking the best row is overfitting)")
    print(pd.DataFrame([dict(min_edge=m, slippage=s, **backtest.summarize(
        backtest.run(events, prints, 5, min_edge=m, slippage=s)))
        for m in (.02, .03, .05, .08) for s in (0, .01)]).round(3).to_string(index=False))
