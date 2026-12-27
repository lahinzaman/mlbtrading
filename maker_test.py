"""Maker strategy on May-July 2026 (model fitted only on earlier months).

Plan fixed before the first run:
  MAIN = drift model, inning breaks only (5 to 90 s after the third out), 1 s
  latency, 1c edge after maker fee, strict fills, 10 per side, 30 net per game.
Everything else is a comparison. Positions are held to settlement.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import edge_test as et
from mlbtrading import kalshi, maker, mlb
from mlbtrading.fees import MAKER

MAIN = dict(model=True, breaks=True, latency=1.0, width=.01, strict=True)
VARIANTS = {
    "MAIN": {}, "main, touch fills (optimistic)": dict(strict=False),
    "main, price only": dict(model=False),
    "all game": dict(breaks=False), "all game, touch fills": dict(breaks=False, strict=False),
    "all game, price only": dict(breaks=False, model=False),
    **{f"main, latency {x}s": dict(latency=x) for x in (.2, 3.0)},
    **{f"main, width {int(x*100)}c": dict(width=x) for x in (0, .02, .03)},
    **{f"all game, latency {x}s": dict(breaks=False, latency=x) for x in (.2, 3.0)},
    **{f"all game, width {int(x*100)}c": dict(breaks=False, width=x) for x in (0, .02, .03)},
}


def one(job):
    g, ev = job
    s, first = mlb.states(g["pk"])
    end = max(pd.Timestamp(p["about"]["endTime"]).timestamp()
              for p in mlb.plays(g["pk"]) if "endTime" in p["about"])
    t = kalshi.trades(g["ticker"], first - 1800, s.ts.max() + 600)
    ts, th = t.ts.to_numpy(), (t.side == "home").to_numpy()
    yes, size = t.yes.to_numpy(), t["size"].to_numpy(float)
    d = et.MAIN
    k = np.searchsorted(ev["ts"] + d, ts, side="right") - 1  # latest play we know about
    shift = np.where(k >= 0, ev["shift"][np.maximum(k, 0)], 0.0)
    out3 = s.ts[(s.outs == 0) & (s.is_top != s.is_top.shift(fill_value=True))].to_numpy()
    j = np.searchsorted(out3, ts, side="right") - 1
    since = np.where(j >= 0, ts - out3[np.maximum(j, 0)], np.inf) if len(out3) else np.full(len(ts), np.inf)
    in_break = (since >= d) & (since <= 90)
    in_game = (ts >= first) & (ts <= end + d)
    marks = {m: et.mid_at(ts, t.side.to_numpy(), yes, ts + m) for m in (10, 60, 600)}
    rows = []
    for name, v in VARIANTS.items():
        v = {**MAIN, **v}
        fills = maker.simulate(ts, th, yes, size, in_game & (in_break | (not v["breaks"])),
                               shift * v["model"], v["latency"], v["width"], strict=v["strict"])
        for i, side, price, n in fills:
            fee = MAKER * price * (1 - price)
            r = dict(variant=name, game=g["pk"], month=g["date"][:7], ts=ts[i], side=side, n=n,
                     cost=n * (price if side > 0 else 1 - price),
                     pnl=n * (side * (g["home_win"] - price) - fee))
            for m, x in marks.items():
                r[f"mark{m}"] = n * (side * (x[i] - price) - fee) if ts[i] + m <= ts[-1] else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def report(f):
    g = f.groupby("game")[["n", "pnl", "cost"]].sum()
    out = dict(games=len(g), contracts=g.n.sum(), pnl=g.pnl.sum(), roi=g.pnl.sum() / g.cost.sum())
    for name, col in (("settle", "pnl"), ("10s", "mark10"), ("60s", "mark60"), ("10min", "mark600")):
        ok = f[col].notna()
        c, lo, hi = et.by_game_ci(f[col][ok] * 100, f.game[ok], f.n[ok])
        out[f"{name}_c"] = c
        if name in ("settle", "10min"):
            out[f"{name}_lo"], out[f"{name}_hi"] = lo, hi
    curve = np.r_[0, f.groupby("game").agg(ts=("ts", "min"), pnl=("pnl", "sum")).sort_values("ts").pnl.cumsum()]
    out["drawdown"] = (np.maximum.accumulate(curve) - curve).max()
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    e, _, _ = et.load()
    x, _ = et.walk(e, et.MAIN, "drift")
    x["shift"] = x.p_home - x.mid
    ev = {g: dict(ts=k.ts.to_numpy(), shift=k["shift"].to_numpy())
          for g, k in x.sort_values("ts").groupby("game")}
    games = et.load_games(et.END)
    mk = pd.concat([kalshi.markets("2026-07-01"), kalshi.markets("2026-03-20")]).drop_duplicates("ticker")
    m = kalshi.match(games[games.pk.isin(ev)], mk)
    jobs = [(r, ev[r["pk"]]) for r in m[["pk", "ticker", "home_win", "date"]].to_dict("records")]
    with ProcessPoolExecutor() as ex:
        f = pd.concat(ex.map(one, jobs, chunksize=8), ignore_index=True)
    f.to_pickle("data/maker_fills.pkl")
    print(f"{len(jobs)} unseen games. Cents per contract, after maker fee; 95% intervals by game.\n")
    print(pd.DataFrame([dict(variant=v, **report(f[f.variant == v])) for v in VARIANTS
                        if (f.variant == v).any()]).round(3).to_string(index=False))
    print("\nMAIN by month")
    k = f[f.variant == "MAIN"]
    print(pd.DataFrame([dict(month=a, **report(b)) for a, b in k.groupby("month")]).round(3).to_string(index=False))
