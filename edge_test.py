"""Walk-forward test of models that start from Kalshi's price.

Plan fixed before any April-June result was seen:
  * predict May, June and July, each fitted only on earlier months;
  * main rule: 5 s delay, 1c edge after fees and 1c slippage, one entry per game;
  * two models: "outcome" (who won) and "drift" (price ten minutes later).
July was already used in the first test, so it is not fully fresh.
August 2026 onward stays locked.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from collect import load_games
from mlbtrading import backtest, context, correction, kalshi, mlb, winprob
from mlbtrading.fees import MAKER, TAKER

END = "2026-07-31"
MONTHS = ["2026-04", "2026-05", "2026-06", "2026-07"]
DELAYS = (0, 2, 5, 10, 30)
MAIN = 5


def mid_at(ts, side, yes, at):
    """Midpoint of the last taker buy (ask) and last taker sell (bid) before `at`.
    Averaging both sides stops bid/ask bounce from looking like a price swing."""
    legs = []
    for s in ("home", "away"):
        k = side == s
        t, y = ts[k], yes[k]
        j = np.searchsorted(t, at, side="right") - 1
        ok = j >= 0
        j = np.maximum(j, 0)
        legs.append((np.where(ok, y[j] if len(y) else np.nan, np.nan),
                     np.where(ok, t[j] if len(t) else -np.inf, -np.inf)))
    (a, ta), (b, tb) = legs
    mid = (a + b) / 2
    newest = np.where(ta > tb, a, b)
    # If one side has gone quiet for two minutes, trust the fresher one.
    return np.where(np.isnan(mid) | (np.abs(ta - tb) > 120), newest, mid)


def one_game(g):
    s, first = mlb.states(g["pk"])
    t = kalshi.trades(g["ticker"], first - 1800, s.ts.max() + 600)
    pre = t[t.ts < first - 60].tail(50)
    if len(pre) < 10 or len(t) < 200:
        return None
    ts, side, yes = t.ts.to_numpy(), t.side.to_numpy(), t.yes.to_numpy()
    at = s.ts.to_numpy()
    q = {"game": g["pk"], "ts": at}
    offsets = {0, 30, 60, 300, 330, 600, 630, 1200, 1230}
    for d in DELAYS:
        offsets |= {d, d - 60, d - 300, d + 10, d + 610}
    last = ts[-1]
    for o in sorted(offsets):
        v = mid_at(ts, side, yes, at + o)
        q[f"m{o}"] = np.where(at + o <= last, v, np.nan)
    q = pd.DataFrame(q).assign(open=np.average(pre.yes, weights=pre["size"]))
    # Money made by takers and makers, by price paid, held to settlement.
    won = np.where(t.side == "home", g["home_win"], 1 - g["home_win"])
    f = t.price * (1 - t.price)
    flow = pd.DataFrame(dict(
        game=g["pk"], phase=np.where(t.ts < first, "pregame", "live"),
        bucket=pd.cut(t.price, [0, .1, .3, .5, .7, .9, 1]).astype(str), size=t["size"],
        paid=t["size"] * t.price, taker=t["size"] * (won - t.price - TAKER * f),
        maker=t["size"] * (t.price - won - MAKER * f)))
    flow = flow.groupby(["game", "phase", "bucket"], as_index=False).sum()
    prints = t[["ts", "side", "price", "size"]].assign(game=g["pk"])
    return q, prints, flow


def load():
    games = load_games(END)
    ctx = context.build(games)
    info = games.set_index("pk")
    ctx["month"] = ctx.game.map(info.date.str[:7])
    ctx["home_win"], ctx["elo"] = ctx.game.map(info.home_win), ctx.game.map(info.elo)
    # Baseline model for each month, trained only on earlier games.
    test = games[games.date.between("2026-03-20", END)]
    mk = pd.concat([kalshi.markets("2026-07-01"), kalshi.markets("2026-03-20")]).drop_duplicates("ticker")
    m = kalshi.match(test, mk)
    have = [(kalshi.CACHE / "trades" / f"{t}.csv.gz").exists() for t in m.ticker]
    m = m[have]
    print(f"matched {len(have)} games, {sum(have)} downloaded")
    with ProcessPoolExecutor() as ex:
        parts = [r for r in ex.map(one_game, m[["pk", "ticker", "home_win"]].to_dict("records"),
                                   chunksize=8) if r]
    q, prints, flow = (pd.concat(x, ignore_index=True) for x in zip(*parts))
    e = ctx.merge(q, on=["game", "ts"], validate="many_to_many").drop_duplicates(["game", "ts"])
    e["prior"] = e.open
    e["month"] = e.month.where(e.month >= MONTHS[0], MONTHS[0])  # late March joins April
    parts = []
    for mo in MONTHS:
        past = ctx[ctx.month < mo] if mo != MONTHS[0] else ctx[ctx.month < "2026-01"]
        model = winprob.train(past.assign(prior=past.elo), past.home_win)
        x = e[e.month == mo]
        if len(x):
            parts.append(x.assign(p_model=winprob.predict(model, x)))
    return pd.concat(parts, ignore_index=True), prints, flow


def at_delay(e, d):
    x = e.assign(mid=e[f"m{d}"], mid60=e[f"m{d-60}"], mid300=e[f"m{d-300}"],
                 start=e[f"m{d+10}"], later=e[f"m{d+610}"])
    x["mid60"], x["mid300"] = x.mid60.fillna(x.open), x.mid300.fillna(x.open)
    # Ten-minute move measured from 10 s after the decision, so one noisy print
    # cannot sit in both the features and the target.
    x["target"] = x.mid + x.later - x.start
    return x.dropna(subset=["mid"]).query("mid > .01 and mid < .99").reset_index(drop=True)


def walk(e, d, kind):
    x, out, fits = at_delay(e, d), [], {}
    for mo in MONTHS[1:]:
        tr, te = x[x.month < mo], x[x.month == mo]
        if kind == "drift":
            tr = tr.dropna(subset=["target"])
        if not len(tr) or not len(te):
            continue
        fits[mo] = m = correction.fit(tr, kind)
        out.append(te.assign(p_home=correction.predict(m, te)))
    return pd.concat(out, ignore_index=True), fits


def by_game_ci(value, game, weight=None, n_boot=2000, seed=0):
    """Mean (or ratio) with a 95% interval from resampling whole games."""
    g = pd.DataFrame(dict(g=np.asarray(game), v=np.asarray(value, float),
                          w=1.0 if weight is None else np.asarray(weight, float))).groupby("g").sum()
    v, w = g.v.to_numpy(), g.w.to_numpy()
    i = np.random.default_rng(seed).integers(0, len(v), (n_boot, len(v)))
    r = v[i].sum(1) / w[i].sum(1)
    return v.sum() / w.sum(), np.quantile(r, .025), np.quantile(r, .975)


def show(title, rows):
    print(f"\n{title}")
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    pd.set_option("display.width", 220)
    e, prints, flow = load()
    print(e.groupby("month").game.nunique().to_string(), f"\n{len(prints):,} trades")
    main = {}
    for kind in ("outcome", "drift"):
        preds = {d: walk(e, d, kind) for d in DELAYS}
        x, fits = main[kind] = preds[MAIN]
        ids = set(x.game)
        pr = prints[prints.game.isin(ids)]
        gain = ((x.mid - x.home_win) ** 2 - (x.p_home - x.home_win) ** 2)
        g, lo, hi = by_game_ci(gain, x.game)
        ok = x.target.notna()
        # Price move captured per unit of predicted edge: 1 = fully right, 0 = no skill.
        c = (x.p_home - x.mid)[ok]
        s, slo, shi = by_game_ci(c * (x.target - x.mid)[ok], x.game[ok], c ** 2)
        print(f"\n===== {kind.upper()} MODEL, {x.game.nunique()} unseen games =====")
        print(f"accuracy gain over price (Brier x1000): {g*1e3:.3f}  [{lo*1e3:.3f}, {hi*1e3:.3f}]")
        print(f"10-min price follow-through per unit of predicted edge: {s:.2f} [{slo:.2f}, {shi:.2f}]")
        print(f"average predicted edge: {np.abs(x.p_home - x.mid).mean()*100:.2f}c, "
              f"99th percentile {np.abs(x.p_home - x.mid).quantile(.99)*100:.2f}c")
        show("weights (last fit)", [dict(zip(correction.FEATURES, f["b"]), month=m, shrink=f["shrink"])
                                     for m, f in fits.items()])
        show("DELAY SWEEP, main rule", [dict(delay=d, **backtest.summarize(
            backtest.run(p, pr, d, min_edge=.01))) for d, (p, _) in preds.items()])
        t = backtest.run(x, pr, MAIN, min_edge=.01)
        t["month"] = t.game.map(x.drop_duplicates("game").set_index("game").month)
        show("main rule by month", [dict(month=m, **backtest.summarize(k)) for m, k in t.groupby("month")])
        show("other edge thresholds at 5 s (exploratory)", [dict(min_edge=k, **backtest.summarize(
            backtest.run(x, pr, MAIN, min_edge=k))) for k in (0, .02, .03)])

    rows = []
    for name, k in (("all scoring plays", e.runs != 0),
                    ("price moved 10c+", (e.runs != 0) & ((e.m30 - e["m-60"]).abs() >= .10))):
        x = e[k]
        sign = np.sign(x.m30 - x["m-60"])
        for later, minutes in ((330, 5), (630, 10), (1230, 20)):
            v = sign * (x[f"m{later}"] - x.m30)
            ok = v.notna()
            a, lo, hi = by_game_ci(v[ok] * 100, x.game[ok])
            rows.append(dict(plays=name, minutes_later=minutes, n=ok.sum(), cents=a, lo=lo, hi=hi))
    show("OVERREACTION: further move in the same direction after 30 s (negative = overreaction)", rows)
    rows = []
    for (phase, bucket), k in flow.groupby(["phase", "bucket"]):
        for who in ("taker", "maker"):
            a, lo, hi = by_game_ci(k[who] * 100, k.game, k["size"])
            rows.append(dict(phase=phase, price=bucket, who=who, contracts_m=k["size"].sum() / 1e6,
                             cents_per_contract=a, lo=lo, hi=hi))
    for phase, k in flow.groupby("phase"):
        for who in ("taker", "maker"):
            a, lo, hi = by_game_ci(k[who] * 100, k.game, k["size"])
            rows.append(dict(phase=phase, price="ALL", who=who, contracts_m=k["size"].sum() / 1e6,
                             cents_per_contract=a, lo=lo, hi=hi))
    show("WHO MAKES MONEY after fees, held to settlement", rows)
