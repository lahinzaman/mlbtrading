"""Download training play-by-play and one test month of Kalshi trades."""
import argparse
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from mlbtrading import kalshi, mlb


def load_games(end):
    g = pd.concat([mlb.schedule("2025-03-01", "2025-11-30"), mlb.schedule("2026-03-01", end)],
                  ignore_index=True)
    g["elo"] = mlb.elo_priors(g)
    return g


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--start", default="2026-07-01")
    a.add_argument("--end", default="2026-07-31")
    a.add_argument("--limit", type=int)
    a = a.parse_args()
    games = load_games(a.end)
    test = games[games.date.between(a.start, a.end)]
    mk = kalshi.markets(a.start)
    m = kalshi.match(test, mk)
    print(f"games {len(games)}, test {len(test)}, matched {len(m)}, "
          f"result disagreements {((m.result == 'yes') != (m.home_win == 1)).sum()}", flush=True)
    print("unmatched:", sorted(set(test.pk) - set(m.pk)), flush=True)
    if a.limit:
        m = m.head(a.limit)
    else:
        mlb.download(list(games.pk))

    def one(g):
        s, first = mlb.states(g.pk)
        return len(kalshi.trades(g.ticker, first - 1800, s.ts.max() + 600))

    n = 0
    with ThreadPoolExecutor(4) as ex:
        for i, k in enumerate(ex.map(one, m.itertuples()), 1):
            n += k
            if i % 10 == 0 or i == len(m):
                print(f"kalshi {i}/{len(m)} games, {n:,} trades", flush=True)
