"""Who is pitching, who bats next and how good they are.

Ratings use only games that started earlier. Within a game, a state uses only
plays already finished; the next hitters come from lineup slots already seen, so
an unannounced pinch hitter or pitching change is never leaked. Starting pitchers
and lineups are public before the game.
"""
from collections import defaultdict

import pandas as pd

from . import mlb

VALUE = {"Walk": .69, "Hit By Pitch": .72, "Single": .88, "Double": 1.25, "Triple": 1.58,
         "Home Run": 2.0}
NOT_PA = ("Caught Stealing", "Pickoff", "Stolen Base", "Runner Out", "Wild Pitch",
          "Passed Ball", "Balk", "Other Advance", "Game Advisory",
          "Defensive Indiff", "Ejection")
MEAN = .315


class Rate:
    """Running average shrunk toward the league mean."""

    def __init__(self, k, mean=MEAN):
        self.k, self.mean = k, mean
        self.s, self.n = defaultdict(float), defaultdict(float)

    def get(self, key):
        return (self.s[key] + self.k * self.mean) / (self.n[key] + self.k)

    def add(self, key, value):
        self.s[key] += value
        self.n[key] += 1


def is_pa(p):
    return not p["result"].get("event", "").startswith(NOT_PA)


def build(games):
    """One row per state, in the same order as mlb.states, with player context."""
    bat, pit = Rate(150), Rate(200)
    pen, park = Rate(500), Rate(30, 8.9)
    out = []
    for g in games.sort_values(["start", "pk"]).itertuples():
        raw = [p for p in mlb.plays(g.pk)
               if p["about"].get("isComplete") and "endTime" in p["about"]]
        s, _ = mlb.states(g.pk)
        if not len(s):
            continue
        pas = {top: [p["matchup"]["batter"]["id"] for p in raw
                     if p["about"]["isTopInning"] == top and is_pa(p)] for top in (True, False)}
        lineup = {t: list(v[:9]) for t, v in pas.items()}
        starter = {}  # keyed by the half in which that pitcher works
        for p in raw:
            starter.setdefault(p["about"]["isTopInning"], p["matchup"]["pitcher"]["id"])
        now, faced, seen = dict(starter), {True: 0, False: 0}, {True: 0, False: 0}
        rows = []
        for p, top_next in zip(raw[:-1], s.is_top):
            top, pid = p["about"]["isTopInning"], p["matchup"]["pitcher"]["id"]
            if pid != now[top]:
                now[top], faced[top] = pid, 0
            if is_pa(p):
                slot = seen[top] % 9
                if slot < len(lineup[top]):
                    lineup[top][slot] = p["matchup"]["batter"]["id"]
                seen[top] += 1
                faced[top] += 1
            nxt = [bat.get(lineup[top_next][(seen[top_next] + j) % 9]) for j in range(3)
                   if (seen[top_next] + j) % 9 < len(lineup[top_next])]
            rows.append(dict(
                next_bats=sum(nxt) / len(nxt) if nxt else MEAN,
                home_pit=pit.get(now.get(True)), away_pit=pit.get(now.get(False)),
                home_tired=faced[True] if now.get(True) == starter.get(True) else 0,
                away_tired=faced[False] if now.get(False) == starter.get(False) else 0,
                home_pen=pen.get(g.home), away_pen=pen.get(g.away), park=park.get(g.home)))
        out.append(pd.concat([s, pd.DataFrame(rows)], axis=1))
        for p in raw:  # update ratings only after the game's own rows are built
            if not is_pa(p) or p["result"].get("event") == "Intent Walk":
                continue
            v, top = VALUE.get(p["result"].get("event"), 0.0), p["about"]["isTopInning"]
            bat.add(p["matchup"]["batter"]["id"], v)
            pid = p["matchup"]["pitcher"]["id"]
            pit.add(pid, v)
            if pid != starter[top]:
                pen.add(g.home if top else g.away, v)
        park.add(g.home, raw[-1]["result"]["homeScore"] + raw[-1]["result"]["awayScore"])
    return pd.concat(out, ignore_index=True)
