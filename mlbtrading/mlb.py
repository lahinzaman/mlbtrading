"""MLB schedule and play-by-play, cached under data/mlb_v2."""
import gzip
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

API = "https://statsapi.mlb.com/api/v1"
CACHE = Path("data/mlb_v2")  # v2 adds batter and pitcher ids


def _get(path, **params):
    for i in range(6):
        try:
            r = requests.get(API + path, params=params, timeout=30)
            if r.status_code == 200:
                return r.json()
            err = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            err = str(e)
        time.sleep(2 ** i)
    raise RuntimeError(f"{path}: {err}")


def schedule(start, end):
    """Finished regular-season games, one row per game."""
    data = _get("/schedule", sportId=1, gameType="R", startDate=start, endDate=end,
                hydrate="team")
    rows = {}
    for day in data["dates"]:
        for g in day["games"]:
            h, a = g["teams"]["home"], g["teams"]["away"]
            if g["status"]["codedGameState"] != "F" or h.get("score") == a.get("score"):
                continue
            rows[g["gamePk"]] = dict(
                pk=g["gamePk"], start=pd.Timestamp(g["gameDate"]), date=g["officialDate"],
                number=g["gameNumber"], home=h["team"]["abbreviation"],
                away=a["team"]["abbreviation"], home_win=int(h["score"] > a["score"]),
                moved="resumeDate" in g or "rescheduleDate" in g or "rescheduledFrom" in g
                      or "resumedFrom" in g)
    return pd.DataFrame(rows.values()).sort_values(["start", "pk"], ignore_index=True)


FIELDS = ("allPlays,result,awayScore,homeScore,event,about,isTopInning,inning,startTime,"
          "endTime,isComplete,isScoringPlay,count,outs,matchup,postOnFirst,postOnSecond,"
          "postOnThird,batter,pitcher,id")


def plays(pk):
    f = CACHE / f"{pk}.json.gz"
    if not f.exists():
        d = _get(f"/game/{pk}/playByPlay", fields=FIELDS)["allPlays"]
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(json.dumps(d).encode()))
        tmp.rename(f)
    return json.loads(gzip.decompress(f.read_bytes()))


def states(pk):
    """Game state facing the NEXT batter, stamped with the end of each play."""
    raw = [p for p in plays(pk) if p["about"].get("isComplete") and "endTime" in p["about"]]
    rows, prev = [], 0
    for p in raw[:-1]:  # nothing left to trade after the last play
        a, m = p["about"], p["matchup"]
        inning, top, outs = a["inning"], a["isTopInning"], p["count"]["outs"]
        bases = [f"postOn{b}" in m for b in ("First", "Second", "Third")]
        diff = p["result"]["homeScore"] - p["result"]["awayScore"]
        if outs >= 3:
            inning, top, outs = inning + (not top), not top, 0
            bases = [False, inning > 9, False]  # automatic runner in extras
        rows.append(dict(game=pk, ts=pd.Timestamp(a["endTime"]).timestamp(), inning=inning,
                         is_top=top, outs=outs, on1=bases[0], on2=bases[1], on3=bases[2],
                         score_diff=diff, runs=diff - prev))
        prev = diff
    first = pd.Timestamp(raw[0]["about"]["startTime"]).timestamp() if raw else None
    return pd.DataFrame(rows), first


def download(pks, workers=6):
    with ThreadPoolExecutor(workers) as ex:
        for i, _ in enumerate(ex.map(plays, pks), 1):
            if i % 500 == 0:
                print(f"mlb {i}/{len(pks)}", flush=True)


def elo_priors(games, k=4.0, home_adv=24.0):
    """Pregame home win probability using only earlier results."""
    r, out, season = {}, [], None
    for g in games.itertuples():
        if g.start.year != season:
            season = g.start.year
            r = {t: 1500 + (v - 1500) * 0.6 for t, v in r.items()}
        h, a = r.get(g.home, 1500.0), r.get(g.away, 1500.0)
        p = 1 / (1 + 10 ** ((a - h - home_adv) / 400))
        out.append(p)
        r[g.home], r[g.away] = h + k * (g.home_win - p), a - k * (g.home_win - p)
    return out
