"""Public Kalshi history for MLB game-winner markets, cached under data/kalshi."""
import random
import re
import threading
import time
from pathlib import Path

import pandas as pd
import requests

API = "https://external-api.kalshi.com/trade-api/v2"
CACHE = Path("data/kalshi")
EVENT = re.compile(r"KXMLBGAME-(\d\d[A-Z]{3}\d\d)(\d{4})([A-Z]+?)(?:G?(\d))?$")
ALIAS = {"ARI": "AZ", "OAK": "ATH", "CHW": "CWS", "WAS": "WSH"}
_lock, _next = threading.Lock(), [0.0]


def _get(path, min_gap=0.12, **params):
    for i in range(60):
        with _lock:  # one shared pace for every thread
            wait = max(0.0, _next[0] - time.time())
            _next[0] = max(_next[0], time.time()) + min_gap
        time.sleep(wait)
        try:
            r = requests.get(API + path, params=params, timeout=30)
        except requests.RequestException:
            time.sleep(2)
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code != 429 and r.status_code < 500:
            r.raise_for_status()
        # Anonymous quota is shared per IP address, so wait as long as Kalshi asks.
        time.sleep(min(float(r.headers.get("X-Ratelimit-Reset", 2)), 15) * random.uniform(.5, 1))
    raise RuntimeError(f"{path}: gave up after repeated refusals")


def pages(path, key, **params):
    while True:
        d = _get(path, **params)
        yield from d.get(key, [])
        if not d.get("cursor"):
            return
        params["cursor"] = d["cursor"]


def markets(since):
    """Settled, archived MLB game markets back to `since` (listing is newest first)."""
    f = CACHE / f"markets_since_{since}.csv"
    if not f.exists():
        rows, n = [], 0
        for m in pages("/historical/markets", "markets", series_ticker="KXMLBGAME", limit=1000):
            rows.append(dict(ticker=m["ticker"], event=m["event_ticker"], result=m["result"],
                             volume=float(m["volume_fp"])))
            # Allow for out-of-order rows: stop after a long run of older games.
            n = n + 1 if m["close_time"][:10] < since else 0
            if n >= 200:
                break
        f.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(f, index=False)
    return pd.read_csv(f)


def match(games, mk):
    """Attach the home team's ticker to each MLB game; ambiguous games are dropped."""
    mk = mk.copy()
    x = mk.event.str.extract(EVENT)
    mk["when"] = pd.to_datetime(x[0] + x[1], format="%y%b%d%H%M", errors="coerce")
    mk["number"] = x[3]
    mk["team"] = mk.ticker.str.rsplit("-", n=1).str[1].replace(ALIAS)
    pairs = mk.groupby("event").team.agg(frozenset)
    idx = {}
    for r in mk.dropna(subset=["when"]).itertuples():
        idx.setdefault((r.when.date().isoformat(), pairs[r.event], r.team), []).append(r)
    out = []
    for g in games.itertuples():
        c = idx.get((g.date, frozenset((g.home, g.away)), g.home), [])
        if len(c) > 1:
            c = [r for r in c if r.number == str(g.number)]
        if len(c) == 1 and not g.moved and c[0].result in ("yes", "no"):
            out.append(dict(g._asdict(), ticker=c[0].ticker, result=c[0].result))
    return pd.DataFrame(out).drop(columns="Index", errors="ignore")


def trades(ticker, start, end):
    """All trades in [start, end] as taker purchases of the home or away side."""
    f = CACHE / "trades" / f"{ticker}.csv.gz"
    if not f.exists():
        rows = [(t["created_time"], t["taker_outcome_side"], t["yes_price_dollars"],
                 t["count_fp"])
                for t in pages("/historical/trades", "trades", ticker=ticker, limit=1000,
                               min_ts=int(start), max_ts=int(end))
                if not t.get("is_block_trade")]
        df = pd.DataFrame(rows, columns=["time", "taker", "yes", "size"])
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.name + ".tmp")
        df.to_csv(tmp, index=False, compression="gzip")
        tmp.rename(f)
    df = pd.read_csv(f)
    df["ts"] = pd.to_datetime(df.time, format="ISO8601").astype("datetime64[ns, UTC]").astype("int64") / 1e9
    home = df.taker == "yes"
    df["side"] = home.map({True: "home", False: "away"})
    df["price"] = df.yes.where(home, 1 - df.yes).round(4)
    return df[["ts", "side", "price", "size", "yes"]].sort_values("ts", ignore_index=True)
