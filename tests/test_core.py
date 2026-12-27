import numpy as np
import pandas as pd
import pytest

from mlbtrading import backtest, winprob
from mlbtrading.fees import MAKER, fee


@pytest.mark.parametrize("p,rate,want", [(.5, .07, 1.75), (.8, .07, 1.12), (.9, .07, .63),
                                         (.5, MAKER, .44)])
def test_fee(p, rate, want):
    assert fee(p, 100, rate) == want


def ev(p=.8, win=1, ts=100, game="g"):
    return pd.DataFrame([dict(game=game, ts=ts, p_home=p, home_win=win)])


def pr(*rows, game="g"):
    return pd.DataFrame([dict(game=game, ts=t, side=s, price=p, size=n) for t, s, p, n in rows])


def test_never_uses_a_price_from_before_arrival():
    prints = pr((99, "home", .50, 50), (101, "home", .60, 50), (106, "home", .79, 50))
    assert backtest.run(ev(), prints, 0, slippage=0).price.tolist() == [.60]
    assert backtest.run(ev(), prints, 5, slippage=0).empty  # edge gone after 5 s


def test_pnl_and_partial_size():
    t = backtest.run(ev(), pr((101, "home", .60, 4)), 0, slippage=0).iloc[0]
    assert t.contracts == 4
    assert t.pnl == pytest.approx(4 - 2.4 - fee(.6, 4))
    t = backtest.run(ev(win=0), pr((101, "home", .60, 4)), 0, slippage=0).iloc[0]
    assert t.pnl == pytest.approx(-2.4 - fee(.6, 4))


def test_away_side_and_stale_market():
    assert backtest.run(ev(p=.2, win=0), pr((101, "away", .6, 9)), 0).iloc[0].pnl > 0
    assert backtest.run(ev(), pr((200, "home", .6, 9)), 0).empty


def test_one_entry_per_game():
    events = pd.concat([ev(ts=100), ev(ts=200)])
    prints = pr((101, "home", .6, 9), (201, "home", .5, 9))
    assert backtest.run(events, prints, 0).ts.tolist() == [101]


def test_fair_market_loses_after_costs():
    """No edge in, no profit out: random model noise around a fair price."""
    rng = np.random.default_rng(1)
    n = 4000
    fair = rng.uniform(.3, .7, n)
    events = pd.DataFrame(dict(game=range(n), ts=100, home_win=rng.random(n) < fair,
                               p_home=np.clip(fair + rng.normal(0, .1, n), .01, .99)))
    prints = pd.concat([pd.DataFrame(dict(game=range(n), ts=101, side=s, price=p, size=50))
                        for s, p in (("home", fair), ("away", 1 - fair))])
    s = backtest.summarize(backtest.run(events, prints, 0))
    assert s["games"] > 500 and s["roi"] < 0


def test_winprob_direction():
    rng = np.random.default_rng(0)
    n = 5000
    s = pd.DataFrame(dict(inning=rng.integers(1, 10, n), is_top=rng.integers(0, 2, n),
                          outs=rng.integers(0, 3, n), on1=0, on2=0, on3=0,
                          score_diff=rng.integers(-5, 6, n), prior=.5))
    y = s.score_diff + rng.normal(0, 2, n) > 0
    m = winprob.train(s, y)
    q = s.iloc[[0, 0]].assign(score_diff=[-3, 3])
    lo, hi = winprob.predict(m, q)
    assert lo < .3 and hi > .7


def test_ticker_parsing_and_match():
    from mlbtrading import kalshi
    mk = pd.DataFrame([dict(event=e, ticker=f"{e}-{t}", result=r) for e, t, r in (
        ("KXMLBGAME-26JUL011235CWSBAL", "BAL", "yes"), ("KXMLBGAME-26JUL011235CWSBAL", "CWS", "no"),
        ("KXMLBGAME-26JUL021605BALNYYG1", "NYY", "no"), ("KXMLBGAME-26JUL021605BALNYYG1", "BAL", "yes"),
        ("KXMLBGAME-26JUL021935BALNYYG2", "NYY", "yes"), ("KXMLBGAME-26JUL021935BALNYYG2", "BAL", "no"))])
    base = dict(start=pd.Timestamp("2026-07-01", tz="UTC"), moved=False, elo=.5)
    g = pd.DataFrame([dict(base, pk=1, date="2026-07-01", number=1, home="BAL", away="CWS", home_win=1),
                      dict(base, pk=2, date="2026-07-02", number=2, home="NYY", away="BAL", home_win=1),
                      dict(base, pk=3, date="2026-07-03", number=1, home="NYY", away="BAL", home_win=1)])
    m = kalshi.match(g, mk)
    assert m.ticker.tolist() == ["KXMLBGAME-26JUL011235CWSBAL-BAL", "KXMLBGAME-26JUL021935BALNYYG2-NYY"]


def test_states_after_third_out(monkeypatch):
    from mlbtrading import mlb

    def play(inn, top, outs, h, a, end, **on):
        return dict(about=dict(inning=inn, isTopInning=top, isComplete=True, startTime=end, endTime=end),
                    count=dict(outs=outs), matchup=on, result=dict(homeScore=h, awayScore=a))
    monkeypatch.setattr(mlb, "plays", lambda pk: [
        play(9, False, 2, 1, 1, "2026-07-01T00:00:00Z", postOnFirst={"id": 1}),
        play(9, False, 3, 1, 1, "2026-07-01T00:01:00Z", postOnFirst={"id": 1}),
        play(10, True, 1, 1, 2, "2026-07-01T00:02:00Z"),
        play(10, True, 2, 1, 2, "2026-07-01T00:03:00Z")])
    s, _ = mlb.states(1)
    assert s.iloc[1][["inning", "is_top", "outs", "on1", "on2"]].tolist() == [10, True, 0, False, True]
    assert s.score_diff.tolist() == [0, 0, -1] and s.runs.tolist() == [0, 0, -1]
