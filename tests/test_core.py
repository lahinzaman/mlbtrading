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


def fake_states(n_games=600, per=20, edge=0.0, seed=0):
    rng = np.random.default_rng(seed)
    n = n_games * per
    game = np.repeat(np.arange(n_games), per)
    mid = np.repeat(rng.uniform(.25, .75, n_games), per)
    bats = np.repeat(rng.normal(0, .02, n_games), per)
    from mlbtrading.correction import expit, logit
    p = expit(logit(mid) + edge * bats / .02)
    won = (rng.random(n_games) < p[::per]).astype(float)
    return pd.DataFrame(dict(
        game=game, mid=mid, mid60=mid, mid300=mid, prior=mid, p_model=mid, inning=5, is_top=False,
        outs=0, next_bats=.315 + bats, home_pit=.315, away_pit=.315, home_pen=.315, away_pen=.315,
        home_tired=0, away_tired=0, park=8.9, home_win=won[game], target=mid + .1 * edge * bats))


@pytest.mark.parametrize("kind", ["outcome", "drift"])
def test_correction_stays_at_price_without_signal(kind):
    from mlbtrading import correction
    e = fake_states()
    e["target"] = e.mid + np.random.default_rng(1).normal(0, .03, len(e))
    p = correction.predict(correction.fit(e, kind), e)
    assert np.abs(p - e.mid).mean() < .02


def test_correction_finds_planted_signal():
    from mlbtrading import correction
    m = correction.fit(fake_states(1500, edge=.6), "outcome")
    assert m["b"][correction.FEATURES.index("bats")] > .3


def test_context_does_not_leak_the_future(monkeypatch):
    from mlbtrading import context, mlb

    def play(i, inn, top, outs, batter, pitcher, event="Single"):
        t = f"2026-07-01T00:{i:02d}:00Z"
        return dict(about=dict(inning=inn, isTopInning=top, isComplete=True, startTime=t, endTime=t),
                    count=dict(outs=outs), matchup=dict(batter={"id": batter}, pitcher={"id": pitcher}),
                    result=dict(homeScore=0, awayScore=0, event=event))
    base = [play(i, 1, True, 0, 100 + i, 1) for i in range(9)]
    end = play(12, 1, True, 1, 101, 1)

    def run(second_time_batter, second_pitcher):
        game = base + [play(10, 1, True, 0, second_time_batter, second_pitcher), end]
        monkeypatch.setattr(mlb, "plays", lambda pk: game)
        g = pd.DataFrame([dict(pk=1, start=pd.Timestamp("2026-07-01"), home="A", away="B"),
                          dict(pk=2, start=pd.Timestamp("2026-07-02"), home="A", away="B")])
        d = context.build(g)
        return d[d.ts == d.ts.iloc[8]].drop(columns="game").iloc[0]  # just before that at-bat
    a, b = run(100, 1), run(999, 2)
    pd.testing.assert_series_equal(a, b)


def quote_sim(trades, **kw):
    """trades: (ts, taker bought home?, yes price, size)"""
    from mlbtrading import maker
    ts, th, y, n = (np.array(c) for c in zip(*trades))
    opts = dict(latency=1.0, width=.01)
    opts.update(kw)
    return maker.simulate(ts.astype(float), th.astype(bool), y.astype(float), n.astype(float),
                          np.ones(len(ts), bool), np.zeros(len(ts)), **opts)


BOOK = [(0, True, .52, 5), (0, False, .48, 5)]  # mid .50 -> we bid .48, offer .52


def test_maker_strict_needs_trade_through():
    assert quote_sim(BOOK + [(10, False, .48, 50)]) == []
    assert len(quote_sim(BOOK + [(10, False, .48, 50)], strict=False)) == 1
    (_, side, price, n), = quote_sim(BOOK + [(10, False, .47, 50)])
    assert (side, n) == (1, 10) and price == pytest.approx(.48)


def test_maker_gets_picked_off_at_the_stale_price():
    crash = BOOK + [(10, True, .32, 5), (10, False, .30, 5), (10.5, False, .30, 50), (12, False, .30, 50)]
    fills = quote_sim(crash)
    assert all(f[2] == pytest.approx(.48) for f in fills) and sum(f[3] for f in fills) == 10


def test_maker_respects_position_cap():
    dump = BOOK + [(10 + 5 * k, False, .47 - .02 * k, 99) for k in range(12)]
    assert sum(f[1] * f[3] for f in quote_sim(dump)) <= 30
