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
