"""Small corrections to Kalshi's own price.

Outcome model: logit(p) = logit(price) + b.x, fitted to who won.
Drift model:   p = price + b.x * price * (1 - price), fitted to the price move
               over the next ten minutes.
Both shrink b hard toward zero, i.e. toward "Kalshi is right". Every game carries
the same total weight, because plays in one game share one result.
"""
import numpy as np

FEATURES = ["disagree", "bats", "starter", "pen", "tired", "move60", "move300", "since_open",
            "level", "park"]
SD_GRID = (.003, .01, .03, .1, .3)  # allowed size of a coefficient, in logits per sd


def logit(p):
    p = np.clip(p, .01, .99)
    return np.log(p / (1 - p))


def expit(x):
    return 1 / (1 + np.exp(-x))


def design(e):
    """e needs mid, mid60, mid300 (price now and 60/300 s ago), prior, p_model and context."""
    left = ((9 - e.inning.clip(upper=9)) * 6 + e.is_top.astype(int) * 3 + 3 - e.outs).clip(lower=1)
    root = np.sqrt(left)
    m = logit(e.mid)
    x = e[[]].copy()
    x["disagree"] = logit(e.p_model) - m
    x["bats"] = np.where(e.is_top.astype(bool), -1, 1) * (e.next_bats - .315) / root
    x["starter"] = (e.away_pit - e.home_pit) * (left.clip(upper=18)) / root
    x["pen"] = (e.away_pen - e.home_pen) * left.clip(upper=24) / root
    x["tired"] = (e.away_tired - e.home_tired) / root
    x["move60"], x["move300"] = m - logit(e.mid60), m - logit(e.mid300)
    x["since_open"] = m - logit(e.prior)
    x["level"] = m
    x["park"] = (e.park - 8.9) * m * root / 7
    return x[FEATURES].to_numpy(float)


def _weights(game):
    _, inv, n = np.unique(game, return_inverse=True, return_counts=True)
    return 1 / n[inv]


def _solve(X, mid, y, w, sd, kind):
    b = np.zeros(X.shape[1])
    if kind == "drift":
        Z = X * (mid * (1 - mid))[:, None]
        r = y - mid
        noise = np.average(r ** 2, weights=w)
        A = (Z * w[:, None]).T @ Z / noise + np.eye(len(b)) / sd ** 2
        return np.linalg.solve(A, Z.T @ (w * r) / noise)
    off = logit(mid)
    for _ in range(15):
        p = expit(off + X @ b)
        grad = X.T @ (w * (y - p)) - b / sd ** 2
        H = (X * (w * p * (1 - p))[:, None]).T @ X + np.eye(len(b)) / sd ** 2
        step = np.linalg.solve(H, grad)
        b += step
        if np.abs(step).max() < 1e-8:
            break
    return b


def _apply(X, mid, b, kind):
    p = mid + (X @ b) * mid * (1 - mid) if kind == "drift" else expit(logit(mid) + X @ b)
    return np.clip(p, .001, .999)


def _loss(p, y, w, kind):
    if kind == "drift":
        return np.sum(w * (y - p) ** 2)
    return -np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit(e, kind, folds=5, seed=0):
    """Pick the shrinkage by cross-validation over whole games, then refit."""
    X = design(e)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    X = np.clip((X - mu) / sd, -5, 5)
    mid, w = e.mid.to_numpy(float), _weights(e.game)
    y = (e.target if kind == "drift" else e.home_win).to_numpy(float)
    ids = np.unique(e.game)
    fold = dict(zip(ids, np.random.default_rng(seed).integers(0, folds, len(ids))))
    f = e.game.map(fold).to_numpy()
    score = {}
    for s in SD_GRID:
        score[s] = sum(_loss(_apply(X[f == k], mid[f == k],
                                    _solve(X[f != k], mid[f != k], y[f != k], w[f != k], s, kind),
                                    kind), y[f == k], w[f == k], kind) for k in range(folds))
    best = min(score, key=score.get)
    return dict(kind=kind, mu=mu, sd=sd, b=_solve(X, mid, y, w, best, kind), shrink=best)


def predict(m, e):
    X = np.clip((design(e) - m["mu"]) / m["sd"], -5, 5)
    return _apply(X, e.mid.to_numpy(float), m["b"], m["kind"])
