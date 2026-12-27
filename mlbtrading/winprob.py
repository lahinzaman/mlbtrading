"""Home win probability from game state plus a pregame prior.

Input columns: inning, is_top, outs, on1, on2, on3, score_diff (home - away),
prior (pregame home win probability).
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def features(s: pd.DataFrame) -> pd.DataFrame:
    inning = s.inning.clip(upper=9)
    top = s.is_top.astype(int)
    # Outs left in regulation; extra innings are treated like the ninth.
    left = ((9 - inning) * 6 + top * 3 + (3 - s.outs)).clip(lower=1)
    scale = 1 / np.sqrt(left)
    batting = np.where(top == 1, -1, 1)  # +1 when the home team bats
    prior = s.prior.clip(0.02, 0.98)
    logit = np.log(prior / (1 - prior))
    threat = (s.on1.astype(int) + 1.6 * s.on2.astype(int)
              + 2.0 * s.on3.astype(int)) * (3 - s.outs)
    return pd.DataFrame({
        "diff": s.score_diff,
        "diff_scaled": s.score_diff * scale,
        "threat": batting * threat,
        "threat_scaled": batting * threat * scale,
        "batting_scaled": batting * scale,
        "prior": logit,
        "prior_left": logit * left / 54,
    }, index=s.index)


def train(states: pd.DataFrame, home_win):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return model.fit(features(states), home_win)


def predict(model, states: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(features(states))[:, 1]
