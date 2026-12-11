"""
Turn a practice log into training rows.

Each row answers: "Given everything that happened on this topic before, and the
time since it was last practised, did I recall it this time?"

Label  y = 1 if the problem was solved WITHOUT hints (clean recall), else 0.
First-ever attempts on a topic are skipped: there is nothing to forget yet.

Because log2(half-life) is linear in the features, every clean recall MULTIPLIES
the half-life by a learned factor (2 ** weight) -- the same idea as Anki's
growing review intervals. Duolingo's paper used sqrt(counts); plain counts gave
better test AUC here (see README).
"""
import numpy as np
import pandas as pd

FEATURE_NAMES = [
    "bias",
    "clean recalls so far",
    "failed recalls so far",
    "topic level 2",
    "topic level 3",
    "problem Medium",
    "problem Hard",
]


def feature_vector(n_right, n_wrong, level, difficulty) -> np.ndarray:
    return np.array([
        1.0,
        float(n_right),
        float(n_wrong),
        float(level == 2),
        float(level == 3),
        float(difficulty == "Medium"),
        float(difficulty == "Hard"),
    ])


def recalled(row) -> int:
    return int(row["solved"] == 1 and row["hints"] == 0)


def build_dataset(log: pd.DataFrame, topics: dict) -> pd.DataFrame:
    """Return one row per review, with features, gap in days and label."""
    state = {}   # topic -> dict(n_right, n_wrong, last)
    rows = []
    for _, r in log.iterrows():
        t = r["topic"]
        if t not in topics:
            continue
        y = recalled(r)
        s = state.get(t)
        if s is not None:
            gap = max((r["date"] - s["last"]).total_seconds() / 86400, 1 / 48)  # at least 30 min
            x = feature_vector(s["n_right"], s["n_wrong"], topics[t]["level"], r["difficulty"])
            rows.append({"date": r["date"], "topic": t, "delta": gap, "y": y, "x": x})
        else:
            s = state[t] = {"n_right": 0, "n_wrong": 0, "last": None}
        s["n_right"] += y
        s["n_wrong"] += 1 - y
        s["last"] = r["date"]
    return pd.DataFrame(rows)


def to_arrays(ds: pd.DataFrame):
    X = np.vstack(ds["x"].values)
    return X, ds["delta"].to_numpy(float), ds["y"].to_numpy(int)
