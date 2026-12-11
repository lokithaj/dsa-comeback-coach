"""
Use the trained model to answer: "I'm back after a break. What have I forgotten,
and what should I do today?"
"""
import datetime as dt

import numpy as np
import pandas as pd

from .common import topo_order
from .features import feature_vector, recalled

REVIEW_AT = 0.8        # schedule a review when predicted recall drops to this
WEAK = 0.6             # below this a prerequisite is "shaky"


def _days(a, b):
    return (a - b).total_seconds() / 86400


def topic_states(log: pd.DataFrame, topics: dict, model, now: dt.datetime) -> pd.DataFrame:
    """Current memory state of every topic."""
    rows = []
    for t, info in topics.items():
        hist = log[(log.topic == t) & (log.date <= now)]
        base = {"topic": t, "name": info["name"], "level": info["level"], "importance": info["importance"]}
        if hist.empty:
            rows.append({**base, "status": "Not started", "attempts": 0, "recall": np.nan})
            continue
        ys = hist.apply(recalled, axis=1)
        n_right, n_wrong = int(ys.sum()), int(len(ys) - ys.sum())
        last = hist.date.max()
        x = feature_vector(n_right, n_wrong, info["level"], "Medium")
        h = float(model.predict_half_life(x)[0])
        gap = max(_days(now, last), 0)
        recall = float(model.predict_recall(x, [gap])[0])
        strength = float(model.predict_strength(x, [gap])[0])
        # time until pure strength falls to REVIEW_AT: delta = h * log2(1/REVIEW_AT)
        due = last + dt.timedelta(days=h * np.log2(1 / REVIEW_AT))
        status = "Strong" if recall >= 0.7 else "Fading" if recall >= 0.45 else "Forgotten"
        rows.append({**base, "status": status, "attempts": len(hist), "clean": n_right,
                     "failed": n_wrong, "last_practised": last, "days_since": gap,
                     "half_life": h, "recall": recall, "strength": strength, "review_due": due})
    return pd.DataFrame(rows)


def _url(row, problems):
    slug = row.get("slug") if hasattr(row, "get") else None
    if isinstance(slug, str) and slug:
        return f"https://leetcode.com/problems/{slug}/"
    hit = problems[problems.title == row["problem"]]
    return hit.url.iloc[0] if len(hit) else None


def _pick_problem(problems, log, topic, recall, now):
    """
    Forgotten topic (recall < 0.5): RE-SOLVE one of your own old problems (retrieval practice:
    rebuilding a solution you once knew is the fastest way back).
    Otherwise: a NEW problem at a difficulty matched to your recall.
    """
    mine = log[(log.topic == topic) & (log.solved == 1) & (log.date <= now)]
    if recall < 0.5 and len(mine):
        # warm up: easiest first, then one you struggled with, then the one solved longest ago
        g = mine.assign(struggle=mine.hints).groupby("problem").agg(
            last=("date", "max"), struggle=("struggle", "max"), difficulty=("difficulty", "last"))
        if "slug" in mine:
            g["slug"] = mine.groupby("problem")["slug"].last()
        g["rank"] = g.difficulty.map({"Easy": 0, "Medium": 1, "Hard": 2}).fillna(1)
        best = g.sort_values(["rank", "struggle", "last"], ascending=[True, False, True]).iloc[0]
        row = {"problem": best.name, "slug": best.get("slug")}
        return {"title": best.name, "difficulty": best.difficulty, "url": _url(row, problems),
                "kind": f"🔁 Re-solve (you solved it on {best['last']:%d %b})"}

    want = "Easy" if recall < 0.4 else "Medium" if recall < 0.75 else "Hard"
    rank = {"Easy": 0, "Medium": 1, "Hard": 2}
    pool = problems[problems.topic == topic].copy()
    solved_before = set(mine.problem)
    pool["dist"] = (pool.difficulty.map(rank) - rank[want]).abs()
    pool["seen"] = pool.title.isin(solved_before).astype(int)
    p = pool.sort_values(["seen", "dist"]).iloc[0]
    return {"title": p.title, "difficulty": p.difficulty, "url": p.url,
            "kind": "🆕 New problem" if not p.seen else "🔁 Re-solve"}


def practice_again(log: pd.DataFrame, states: pd.DataFrame, problems: pd.DataFrame,
                   now: dt.datetime, n: int = 15) -> pd.DataFrame:
    """Your own solved problems that are most worth re-solving now."""
    hist = log[log.date <= now]
    solved = hist[hist.solved == 1]
    if solved.empty:
        return pd.DataFrame()
    agg = {"topic": ("topic", "last"), "difficulty": ("difficulty", "last"),
           "last_solved": ("date", "max"), "times": ("date", "count")}
    if "slug" in hist:
        agg["slug"] = ("slug", "last")
    g = solved.groupby("problem").agg(**agg)
    # struggled = ever failed or needed 3+ tries on this problem
    bad = hist.assign(bad=(hist.solved == 0) | (hist.hints > 0)).groupby("problem")["bad"].any()
    g["struggled"] = bad.reindex(g.index).fillna(False)
    st_ = states.set_index("topic")
    g["topic_recall"] = g.topic.map(st_["recall"])
    g["importance"] = g.topic.map(st_["importance"])
    g = g[g.topic_recall < REVIEW_AT]
    if g.empty:
        return pd.DataFrame()
    g["days_ago"] = [(now - d).days for d in g.last_solved]
    g["priority"] = (1 - g.topic_recall) * g.importance * np.where(g.struggled, 1.5, 1.0)
    g = g.sort_values(["priority", "days_ago"], ascending=False).head(n).reset_index()
    g["url"] = [_url(r, problems) for _, r in g.iterrows()]
    g["why"] = [("you struggled with it · " if r.struggled else "") +
                f"topic recall {r.topic_recall:.0%} · solved {r.days_ago} days ago" for _, r in g.iterrows()]
    return g


def comeback_plan(states: pd.DataFrame, topics: dict, problems: pd.DataFrame,
                  log: pd.DataFrame, now: dt.datetime, k: int = 4) -> pd.DataFrame:
    """Pick k topics to revise today, fixing shaky prerequisites first."""
    s = states.dropna(subset=["recall"]).set_index("topic")
    if s.empty:
        return pd.DataFrame()
    # need = how much is forgotten x how much it matters
    s["need"] = (1 - s["recall"]) * s["importance"]
    chosen, reasons = [], {}
    for t in s[s.recall < REVIEW_AT].sort_values("need", ascending=False).index:
        if len(chosen) >= k:
            break
        # first pull in practised prerequisites that are shaky
        for p in topics[t]["prereqs"]:
            if p in s.index and s.at[p, "recall"] < WEAK and p not in chosen and len(chosen) < k:
                chosen.append(p)
                reasons[p] = f"Prerequisite for {topics[t]['name']} and it has faded"
        if t not in chosen and len(chosen) < k:
            chosen.append(t)
            reasons[t] = (f"{s.at[t, 'days_since']:.0f} days since last practice; "
                          f"memory half-life is only {s.at[t, 'half_life']:.1f} days")
    order = [t for t in topo_order(topics) if t in chosen]   # foundations first
    rows = []
    for i, t in enumerate(order, 1):
        prob = _pick_problem(problems, log, t, s.at[t, "recall"], now)
        rows.append({"step": i, "topic": t, "name": topics[t]["name"], "recall": s.at[t, "recall"],
                     "why": reasons[t], "problem": prob["title"], "difficulty": prob["difficulty"],
                     "url": prob["url"], "kind": prob["kind"]})
    return pd.DataFrame(rows)


def recall_curve(log: pd.DataFrame, topics: dict, model, topic: str, end: dt.datetime, step_h=6):
    """Predicted recall over time for one topic, updating after every attempt."""
    hist = log[(log.topic == topic) & (log.date <= end)].sort_values("date")
    if hist.empty:
        return pd.DataFrame(columns=["date", "recall"]), hist
    level = topics[topic]["level"]
    points, n_right, n_wrong = [], 0, 0
    times = list(hist.date) + [end]
    for i, (_, r) in enumerate(hist.iterrows()):
        y = recalled(r)
        n_right, n_wrong = n_right + y, n_wrong + 1 - y
        x = feature_vector(n_right, n_wrong, level, "Medium")
        t0, t1 = times[i], times[i + 1]
        grid = pd.date_range(t0, t1, freq=f"{step_h}h").append(pd.DatetimeIndex([t1]))
        gaps = np.array([_days(g, t0) for g in grid])
        for g, p in zip(grid, model.predict_recall(x, gaps)):
            points.append({"date": g, "recall": p})
    return pd.DataFrame(points), hist


def detect_breaks(log: pd.DataFrame, now: dt.datetime, min_days: int = 7) -> pd.DataFrame:
    """Gaps of min_days+ with no practice: your exam / project breaks."""
    days = sorted(set(log[log.date <= now].date.dt.normalize()))
    if not days:
        return pd.DataFrame()
    days.append(pd.Timestamp(now).normalize())
    gaps = [{"from": a + pd.Timedelta(days=1), "to": b - pd.Timedelta(days=1), "days": (b - a).days - 1}
            for a, b in zip(days[:-1], days[1:]) if (b - a).days - 1 >= min_days]
    return pd.DataFrame(gaps)
