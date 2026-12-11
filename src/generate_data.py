"""
Simulate a student's DSA practice log, including exam breaks.

This produces demo data so the app works out of the box. The simulated learner
forgets with a hidden, per-topic half-life that grows after each successful
review and shrinks after a failure. The model never sees those hidden values; it
only sees the log, just as it would with your real practice history.

Usage:  python -m src.generate_data [--seed 7] [--days 190]
"""
import argparse
import datetime as dt

import numpy as np
import pandas as pd

from .common import DEMO_LOG, load_problems, load_topics, topo_order

# Day ranges (relative to the start date) with no practice: exams, projects, a trip.
BREAKS = [(42, 60), (112, 136), (165, 172)]
DIFF_EXPONENT = {"Easy": 0.7, "Medium": 1.0, "Hard": 1.6}   # harder problem -> lower solve chance
BASE_HALF_LIFE = {1: 3.0, 2: 2.0, 3: 1.4}                   # days, after first exposure


def simulate(seed: int = 7, days: int = 190, start: str = "2026-06-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    topics = load_topics()
    order = topo_order(topics)
    problems = load_problems()
    start_date = dt.datetime.fromisoformat(start)

    # Hidden learner state
    aptitude = {t: rng.lognormal(0, 0.35) for t in topics}   # some topics just "click" more
    half_life, last_seen = {}, {}
    introduced = []
    rows = []
    practice_days = 0

    def true_recall(t, now):
        if t not in last_seen:
            return 0.0
        gap = (now - last_seen[t]).total_seconds() / 86400
        return 2 ** (-gap / half_life[t])

    for day in range(days):
        if any(a <= day < b for a, b in BREAKS):
            continue
        if rng.random() > 0.7:          # skipped day
            continue
        practice_days += 1
        # introduce a new topic roughly every 5 practice days
        if len(introduced) < len(order) and (not introduced or practice_days % 5 == 0):
            introduced.append(order[len(introduced)])

        n_problems = rng.integers(1, 5)
        hour = rng.uniform(17, 23)
        for k in range(n_problems):
            now = start_date + dt.timedelta(days=day, hours=hour + 0.4 * k)
            # half the time work on the newest topic, otherwise revise an older one
            if rng.random() < 0.5 or len(introduced) == 1:
                t = introduced[-1]
            else:
                t = introduced[rng.integers(0, len(introduced) - 1)]
            level = topics[t]["level"]

            # choose a problem: easier when the topic is new
            pool = problems[problems.topic == t]
            weights = np.where(pool.difficulty == "Easy", 3.0 if t not in last_seen else 1.0, 1.0)
            weights = np.where(pool.difficulty == "Hard", 0.3, weights)
            prob = pool.sample(1, weights=weights, random_state=int(rng.integers(1e9))).iloc[0]

            if t not in last_seen:
                p = {1: 0.75, 2: 0.6, 3: 0.45}[level]
            else:
                p = true_recall(t, now)
            p = p ** DIFF_EXPONENT[prob.difficulty]
            # weak prerequisites make the topic harder
            pre = [true_recall(q, now) for q in topics[t]["prereqs"]]
            if pre and np.mean(pre) < 0.5:
                p *= 0.85
            p = 0.05 + 0.9 * p              # slips and lucky guesses

            outcome = rng.random()
            solved = outcome < p
            hints = 0
            if not solved:
                # sometimes you get there with hints
                hints = int(rng.integers(1, 3))
                solved = rng.random() < 0.45
            elif outcome > p - 0.08:
                hints = 1                    # barely got it

            base_time = {"Easy": 15, "Medium": 30, "Hard": 55}[prob.difficulty]
            time_min = round(base_time * rng.lognormal(0, 0.3) * (1.4 if hints else 1.0))

            rows.append({
                "date": now.strftime("%Y-%m-%d %H:%M"),
                "topic": t,
                "problem": prob.title,
                "difficulty": prob.difficulty,
                "solved": int(solved),
                "time_min": time_min,
                "hints": hints,
            })

            # update hidden memory state
            clean = solved and hints == 0
            if t not in last_seen:
                half_life[t] = BASE_HALF_LIFE[level] * aptitude[t] * (1.5 if clean else 1.0)
            elif clean:
                half_life[t] *= rng.uniform(1.6, 2.4)
            else:
                half_life[t] = max(0.7, half_life[t] * 0.55)
            half_life[t] = min(half_life[t], 120)
            last_seen[t] = now

    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--days", type=int, default=190)
    args = ap.parse_args()
    df = simulate(args.seed, args.days)
    df.to_csv(DEMO_LOG, index=False)
    print(f"Wrote {len(df)} attempts over {df.date.str[:10].nunique()} practice days -> {DEMO_LOG}")


if __name__ == "__main__":
    main()
