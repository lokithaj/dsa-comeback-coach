"""
Average the evaluation over several simulated learners, so one lucky / unlucky
test split doesn't decide the conclusion.

Usage:  python -m src.benchmark [--seeds 10]
"""
import argparse
import warnings

import pandas as pd

from .common import load_topics
from .evaluate import run_evaluation
from .generate_data import simulate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    topics = load_topics()
    rows = []
    for seed in range(1, args.seeds + 1):
        log = simulate(seed)
        log["date"] = pd.to_datetime(log["date"])
        rows += run_evaluation(log, topics)["results"]
    df = pd.DataFrame(rows).groupby("model")[["AUC", "Log-loss", "Brier"]].agg(["mean", "std"])
    print(f"Mean (std) over {args.seeds} simulated learners, time-based split:\n")
    print(df.round(3).sort_values(("AUC", "mean")).to_string())


if __name__ == "__main__":
    main()
