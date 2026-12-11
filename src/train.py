"""
Evaluate HLR vs baselines, then save the final model.

Usage:  python -m src.train                    # uses data/demo_log.csv
        python -m src.train --log data/leetcode_log.csv
"""
import argparse
import json

import pandas as pd

from .common import DEMO_LOG, MODELS, load_log, load_topics
from .evaluate import fit_full, run_evaluation
from .features import FEATURE_NAMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(DEMO_LOG))
    args = ap.parse_args()

    topics = load_topics()
    log = load_log(args.log)
    report = run_evaluation(log, topics)

    print(f"\nReviews: {report['n_reviews']}  (train {report['n_train']}, "
          f"test {report['n_test']} from {report['test_from']} onwards)\n")
    print(pd.DataFrame(report["results"]).set_index("model").round(3).to_string())

    model = fit_full(log, topics)
    MODELS.mkdir(exist_ok=True)
    model.save(MODELS / "hlr.json")
    with open(MODELS / "metrics.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\nLearned weights (positive = longer memory):")
    for name, w in zip(FEATURE_NAMES, model.theta):
        print(f"  {name:28s} {w:+.3f}")
    print(f"\nSaved model -> {MODELS / 'hlr.json'}")


if __name__ == "__main__":
    main()
