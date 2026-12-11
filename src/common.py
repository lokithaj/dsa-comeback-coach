"""Shared paths and loaders."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"

DEMO_LOG = DATA / "demo_log.csv"
LC_LOG = DATA / "leetcode_log.csv"
LOG_COLUMNS = ["date", "topic", "problem", "difficulty", "solved", "time_min", "hints"]
DIFFICULTIES = ["Easy", "Medium", "Hard"]


def load_topics() -> dict:
    with open(DATA / "topics.json") as f:
        return json.load(f)


def load_problems() -> pd.DataFrame:
    return pd.read_csv(DATA / "problems.csv")


def load_log(path) -> pd.DataFrame:
    """Read a practice log CSV and normalise its types."""
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        df = pd.DataFrame()
    if df.empty:
        return pd.DataFrame({c: pd.Series(dtype="datetime64[ns]" if c == "date" else "object")
                             for c in LOG_COLUMNS})
    missing = set(LOG_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Log is missing columns: {sorted(missing)}")
    df["date"] = pd.to_datetime(df["date"])
    df["solved"] = df["solved"].astype(int)
    df["hints"] = df["hints"].fillna(0).astype(int)
    df["time_min"] = pd.to_numeric(df["time_min"], errors="coerce")
    df["difficulty"] = df["difficulty"].str.title()
    return df.sort_values("date").reset_index(drop=True)


def topo_order(topics: dict) -> list:
    """Topics in prerequisite order (prereqs always come first)."""
    order, seen = [], set()

    def visit(t):
        if t in seen:
            return
        seen.add(t)
        for p in topics[t]["prereqs"]:
            visit(p)
        order.append(t)

    for t in topics:
        visit(t)
    return order
