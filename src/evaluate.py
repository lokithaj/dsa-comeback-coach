"""Train HLR + baselines with a time-based split and report metrics."""
import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from .baselines import FixedHalfLife, GlobalAverage, LogReg
from .features import build_dataset, to_arrays
from .hlr import HalfLifeRegression


def time_split(ds, test_frac=0.2):
    """Train on the past, test on the future. A random split would leak future practice."""
    ds = ds.sort_values("date").reset_index(drop=True)
    cut = int(len(ds) * (1 - test_frac))
    return ds.iloc[:cut], ds.iloc[cut:]


def score(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "AUC": float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan"),
        "Log-loss": float(log_loss(y, p, labels=[0, 1])),
        "Brier": float(brier_score_loss(y, p)),
    }


def reliability(y, p, bins=5):
    """For a calibration plot: predicted vs actual recall per bin."""
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.sum():
            out.append({"bin": f"{lo:.1f}-{hi:.1f}", "predicted": float(p[m].mean()),
                        "actual": float(y[m].mean()), "count": int(m.sum())})
    return out


def run_evaluation(log, topics):
    ds = build_dataset(log, topics)
    train, test = time_split(ds)
    Xtr, dtr, ytr = to_arrays(train)
    Xte, dte, yte = to_arrays(test)

    models = [GlobalAverage(), FixedHalfLife(), LogReg()]
    hlr = HalfLifeRegression()
    hlr.name = "Half-Life Regression"
    models.append(hlr)

    results = []
    for m in models:
        m.fit(Xtr, dtr, ytr)
        results.append({"model": m.name, **score(yte, m.predict_recall(Xte, dte))})

    return {
        "n_reviews": int(len(ds)),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "test_from": str(test["date"].min())[:10],
        "results": results,
        "reliability": reliability(yte, hlr.predict_recall(Xte, dte)),
    }


def fit_full(log, topics):
    """Final model for the app: trained on ALL reviews."""
    X, d, y = to_arrays(build_dataset(log, topics))
    return HalfLifeRegression().fit(X, d, y)
