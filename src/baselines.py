"""Simple models HLR has to beat. Without them you cannot claim the model works."""
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


class GlobalAverage:
    """Predicts the same recall probability for everything."""
    name = "Global average"

    def fit(self, X, delta, y):
        self.p = y.mean()
        return self

    def predict_recall(self, X, delta):
        return np.full(len(delta), self.p)


class FixedHalfLife:
    """One forgetting curve for every topic and every learner history."""
    name = "Fixed half-life"

    def fit(self, X, delta, y):
        def loss(log_h):
            p = np.clip(2.0 ** (-delta / np.exp(log_h)), EPS, 1 - EPS)
            return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        self.h = float(np.exp(minimize_scalar(loss, bounds=(-4, 6), method="bounded").x))
        return self

    def predict_recall(self, X, delta):
        return 2.0 ** (-np.asarray(delta) / self.h)


class LogReg:
    """Logistic regression on the same features plus log(gap). A strong, generic baseline."""
    name = "Logistic regression"

    def _feats(self, X, delta):
        return np.column_stack([X[:, 1:], np.log1p(delta)])

    def fit(self, X, delta, y):
        self.clf = LogisticRegression(max_iter=1000).fit(self._feats(X, delta), y)
        return self

    def predict_recall(self, X, delta):
        return self.clf.predict_proba(self._feats(X, delta))[:, 1]
