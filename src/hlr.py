"""
Half-Life Regression (Settles & Meeder, Duolingo, ACL 2016), adapted to
binary solve / fail outcomes.

    half-life     h = 2 ** (theta . x)          (days)
    recall prob   p = guess + (1 - guess - slip) * 2 ** (-delta / h)

delta is the number of days since the topic was last practised. theta is learned
by minimising log-loss with L2 regularisation. The gradient is derived by hand
below so the whole model is ~60 lines and easy to explain.

guess / slip (from knowledge tracing) stop the model from being 100% sure:
even right after practice you can slip, and even on a forgotten topic you can
sometimes get lucky.
"""
import json

import numpy as np
from scipy.optimize import minimize

from .features import FEATURE_NAMES

LN2 = np.log(2)
EPS = 1e-6


class HalfLifeRegression:
    def __init__(self, l2: float = 0.05, guess: float = 0.05, slip: float = 0.1,
                 min_h: float = 1 / 24, max_h: float = 180):
        self.l2, self.guess, self.slip = l2, guess, slip
        self.min_z, self.max_z = np.log2(min_h), np.log2(max_h)
        self.theta = None

    # ---- core maths -------------------------------------------------------
    def _z(self, X, theta):
        return np.clip(X @ theta, self.min_z, self.max_z)

    def _loss_and_grad(self, theta, X, delta, y):
        z = self._z(X, theta)
        a = delta * 2.0 ** (-z)                 # a = delta / h
        r = 2.0 ** (-a)                         # pure memory strength
        p = np.clip(self.guess + (1 - self.guess - self.slip) * r, EPS, 1 - EPS)
        loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)) + self.l2 * theta[1:] @ theta[1:]
        # chain rule:  dL/dp * dp/da * da/dz
        dL_dp = -(y / p) + (1 - y) / (1 - p)
        dp_dz = (1 - self.guess - self.slip) * (LN2 ** 2) * r * a
        grad = X.T @ (dL_dp * dp_dz) / len(y)
        grad[1:] += 2 * self.l2 * theta[1:]
        return loss, grad

    # ---- public API -------------------------------------------------------
    def fit(self, X, delta, y):
        theta0 = np.zeros(X.shape[1])
        theta0[0] = 1.0                         # start with h = 2 days
        res = minimize(self._loss_and_grad, theta0, args=(X, delta, y), jac=True, method="L-BFGS-B")
        self.theta = res.x
        return self

    def predict_half_life(self, X):
        return 2.0 ** self._z(np.atleast_2d(X), self.theta)

    def predict_strength(self, X, delta):
        """Pure memory strength 2^(-delta/h), 1.0 right after practice."""
        return 2.0 ** (-np.asarray(delta) / self.predict_half_life(X))

    def predict_recall(self, X, delta):
        """Probability of solving cleanly, including guess / slip."""
        return self.guess + (1 - self.guess - self.slip) * self.predict_strength(X, delta)

    # ---- persistence ------------------------------------------------------
    def to_dict(self):
        return {"l2": self.l2, "guess": self.guess, "slip": self.slip, "theta": self.theta.tolist(), "features": FEATURE_NAMES}

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        m = cls(l2=d["l2"], guess=d.get("guess", 0.05), slip=d.get("slip", 0.1))
        m.theta = np.array(d["theta"])
        return m
