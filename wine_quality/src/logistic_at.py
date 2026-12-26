"""All-threshold ordinal logistic regression, written to follow mord.LogisticAT.

Used only to run the shared notebook outside Colab, where mord cannot be installed.
Model: one score s(x) = w.x and K-1 ordered thresholds theta_1 <= ... <= theta_{K-1}.
Loss: sum over samples and thresholds of log(1 + exp(-S_ik (theta_k - w.x_i))), where
S_ik = +1 if k >= y_i (the score should lie below threshold k) and -1 otherwise,
plus alpha/2 ||w||^2. Thresholds are cumulative sums of non-negative gaps (L-BFGS-B).
Prediction: the number of thresholds that the score exceeds.
"""
import numpy as np
from scipy import optimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin


def _log_loss(z):
    # log(1 + exp(-z)), stable
    return np.logaddexp(0, -z)


class LogisticAT(BaseEstimator, ClassifierMixin):
    def __init__(self, alpha=1.0, max_iter=1000):
        self.alpha = alpha
        self.max_iter = max_iter

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_, y_idx = np.unique(np.asarray(y), return_inverse=True)
        n, d = X.shape
        K = len(self.classes_)
        L = np.tril(np.ones((K - 1, K - 1)))
        S = np.sign(np.arange(K - 1)[:, None] - y_idx[None, :] + 0.5)  # (K-1, n)

        def obj_grad(x0):
            w, c = x0[:d], x0[d:]
            theta = L @ c
            A = theta[:, None] - (X @ w)[None, :]
            Z = S * A
            obj = _log_loss(Z).sum() + 0.5 * self.alpha * w @ w
            G = -S * expit(-Z)                      # d loss / d A
            grad_w = -(G.sum(axis=0) @ X) + self.alpha * w
            grad_theta = G.sum(axis=1)
            grad_c = L.T @ grad_theta
            return obj, np.concatenate([grad_w, grad_c])

        x0 = np.zeros(d + K - 1)
        x0[d:] = np.r_[0.0, np.ones(K - 2)] if K > 2 else 0.0
        bounds = [(None, None)] * (d + 1) + [(0, None)] * (K - 2)
        sol = optimize.minimize(obj_grad, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                                options={"maxiter": self.max_iter})
        self.coef_ = sol.x[:d]
        self.theta_ = L @ sol.x[d:]
        return self

    def predict(self, X):
        s = np.asarray(X, dtype=float) @ self.coef_
        idx = (self.theta_[:, None] - s[None, :] < 0).sum(axis=0)
        return self.classes_[idx]
