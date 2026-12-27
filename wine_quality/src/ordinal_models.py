"""Classifiers that use the ORDER of the classes (scikit-learn compatible).

OrdinalLogisticRegression - proportional-odds (cumulative logit) model, the classic
    "ordinal logistic regression":  P(y <= k | x) = sigmoid(theta_k - x.w)
    One weight vector w shared by all classes + K-1 increasing thresholds theta.
    Implemented with numpy/scipy (no statsmodels needed). L2 penalty `alpha` on w.

RoundedRegressor - trains any regressor on the class ranks (0, 1, ..., K-1) and
    rounds the prediction to the nearest class: a simple ordinal baseline.

Both expect y with classes whose sorted order is the ordinal order (e.g. 0..K-1).
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin, clone


class OrdinalLogisticRegression(BaseEstimator, ClassifierMixin):
    def __init__(self, alpha=1.0, max_iter=1000):
        self.alpha = alpha
        self.max_iter = max_iter

    def _unpack(self, p, d):
        w = p[:d]
        theta = p[d] + np.concatenate([[0.0], np.cumsum(np.exp(p[d + 1:]))])
        return w, theta

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        K, (n, d) = len(self.classes_), X.shape
        if K < 2:
            raise ValueError("need at least 2 classes")
        yi = np.searchsorted(self.classes_, y)
        has_up, has_lo = yi < K - 1, yi > 0
        up_idx, lo_idx = np.minimum(yi, K - 2), np.maximum(yi - 1, 0)

        # start: w = 0, thresholds from the cumulative class frequencies
        cum = np.clip(np.cumsum(np.bincount(yi, minlength=K))[:-1] / n, 1e-3, 1 - 1e-3)
        t0 = logit(cum)
        gaps = np.maximum(np.diff(t0), 1e-3)
        p0 = np.concatenate([np.zeros(d), [t0[0]], np.log(gaps)])

        def nll_and_grad(p):
            w, theta = self._unpack(p, d)
            eta = X @ w
            F_up = np.where(has_up, expit(theta[up_idx] - eta), 1.0)
            F_lo = np.where(has_lo, expit(theta[lo_idx] - eta), 0.0)
            prob = np.maximum(F_up - F_lo, 1e-12)
            f_up, f_lo = F_up * (1 - F_up), F_lo * (1 - F_lo)   # densities (0 at +-inf)
            loss = -np.log(prob).sum() + 0.5 * self.alpha * w @ w
            grad_w = X.T @ ((f_up - f_lo) / prob) + self.alpha * w
            g_theta = np.zeros(K - 1)
            np.add.at(g_theta, up_idx[has_up], -f_up[has_up] / prob[has_up])
            np.add.at(g_theta, lo_idx[has_lo], f_lo[has_lo] / prob[has_lo])
            # chain rule: theta_j = p_d + sum_{i<j} exp(p_{d+1+i})
            g_p0 = g_theta.sum()
            g_gaps = np.exp(p[d + 1:]) * np.cumsum(g_theta[::-1])[::-1][1:]
            return loss, np.concatenate([grad_w, [g_p0], g_gaps])

        res = minimize(nll_and_grad, p0, jac=True, method="L-BFGS-B",
                       options={"maxiter": self.max_iter})
        self.coef_, self.thresholds_ = self._unpack(res.x, d)
        self.n_iter_, self.converged_ = res.nit, res.success
        return self

    def predict_proba(self, X):
        eta = np.asarray(X, dtype=float) @ self.coef_
        cum = expit(self.thresholds_[None, :] - eta[:, None])        # P(y <= k)
        cum = np.hstack([np.zeros((len(eta), 1)), cum, np.ones((len(eta), 1))])
        return np.clip(np.diff(cum, axis=1), 0, 1)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class RoundedRegressor(BaseEstimator, ClassifierMixin):
    def __init__(self, regressor):
        self.regressor = regressor

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.regressor_ = clone(self.regressor).fit(X, np.searchsorted(self.classes_, y))
        return self

    def predict(self, X):
        r = np.rint(self.regressor_.predict(X)).astype(int)
        return self.classes_[np.clip(r, 0, len(self.classes_) - 1)]
