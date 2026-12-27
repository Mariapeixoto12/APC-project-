"""Generate missing values for simulation studies ("amputation"): MCAR, MAR, MNAR.

Works on any numeric feature matrix X (categorical columns encoded as integer codes).
Cells that are already missing (NaN) are never counted as "removed" and never used to
measure imputation error.

Every function returns a boolean mask M with the same shape as X (True = value removed).
Typical use:
    M = ampute(X, mechanism="MAR", p=0.2, rng=seed)
    X_miss = X.copy(); X_miss[M] = np.nan
    ... impute X_miss ...
    nrmse(X, X_imputed, M)        # imputation error on the removed cells only

`p` is always the fraction of the observed feature cells that is removed, so the three
mechanisms are comparable at the same missing rate (10%, 20%, 40%).
"""
import numpy as np
from scipy.special import expit


# ----------------------------------------------------------------------------- helpers
def _as_float(X):
    return np.asarray(X, dtype=float)


def _standardize(A):
    """Standardize each column ignoring NaN; NaN become 0 (the column mean)."""
    with np.errstate(invalid="ignore"):
        mu = np.nanmean(A, axis=0) if A.size else np.zeros(A.shape[1])
        sd = np.nanstd(A, axis=0) if A.size else np.ones(A.shape[1])
    mu = np.nan_to_num(mu)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    return np.nan_to_num((A - mu) / sd, nan=0.0)


def _fit_intercepts(scores, rate, valid):
    """For each column j, find b so that mean(sigmoid(score + b)) over valid cells == rate."""
    b = np.zeros(scores.shape[1])
    for j in range(scores.shape[1]):
        s = scores[valid[:, j], j]
        if s.size == 0:
            continue
        lo, hi = -60.0, 60.0
        for _ in range(80):  # bisection
            mid = (lo + hi) / 2
            if expit(s + mid).mean() > rate:
                hi = mid
            else:
                lo = mid
        b[j] = (lo + hi) / 2
    return b


def _keep_one_per_row(M, obs, rng):
    """Make sure no row loses all of its observed values (only if there are 2+ columns)."""
    if M.shape[1] < 2:
        return M
    for i in np.where((M | ~obs).all(axis=1) & obs.any(axis=1))[0]:
        M[i, rng.choice(np.where(obs[i])[0])] = False
    return M


# ----------------------------------------------------------------------------- mechanisms
def mcar_mask(X, p, rng=None):
    """MCAR: every observed cell is removed independently with probability p."""
    rng = np.random.default_rng(rng)
    X = _as_float(X)
    obs = ~np.isnan(X)
    M = (rng.random(X.shape) < p) & obs
    return _keep_one_per_row(M, obs, rng)


def mar_mask(X, p, p_obs=0.3, strength=2.0, rng=None):
    """MAR (logistic model).

    A random fraction `p_obs` of the columns (the "drivers") is never touched. For each
    other column j, P(missing) = sigmoid(strength * s_j + b_j), where s_j is a random
    linear combination of the (standardized) driver columns. The intercepts b_j are
    fitted so that the overall missing rate is p.
    Drivers are chosen among columns without NaN; if there are not enough, the columns
    with fewest NaN are used (their NaN count as the column mean in the score).
    strength = 0 gives MCAR; larger values = missingness more driven by observed data.
    """
    rng = np.random.default_rng(rng)
    X = _as_float(X)
    n, d = X.shape
    if d < 2:
        raise ValueError("MAR needs at least 2 feature columns.")
    obs_cells = ~np.isnan(X)
    n_obs = min(max(1, int(round(p_obs * d))), d - 1)
    candidates = np.where(obs_cells.all(axis=0))[0]  # columns with no natural NaN
    if len(candidates) < n_obs:  # complete with the columns that have fewest NaN
        rest = [j for j in np.argsort((~obs_cells).sum(axis=0), kind="stable")
                if j not in set(candidates)]
        candidates = np.concatenate([candidates, rest[:n_obs - len(candidates)]]).astype(int)
    perm = rng.permutation(candidates)
    obs = perm[:n_obs]
    others = np.array([j for j in range(d) if j not in set(candidates)], dtype=int)
    amp = np.concatenate([perm[n_obs:], others]).astype(int)
    rate = p * obs_cells.sum() / obs_cells[:, amp].sum()  # per-column rate to reach p overall
    if rate >= 1:
        raise ValueError(f"p={p} is impossible with p_obs={p_obs}: lower p_obs.")
    Z = _standardize(X[:, obs])
    W = rng.normal(size=(len(obs), len(amp)))
    S = _standardize(Z @ W) * strength
    probs = expit(S + _fit_intercepts(S, rate, obs_cells[:, amp]))
    M = np.zeros((n, d), dtype=bool)
    M[:, amp] = (rng.random((n, len(amp))) < probs) & obs_cells[:, amp]
    # drivers are never removed; this only acts if a row's drivers were already missing
    return _keep_one_per_row(M, obs_cells, rng)


def mnar_mask(X, p, strength=2.0, direction=None, nominal_cols=(), rng=None):
    """MNAR (self-masking): P(missing) depends on the value itself.

    Numeric / ordinal columns: logistic on the standardized value.
        direction: +1 = high values more likely to be missing, -1 = low values;
        None = random sign per column.
    Nominal columns (indices in `nominal_cols`, no natural order): each category gets a
        random propensity, so some categories are more likely to be missing.
    Fitted so that the overall missing rate is p.
    """
    rng = np.random.default_rng(rng)
    X = _as_float(X)
    d = X.shape[1]
    obs = ~np.isnan(X)
    sign = rng.choice([-1, 1], size=d) if direction is None else np.full(d, direction)
    S = _standardize(X) * sign
    for j in nominal_cols:
        cats, inv = np.unique(X[obs[:, j], j], return_inverse=True)
        scores = rng.normal(size=len(cats))
        col = np.full(X.shape[0], np.nan)
        col[obs[:, j]] = scores[inv]
        S[:, j] = _standardize(col[:, None])[:, 0]
    S = S * strength
    probs = expit(S + _fit_intercepts(S, p, obs))
    M = (rng.random(X.shape) < probs) & obs
    return _keep_one_per_row(M, obs, rng)


def ampute(X, mechanism, p, rng=None, **kwargs):
    mech = mechanism.upper()
    if mech == "MCAR":
        return mcar_mask(X, p, rng=rng)
    if mech == "MAR":
        return mar_mask(X, p, rng=rng, **kwargs)
    if mech == "MNAR":
        return mnar_mask(X, p, rng=rng, **kwargs)
    raise ValueError(f"unknown mechanism {mechanism}")


# ----------------------------------------------------------------------------- evaluation
def nrmse(X_true, X_imp, M):
    """RMSE on removed cells, divided by each feature's std -> comparable across features.
    Use for numeric and ordinal columns.
    Returns (mean over features, per-feature array; NaN for features with no removed cells)."""
    X_true, X_imp = _as_float(X_true), _as_float(X_imp)
    with np.errstate(invalid="ignore"):
        sd = np.nanstd(X_true, axis=0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    per = np.full(X_true.shape[1], np.nan)
    for j in range(X_true.shape[1]):
        m = M[:, j] & ~np.isnan(X_true[:, j])
        if m.any():
            per[j] = np.sqrt(np.mean((X_imp[m, j] - X_true[m, j]) ** 2)) / sd[j]
    mean = float(np.nanmean(per)) if np.isfinite(per).any() else float("nan")
    return mean, per


def error_rate(X_true, X_imp, M):
    """Fraction of removed cells imputed with the wrong value. Use for nominal columns
    (round the imputed values to valid categories first)."""
    X_true, X_imp = _as_float(X_true), _as_float(X_imp)
    per = np.full(X_true.shape[1], np.nan)
    for j in range(X_true.shape[1]):
        m = M[:, j] & ~np.isnan(X_true[:, j])
        if m.any():
            per[j] = float(np.mean(X_imp[m, j] != X_true[m, j]))
    return per
