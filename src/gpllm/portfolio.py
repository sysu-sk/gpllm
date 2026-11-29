"""Shrinkage covariance and a constrained mean-variance solve.

Both routines are dependency-free (numpy only) so the repository runs on a
clean machine. The optimiser is a projected gradient with a simplex-and-box
projection; it is slower than a QP solver but easy to audit.
"""
from __future__ import annotations
import numpy as np


def ledoit_wolf(returns: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf shrinkage towards a scaled identity (Target D).

    ``returns`` is T x N. Returns the shrunk covariance matrix.
    """
    X = np.asarray(returns, dtype=float)
    T, N = X.shape
    X = X - X.mean(axis=0, keepdims=True)
    S = X.T @ X / T
    m = np.trace(S) / N
    F = m * np.eye(N)

    d2 = np.sum((S - F) ** 2) / N
    b2 = 0.0
    for t in range(T):
        xt = X[t][:, None]
        b2 += np.sum((xt @ xt.T - S) ** 2)
    b2 = b2 / (T ** 2) / N
    delta = 1.0 if d2 <= 0 else min(1.0, b2 / d2)
    return delta * F + (1.0 - delta) * S


def project_sum_box(v: np.ndarray, cap: float) -> np.ndarray:
    """Euclidean projection onto {w : sum w = 1, 0 <= w_i <= cap}."""
    n = len(v)
    if cap * n < 1.0:
        raise ValueError("cap too small for the number of assets")
    lo, hi = v.min() - 1.0, v.max() + 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        w = np.clip(v - mid, 0.0, cap)
        if w.sum() > 1.0:
            lo = mid
        else:
            hi = mid
    w = np.clip(v - 0.5 * (lo + hi), 0.0, cap)
    return w / w.sum()


def mvo(mu: np.ndarray, sigma: np.ndarray, gamma: float = 8.0, cap: float = 0.10,
        iters: int = 3000, step: float | None = None) -> np.ndarray:
    """Maximise mu'w - gamma/2 w' sigma w subject to the simplex and a cap."""
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    n = len(mu)
    if step is None:
        step = 1.0 / (gamma * np.linalg.eigvalsh(sigma).max() + 1e-9)
    w = np.full(n, 1.0 / n)
    for _ in range(iters):
        grad = mu - gamma * sigma @ w
        w_new = project_sum_box(w + step * grad, cap)
        if np.max(np.abs(w_new - w)) < 1e-10:
            w = w_new
            break
        w = w_new
    return w


def perf(returns: np.ndarray, w: np.ndarray, periods: int = 252) -> dict:
    r = returns @ w
    ann_ret = float(r.mean() * periods)
    ann_vol = float(r.std(ddof=1) * np.sqrt(periods))
    sharpe = ann_ret / ann_vol if ann_vol else float("nan")
    nav = np.cumprod(1.0 + r)
    dd = float(np.min(nav / np.maximum.accumulate(nav) - 1.0))
    return {"ann_ret": ann_ret, "ann_vol": ann_vol, "sharpe": sharpe, "max_dd": dd}
