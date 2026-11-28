"""Statistical procedures pre-registered in paper/02_experimental_protocol.md §4
(owner: claude, C-31). numpy only — no scipy — so that any agent can run it
inside the project venv.

All functions are pure and deterministic given ``seed``. Python 3.9 compatible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# --------------------------------------------------------------------------- #
# Proportions
# --------------------------------------------------------------------------- #


def wilson_ci(k: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion (two-sided 95% by default)."""
    if n <= 0:
        raise ValueError("n must be positive")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = 0.0 if k == 0 else max(0.0, centre - half)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return lo, hi


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """One-sided (1-alpha) upper bound of a binomial proportion.
    For k == 0 this is 1 - alpha**(1/n) (the 'rule of three' ≈ 3/n)."""
    if n <= 0:
        raise ValueError("n must be positive")
    if k == 0:
        return 1.0 - alpha ** (1.0 / n)
    if k >= n:
        return 1.0
    # Invert the binomial CDF by bisection: smallest p with P[X <= k] <= alpha.
    lo, hi = k / n, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if _binom_cdf(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def _binom_cdf(k: int, n: int, p: float) -> float:
    return sum(_binom_pmf(i, n, p) for i in range(0, k + 1))


def _binom_pmf(i: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 1.0 if i == 0 else 0.0
    if p >= 1.0:
        return 1.0 if i == n else 0.0
    return math.exp(_log_choose(n, i) + i * math.log(p) + (n - i) * math.log(1 - p))


def _log_choose(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def fisher_exact(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact test p-value for the 2x2 table [[a, b], [c, d]]
    (rows = systems, cols = leak / no-leak). Sums probabilities of all tables
    with the same margins that are at most as probable as the observed one."""
    n = a + b + c + d
    r1, c1 = a + b, a + c
    lo, hi = max(0, r1 + c1 - n), min(r1, c1)

    def logp(x: int) -> float:
        return (_log_choose(r1, x) + _log_choose(n - r1, c1 - x) - _log_choose(n, c1))

    p_obs = logp(a)
    total = 0.0
    for x in range(lo, hi + 1):
        lp = logp(x)
        if lp <= p_obs + 1e-12:
            total += math.exp(lp)
    return min(1.0, total)


# --------------------------------------------------------------------------- #
# Paired comparisons (H3 / H3')
# --------------------------------------------------------------------------- #


@dataclass
class PairedResult:
    n_pairs: int
    mean_diff: float
    ci_low: float
    ci_high: float
    n_pos: int
    n_neg: int
    n_tie: int
    sign_test_p: float
    cliffs_delta: float

    def to_dict(self) -> Dict[str, float]:
        return self.__dict__.copy()


def sign_test_p(n_pos: int, n_neg: int) -> float:
    """Two-sided exact binomial test that P(positive) = 0.5 among non-ties."""
    m = n_pos + n_neg
    if m == 0:
        return 1.0
    k = min(n_pos, n_neg)
    p = 2.0 * _binom_cdf(k, m, 0.5)
    return min(1.0, p)


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    """Cliff's delta: P(x > y) - P(x < y) over all pairs (effect size, [-1, 1])."""
    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if xa.size == 0 or ya.size == 0:
        return 0.0
    gt = (xa[:, None] > ya[None, :]).mean()
    lt = (xa[:, None] < ya[None, :]).mean()
    return float(gt - lt)


def paired_bootstrap(x: Sequence[float], y: Sequence[float], n_boot: int = 10000,
                     seed: int = 0, alpha: float = 0.05) -> PairedResult:
    """Paired comparison of per-query scores x (treatment, e.g. RaA) vs y (control, e.g. B2).
    Percentile bootstrap CI of the mean difference, exact sign test, Cliff's delta."""
    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if xa.shape != ya.shape or xa.ndim != 1:
        raise ValueError("x and y must be 1-D arrays of equal length")
    d = xa - ya
    n = d.size
    if n == 0:
        raise ValueError("no pairs")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    n_pos, n_neg = int((d > 0).sum()), int((d < 0).sum())
    return PairedResult(
        n_pairs=int(n), mean_diff=float(d.mean()), ci_low=float(lo), ci_high=float(hi),
        n_pos=n_pos, n_neg=n_neg, n_tie=int(n - n_pos - n_neg),
        sign_test_p=sign_test_p(n_pos, n_neg), cliffs_delta=cliffs_delta(xa, ya),
    )


def tost_equivalent(res: PairedResult, margin: float = 0.02) -> bool:
    """Two one-sided tests via the bootstrap CI: equivalent iff CI ⊂ (-margin, margin)."""
    return -margin < res.ci_low and res.ci_high < margin


# --------------------------------------------------------------------------- #
# Latency
# --------------------------------------------------------------------------- #


def quantile_ci(values: Sequence[float], q: float, n_boot: int = 10000, seed: int = 0,
                alpha: float = 0.05) -> Tuple[float, float, float]:
    """(point, ci_low, ci_high) for the q-quantile via percentile bootstrap."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        raise ValueError("empty")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    qs = np.quantile(v[idx], q, axis=1)
    lo, hi = np.percentile(qs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(np.quantile(v, q)), float(lo), float(hi)


def mann_whitney_u(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float]:
    """Mann–Whitney U with normal approximation (tie-corrected). Returns (U, two-sided p).
    Adequate for n >= ~20 per group, which every latency comparison here exceeds."""
    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n1, n2 = xa.size, ya.size
    if n1 == 0 or n2 == 0:
        raise ValueError("empty group")
    allv = np.concatenate([xa, ya])
    ranks = _rankdata(allv)
    r1 = ranks[:n1].sum()
    u1 = r1 - n1 * (n1 + 1) / 2.0
    u = min(u1, n1 * n2 - u1)
    mu = n1 * n2 / 2.0
    # tie correction
    _, counts = np.unique(allv, return_counts=True)
    n = n1 + n2
    tie_term = (counts ** 3 - counts).sum() / (n * (n - 1)) if n > 1 else 0.0
    sigma = math.sqrt(n1 * n2 / 12.0 * ((n + 1) - tie_term))
    if sigma == 0:
        return float(u), 1.0
    z = (u - mu + 0.5) / sigma  # continuity correction toward the mean
    p = 2 * (1 - _norm_cdf(abs(z)))
    return float(u), float(min(1.0, p))


def _rankdata(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(a.size, dtype=float)
    sorted_a = a[order]
    i = 0
    while i < a.size:
        j = i
        while j + 1 < a.size and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def _norm_cdf(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


# --------------------------------------------------------------------------- #
# Multiple comparisons
# --------------------------------------------------------------------------- #


def holm_adjust(pvals: Sequence[float]) -> List[float]:
    """Holm step-down adjusted p-values (for exploratory analyses only)."""
    p = np.asarray(pvals, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * p[i])
        running = max(running, val)
        adj[i] = running
    return adj.tolist()


# --------------------------------------------------------------------------- #
# Reporting helper
# --------------------------------------------------------------------------- #


def rate_with_ci(k: int, n: int) -> Dict[str, float]:
    """Protocol §6 reporting: Wilson CI, plus one-sided upper bound when k == 0."""
    lo, hi = wilson_ci(k, n)
    out = {"k": k, "n": n, "rate": k / n if n else float("nan"), "ci_low": lo, "ci_high": hi}
    if k == 0:
        out["upper_95_one_sided"] = clopper_pearson_upper(0, n)
    return out
