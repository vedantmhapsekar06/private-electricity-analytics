"""Privacy mechanisms, written from their definitions (NumPy/SciPy only).

Unit of protection everywhere: ONE HOME FOR ONE DAY (its 24 hourly readings).
Homes are arrays shaped (..., homes, 24) in kWh.
"""
import numpy as np
from scipy.stats import norm

# Chosen on data before the test year (first try was 4 and 6). A real deployment would set them from
# public tariff statistics; choosing them from private data is not covered by the DP guarantee.
HOUR_CAP = 3.0    # kWh in one hour; larger readings are clipped (used by local DP)
DAY_NORM = 10.0   # cap on the L2 norm of a home's 24 readings (used by central DP)
DELTA = 1e-5


# ---------- Module 2: central differential privacy ----------
def gaussian_sigma(eps, sensitivity, delta=DELTA):
    """Smallest sigma giving (eps, delta)-DP (analytic Gaussian mechanism, Balle & Wang 2018)."""
    def leaked(sigma):
        a, b = sensitivity / (2 * sigma), eps * sigma / sensitivity
        return norm.cdf(a - b) - np.exp(eps + norm.logcdf(-a - b))
    lo, hi = 1e-6 * sensitivity, sensitivity
    while leaked(hi) > delta:
        hi *= 2
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if leaked(mid) > delta else (lo, mid)
    return hi


def clip_day(x, cap=DAY_NORM):
    """Scale a home's day down if its L2 norm exceeds the cap. Bounds one home's influence."""
    size = np.linalg.norm(x, axis=-1, keepdims=True)
    return x * np.minimum(1, cap / np.maximum(size, 1e-12))


def dp_totals(x, eps, rng):
    """Area total per hour with (eps, DELTA)-DP per home-day (add/remove one home)."""
    total = clip_day(x).sum(axis=-2)
    return total + rng.normal(0, gaussian_sigma(eps, DAY_NORM), total.shape)


# ---------- Module 3: local differential privacy ----------
def randomized_response(bit, eps, rng):
    """Report the true yes/no with probability e^eps/(e^eps+1), otherwise the opposite."""
    keep = rng.random(np.shape(bit)) < np.exp(eps) / (np.exp(eps) + 1)
    return np.where(keep, bit, 1 - np.asarray(bit))


def rr_estimate_rate(reports, eps, axis=None):
    """Unbiased estimate of the true share of 1s."""
    p = np.exp(eps) / (np.exp(eps) + 1)
    return (np.mean(reports, axis=axis) - (1 - p)) / (2 * p - 1)


def piecewise(v, eps, rng):
    """Piecewise Mechanism (Wang et al. 2019) for v in [-1, 1]. Unbiased, output in [-C, C]."""
    v = np.asarray(v, float)
    e = np.exp(eps / 2)
    c = (e + 1) / (e - 1)
    left = (c + 1) / 2 * v - (c - 1) / 2
    near = left + rng.random(v.shape) * (c - 1)
    far = -c + rng.random(v.shape) * (c + 1)            # uniform on everything outside [left, left+c-1]
    far = np.where(far < left, far, far + c - 1)
    return np.where(rng.random(v.shape) < e / (e + 1), near, far)


def ldp_reports(x, eps, rng, cap=HOUR_CAP):
    """Each home randomises its own day before sending it: eps-LDP per home-day.

    Splitting eps over 24 hours is very noisy, so (as in Wang et al.) each home reports only
    k random hours, each with eps/k, scaled by 24/k. Unsent hours are 0. Units are [-1, 1].
    """
    d = x.shape[-1]
    k = int(max(1, min(d, np.floor(eps / 2.5))))
    sent = rng.random(x.shape).argsort(axis=-1) < k
    v = np.clip(x, 0, cap) / cap * 2 - 1
    return np.where(sent, piecewise(v, eps / k, rng) * d / k, 0.0)


def ldp_totals(x, eps, rng, cap=HOUR_CAP):
    """Area total per hour, estimated by a server that only ever saw randomised reports."""
    n = x.shape[-2]
    return (ldp_reports(x, eps, rng, cap).sum(axis=-2) + n) * cap / 2


# ---------- Secure aggregation: removes the trusted server from Module 2 ----------
def masked_uploads(x_day, eps, seed=0):
    """What each home uploads for one day: reading + its share of DP noise + cancelling masks.

    Homes i<j share a random mask; i adds it, j subtracts it. Single uploads look uniformly
    random mod 2^32, the sum is exact. Simulation: no key exchange, no dropout handling.
    """
    n, d = x_day.shape
    rng = np.random.default_rng(seed)
    share = rng.normal(0, gaussian_sigma(eps, DAY_NORM) / np.sqrt(n), (n, d))
    wh = np.rint((clip_day(x_day) + share) * 1000).astype(np.int64)
    out = wh.copy()
    for i in range(n):
        masks = rng.integers(0, 2**32, (n - i - 1, d))
        out[i] += masks.sum(axis=0)
        out[i + 1:] -= masks
    return out % 2**32, wh


def unmask_total(uploads):
    """Server side: add everything mod 2^32, read as a signed number of Wh, return kWh."""
    s = uploads.sum(axis=0) % 2**32
    return np.where(s >= 2**31, s - 2**32, s) / 1000


# ---------- Module 4: privacy-preserving publishing ----------
def k_anonymous_profiles(profiles, k):
    """Microaggregation (MDAV): groups of at least k similar homes, each replaced by its mean.

    Returns (published profiles, group id per home).
    """
    left = np.arange(len(profiles))
    group = np.empty(len(profiles), int)
    g = 0
    while len(left) >= 2 * k:
        p = profiles[left]
        far = np.argmax(((p - p.mean(0)) ** 2).sum(1))
        near = np.argsort(((p - p[far]) ** 2).sum(1))[:k]
        group[left[near]] = g
        left = np.delete(left, near)
        g += 1
    group[left] = g
    means = np.array([profiles[group == i].mean(0) for i in range(g + 1)])
    return means[group], group


# ---------- Module 5: compressive privacy ----------
def _between(x, y):
    m = x.mean(0)
    return sum((y == c).sum() * np.outer(x[y == c].mean(0) - m, x[y == c].mean(0) - m)
               for c in np.unique(y))


def compressive_projection(x, utility, private, k, weight=1.0, ridge=1e-2):
    """Directions that separate the utility classes but not the private classes.

    Generalised eigenproblem  S_utility w = lambda (S_total + weight * n * S_private_normalised) w.
    weight=0 is ordinary discriminant analysis; larger weights suppress the private label.
    """
    from scipy.linalg import eigh
    total = np.cov(x.T, bias=True) * len(x)
    total += ridge * np.trace(total) / len(total) * np.eye(len(total))
    _, vec = eigh(_between(x, utility), total + weight * _between(x, private))
    return vec[:, ::-1][:, :k]
