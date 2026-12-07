"""Tail-risk engine: Hill estimator, five rolling one-day VaR models and their backtests.

Conventions
-----------
* Returns are daily log returns; losses are L = -r (a positive number is a loss).
* VaR at level q is a positive loss threshold: a violation is a day with L > VaR.
* Every forecast for day t uses only data up to day t-1.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm

LEVELS = [0.95, 0.975, 0.99, 0.995, 0.999]
Z = {q: float(norm.ppf(q)) for q in LEVELS}
GAUSS_WINDOW = 500      # about two years
HIST_WINDOW = 500
EVT_WINDOW = 1000       # about four years: enough tail observations for Hill
EVT_K = 50              # top 5% of the EVT window
EWMA_LAMBDA = 0.94      # RiskMetrics
EWMA_SEED = 30          # days used to start the EWMA variance
WARMUP = EVT_WINDOW + EWMA_SEED  # every model is evaluated on the same days
METHODS = ["gaussian", "ewma_gaussian", "historical", "hill", "filtered_hill"]
METHOD_NAMES = {
    "gaussian": "Gaussian (500-day window)",
    "ewma_gaussian": "Gaussian with EWMA volatility (RiskMetrics)",
    "historical": "Historical simulation (500 days)",
    "hill": "Hill / EVT (1,000 days)",
    "filtered_hill": "Filtered Hill: EVT on EWMA-standardised losses",
}


# ---------------------------------------------------------------- Hill
def hill_curve(x, kmax: int | None = None) -> np.ndarray:
    """Hill estimates of the tail index alpha for k = 1..kmax from the largest values of x (x > 0 in the tail).

    H(k) = mean(log X_(1..k)) - log X_(k+1), with X sorted descending; alpha(k) = 1 / H(k).
    """
    s = np.sort(np.asarray(x, dtype=float))[::-1]
    n = len(s)
    kmax = n - 1 if kmax is None else min(kmax, n - 1)
    pos = int(np.sum(s > 0))
    kmax = min(kmax, pos - 1)
    lg = np.log(s[: kmax + 1])
    cs = np.cumsum(lg[:kmax])
    k = np.arange(1, kmax + 1)
    h = cs / k - lg[1: kmax + 1]
    return 1.0 / h


def hill(x, k: int) -> float:
    return float(hill_curve(x, k)[k - 1])


def hill_ci(alpha: float, k: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Asymptotic 95% interval: alpha_hat is approximately normal with standard error alpha / sqrt(k)."""
    se = alpha / math.sqrt(k)
    return alpha - z * se, alpha + z * se


def weissman_var(losses, k: int, q: float) -> float:
    """Tail quantile from the Hill fit: X_(k+1) * (k / (n (1 - q)))^(1 / alpha)."""
    s = np.sort(np.asarray(losses, dtype=float))[::-1]
    n = len(s)
    a = hill(s, k)
    return float(s[k] * (k / (n * (1.0 - q))) ** (1.0 / a))


# ---------------------------------------------------------------- volatility
def ewma_sigma(r, lam: float = EWMA_LAMBDA, seed_days: int = EWMA_SEED) -> np.ndarray:
    """sigma[t] is the forecast for day t from returns up to t-1 (zero mean). sigma[0..seed_days-1] are NaN."""
    r = np.asarray(r, dtype=float)
    n = len(r)
    sig = np.full(n, np.nan)
    v = float(np.mean(r[:seed_days] ** 2))
    for t in range(seed_days, n):
        if t > seed_days:
            v = lam * v + (1.0 - lam) * r[t - 1] ** 2
        sig[t] = math.sqrt(v)
    return sig


# ---------------------------------------------------------------- rolling VaR
def rolling_var(r, levels=LEVELS) -> dict:
    """One-day VaR forecasts (positive loss numbers) for t = WARMUP..n-1, per method and level."""
    r = np.asarray(r, dtype=float)
    L = -r
    n = len(r)
    T = np.arange(WARMUP, n)
    sig = ewma_sigma(r)
    zres = L / sig  # standardised losses (NaN during seed)
    out = {m: {q: np.empty(len(T)) for q in levels} for m in METHODS}
    for j, t in enumerate(T):
        w = r[t - GAUSS_WINDOW: t]
        mu, sd = w.mean(), w.std(ddof=1)
        hw = np.sort(L[t - HIST_WINDOW: t])[::-1]
        ew = np.sort(L[t - EVT_WINDOW: t])[::-1]
        zw = np.sort(zres[t - EVT_WINDOW: t])[::-1]
        a_e = 1.0 / (np.mean(np.log(ew[:EVT_K])) - math.log(ew[EVT_K]))
        a_z = 1.0 / (np.mean(np.log(zw[:EVT_K])) - math.log(zw[EVT_K]))
        for q in levels:
            out["gaussian"][q][j] = -mu + Z[q] * sd
            out["ewma_gaussian"][q][j] = Z[q] * sig[t]
            out["historical"][q][j] = hw[int(math.floor(HIST_WINDOW * (1 - q) + 1e-9))]
            out["hill"][q][j] = ew[EVT_K] * (EVT_K / (EVT_WINDOW * (1 - q))) ** (1 / a_e)
            out["filtered_hill"][q][j] = sig[t] * zw[EVT_K] * (EVT_K / (EVT_WINDOW * (1 - q))) ** (1 / a_z)
    return {"t": T, "loss": L[T], "var": out}


# ---------------------------------------------------------------- backtests
def chi2_1_sf(x: float) -> float:
    return math.erfc(math.sqrt(max(x, 0.0) / 2.0))


def _xlogy(x, y):
    return 0.0 if x == 0 else x * math.log(y)


def kupiec(n: int, x: int, p: float) -> tuple[float, float]:
    """Proportion-of-failures likelihood ratio and its chi-square(1) p-value."""
    ph = x / n
    lr = -2.0 * (_xlogy(n - x, 1 - p) + _xlogy(x, p) - _xlogy(n - x, 1 - ph) - _xlogy(x, ph))
    return lr, chi2_1_sf(lr)


def christoffersen(hits) -> tuple[float, float]:
    """Independence test: does a violation today make one tomorrow more likely? LR and chi-square(1) p-value."""
    h = np.asarray(hits, dtype=int)
    a, b = h[:-1], h[1:]
    n00 = int(np.sum((a == 0) & (b == 0))); n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0))); n11 = int(np.sum((a == 1) & (b == 1)))
    p01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    p11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    p = (n01 + n11) / (n00 + n01 + n10 + n11)
    l0 = _xlogy(n00 + n10, 1 - p) + _xlogy(n01 + n11, p)
    l1 = _xlogy(n00, 1 - p01) + _xlogy(n01, p01) + _xlogy(n10, 1 - p11) + _xlogy(n11, p11)
    lr = -2.0 * (l0 - l1)
    return lr, chi2_1_sf(lr)


def traffic_light(hits, window: int = 250) -> dict:
    """Basel zones on non-overlapping 250-day blocks at 99%: green 0-4, yellow 5-9, red 10+ violations."""
    h = np.asarray(hits, dtype=int)
    blocks = [int(h[i: i + window].sum()) for i in range(0, len(h) - window + 1, window)]
    return {"blocks": len(blocks), "green": sum(b <= 4 for b in blocks),
            "yellow": sum(5 <= b <= 9 for b in blocks), "red": sum(b >= 10 for b in blocks)}


def backtest(loss, var, q: float) -> dict:
    hits = (loss > var).astype(int)
    n, x = len(hits), int(hits.sum())
    lr_pof, p_pof = kupiec(n, x, 1 - q)
    lr_ind, p_ind = christoffersen(hits)
    return {"n": n, "violations": x, "expected": n * (1 - q), "ratio": x / (n * (1 - q)),
            "lr_pof": lr_pof, "p_pof": p_pof, "lr_ind": lr_ind, "p_ind": p_ind,
            "lr_cc": lr_pof + lr_ind, "p_cc": math.exp(-(lr_pof + lr_ind) / 2.0)}


# ---------------------------------------------------------------- descriptive
def sigma_events(r, ks=(3, 4, 5, 6, 7)) -> list[dict]:
    """Days with a loss beyond k standard deviations, observed against the Gaussian expectation."""
    r = np.asarray(r, dtype=float)
    z = (r - r.mean()) / r.std(ddof=1)
    n = len(r)
    return [{"k": k, "observed": int(np.sum(z < -k)), "gaussian_expected": float(n * norm.sf(k)),
             "gaussian_one_in_years": float(1.0 / (norm.sf(k) * 252))} for k in ks]


def rolling_hill_surface(loss, dates, window: int = 1000, step: int = 21, fracs=None) -> dict:
    """Hill alpha on a rolling window (rows: window end dates) for a grid of tail fractions (columns)."""
    fracs = np.round(np.arange(0.02, 0.1001, 0.005), 4) if fracs is None else np.asarray(fracs)
    ks = [max(5, int(round(f * window))) for f in fracs]
    loss = np.asarray(loss, dtype=float)
    ends, Zs = [], []
    for e in range(window, len(loss) + 1, step):
        c = hill_curve(loss[e - window: e], max(ks))
        Zs.append([float(c[k - 1]) for k in ks])
        ends.append(str(dates[e - 1])[:10])
    return {"fracs": [float(f) for f in fracs], "ks": ks, "dates": ends, "alpha": Zs, "window": window, "step": step}
