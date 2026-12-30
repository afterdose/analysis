"""Partial correlations and dispersion inference for the three linkage designs."""

import numpy as np
from scipy import stats


def partial_correlation(x, y, controls, clusters, weights=None):
    """FWL in whitened coordinates, with model and one-way CR1 slope tests."""
    n = len(x)
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (n,) or not np.all(np.isfinite(w) & (w > 0)):
        raise ValueError("Weights must be finite and positive")
    sw = np.sqrt(w)[:, None]
    z = np.asarray(controls) * sw
    pair = np.column_stack((x, y)) * sw
    if not (np.isfinite(z).all() and np.isfinite(pair).all()):
        raise ValueError("Controls and outcomes must be finite")
    coef, _, rank, _ = np.linalg.lstsq(z, pair, rcond=None)
    u, v = (pair - z @ coef).T
    df = n - int(rank) - 1
    groups, ix = np.unique(clusters, return_inverse=True)
    g = len(groups)
    tol = (np.finfo(float).eps * max(z.shape)) ** 2
    if (df <= 0 or g < 2 or u @ u <= tol * (pair[:, 0] @ pair[:, 0])
            or v @ v <= tol * (pair[:, 1] @ pair[:, 1])):
        raise ValueError("Insufficient independent variation or clusters")
    r = float(np.clip((u @ v) / np.sqrt((u @ u) * (v @ v)), -1, 1))
    t = abs(r) * np.sqrt(df / (1 - r*r)) if abs(r) < 1 else np.inf
    beta = (u @ v) / (u @ u)
    scores = np.bincount(ix, weights=u * (v - beta * u))
    se = np.linalg.norm(scores) * np.sqrt(g / (g - 1) * (n - 1) / df) / (u @ u)
    return dict(r=r, p=float(2 * stats.t.sf(t, df)), df=df, rank=int(rank),
                beta=float(beta), n_clusters=g, cluster_se=float(se),
                cluster_p=float(2 * stats.t.sf(abs(beta) / se, g - 1)) if se else float(beta == 0))


def poisson_dispersion(expected, observed_stat, draws=99999, seed=20261230):
    """Upper tail of Pearson's statistic under independent fixed Poisson means."""
    rng = np.random.default_rng(seed)
    means = np.asarray(expected, dtype=float)
    hits = 0
    for start in range(0, draws, 1000):
        sims = rng.poisson(means, size=(min(1000, draws - start), len(means)))
        stat = ((sims - means)**2 / means).sum(axis=1)
        hits += np.count_nonzero(stat >= observed_stat - 1e-10)
    return (hits + 1) / (draws + 1)


def conditional_dispersion(sizes, totals, expected, observed_stat, draws=99999, seed=20261230):
    """Permute case labels within manufacturers. The last column pools untested lots."""
    rng = np.random.default_rng(seed)
    means = np.asarray(expected, dtype=float)
    sizes = np.asarray(sizes, dtype=int)
    hits = 0
    for start in range(0, draws, 1000):
        n = min(1000, draws - start)
        counts = np.zeros((n, len(means)), dtype=int)
        for row, total in zip(sizes, totals, strict=True):
            if total and row[:-1].any():
                counts += rng.multivariate_hypergeometric(row, int(total), size=n)[:, :-1]
        stat = ((counts - means)**2 / means).sum(axis=1)
        hits += np.count_nonzero(stat >= observed_stat - 1e-10)
    return (hits + 1) / (draws + 1)
