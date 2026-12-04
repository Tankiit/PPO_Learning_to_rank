"""Categorical uncertainty in nats. Model-dependent, not identified EU."""
import numpy as np
from scipy.special import digamma
from scipy.stats import entropy


def decompose_dirichlet(alpha):
    """Posterior predictive entropy, expected categorical entropy, and MI."""
    a = np.asarray(alpha, dtype=float)
    if a.ndim != 1 or a.size < 2 or not np.isfinite(a).all() or (a <= 0).any():
        raise ValueError("Expected finite positive concentration vector")
    p = a / a.sum()
    total = float(entropy(p))
    au = float(digamma(a.sum() + 1) - p @ digamma(a + 1))
    return {"total": total, "au": au, "eu": max(0., total - au)}


def posterior(counts, prior=1.0):
    """Conjugate baseline for exchangeable categorical human votes."""
    c = np.asarray(counts, dtype=float)
    if c.ndim != 1 or c.size < 2 or not np.isfinite(c).all() or (c < 0).any() or (c != np.floor(c)).any():
        raise ValueError("Expected nonnegative integer vote counts")
    if not np.isfinite(prior) or prior <= 0:
        raise ValueError("Prior must be positive")
    return decompose_dirichlet(c + prior)


def ensemble_disagreement(probabilities):
    """Between-member MI proxy; not necessarily epistemic uncertainty."""
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 2 or min(p.shape) < 1 or p.shape[1] < 2 or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=1), 1):
        raise ValueError("Expected member x category probability matrix")
    total = float(entropy(p.mean(axis=0)))
    within = float(entropy(p, axis=1).mean())
    return {"total": total, "within": within, "between": max(0., total - within)}
