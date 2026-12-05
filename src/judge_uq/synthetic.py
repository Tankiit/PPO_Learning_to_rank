"""Known second-order worlds with identical prior predictive distributions."""
import numpy as np
from scipy.stats import entropy
from .uncertainty import posterior


def run(seed=42, repetitions=256, budgets=(0, 4, 16, 64)):
    """Sample nested votes per world; report true AU and estimated components.

    Deterministic-world preference is drawn once per item, not once per vote.
    The symmetric Dirichlet estimator is intentionally misspecified at budget zero.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for world in ("ambiguous", "unknown_deterministic"):
        for item in range(repetitions):
            p = .5 if world == "ambiguous" else float(rng.integers(2))
            draws = rng.binomial(1, p, size=max(budgets))
            for n in budgets:
                k = int(draws[:n].sum())
                rows.append({"world": world, "item": item, "n": n,
                             "true_au": float(entropy([p, 1-p])),
                             **posterior([k, n-k])})
    return rows


def summarize(rows):
    """Aggregate E0 synthetic metrics by (world, budget)."""
    grouped = {}
    for row in rows:
        grouped.setdefault((row["world"], row["n"]), []).append(row)
    summary = []
    for (world, n), group_rows in sorted(grouped.items()):
        summary.append({
            "world": world,
            "n": n,
            "count": len(group_rows),
            "true_au": float(np.mean([r["true_au"] for r in group_rows])),
            "total": float(np.mean([r["total"] for r in group_rows])),
            "au": float(np.mean([r["au"] for r in group_rows])),
            "eu": float(np.mean([r["eu"] for r in group_rows])),
        })
    return summary
