"""E1: Human disagreement recovery on ChaosNLI via nested vote subsampling."""
import numpy as np
from scipy.stats import entropy, spearmanr
from .data import chaos_votes, split_indices
from .uncertainty import posterior


def _expand_and_permute_votes(counts, rng):
    """Expand categorical vote counts into a randomly permuted vote index array."""
    expanded = np.repeat(np.arange(len(counts), dtype=int), counts)
    return rng.permutation(expanded)


def _evaluate_item(item, perm_votes, budgets, prior, split):
    """Compute held-out predictive and uncertainty metrics across budgets for one item."""
    num_classes = len(item["counts"])
    total_votes = len(perm_votes)
    rows = []
    for n in budgets:
        if n < 0 or n >= total_votes:
            continue
        obs_counts = np.bincount(perm_votes[:n], minlength=num_classes)
        heldout_counts = np.bincount(perm_votes[n:], minlength=num_classes)
        heldout_probs = heldout_counts / heldout_counts.sum()
        pred_probs = (obs_counts + prior) / (obs_counts.sum() + prior * num_classes)
        rows.append({
            "qid": item["qid"],
            "group_key": item["group_key"],
            "split": split,
            "n": int(n),
            "n_total": int(total_votes),
            "prior": float(prior),
            "obs_counts": obs_counts.tolist(),
            "heldout_counts": heldout_counts.tolist(),
            "heldout_entropy": float(entropy(heldout_probs)),
            "log_loss": float(-np.sum(heldout_probs * np.log(pred_probs))),
            "brier": float(np.sum((pred_probs - heldout_probs) ** 2)),
            **posterior(obs_counts, prior=prior),
        })
    return rows


def _select_prior_on_dev(items, perms, dev_indices, budgets, prior_grid):
    """Select symmetric Dirichlet prior minimizing mean held-out log loss on dev."""
    best_prior = float(prior_grid[0])
    best_loss = float("inf")
    for candidate_prior in prior_grid:
        losses = []
        for idx in dev_indices:
            for row in _evaluate_item(items[idx], perms[idx], budgets, candidate_prior, "dev"):
                losses.append(row["log_loss"])
        mean_loss = float(np.mean(losses)) if losses else float("inf")
        if mean_loss < best_loss:
            best_loss = mean_loss
            best_prior = float(candidate_prior)
    return best_prior


def run(
    data_path,
    seed=42,
    budgets=(0, 4, 16, 32),
    prior=1.0,
    tune_prior=False,
    prior_grid=(0.1, 0.25, 0.5, 1.0, 2.0, 4.0),
):
    """Run ChaosNLI human disagreement recovery with group-disjoint splits."""
    items = list(chaos_votes(data_path))
    if not items:
        raise ValueError(f"No ChaosNLI items found in {data_path}")
    if not np.isfinite(prior) or prior <= 0:
        raise ValueError("Prior must be positive")

    splits = split_indices([item["group_key"] for item in items], seed=seed)
    split_lookup = {}
    for split_name, indices in splits.items():
        for idx in indices:
            split_lookup[int(idx)] = split_name

    rng = np.random.default_rng(seed)
    perms = [_expand_and_permute_votes(item["counts"], rng) for item in items]

    chosen_prior = float(prior)
    if tune_prior and len(splits["dev"]) > 0:
        chosen_prior = _select_prior_on_dev(items, perms, splits["dev"], budgets, prior_grid)

    rows = []
    for idx, item in enumerate(items):
        rows.extend(_evaluate_item(item, perms[idx], budgets, chosen_prior, split_lookup[idx]))
    return rows


def summarize(rows):
    """Aggregate E1 metrics by (split, budget)."""
    grouped = {}
    for row in rows:
        grouped.setdefault((row["split"], row["n"]), []).append(row)

    summary = []
    for (split, n), group_rows in sorted(grouped.items()):
        au = np.array([r["au"] for r in group_rows], dtype=float)
        heldout_ent = np.array([r["heldout_entropy"] for r in group_rows], dtype=float)
        if len(group_rows) >= 2 and np.ptp(au) > 1e-12 and np.ptp(heldout_ent) > 1e-12:
            spearman_au = float(spearmanr(au, heldout_ent).statistic)
        else:
            spearman_au = float("nan")
        summary.append({
            "split": split,
            "n": n,
            "count": len(group_rows),
            "prior": group_rows[0]["prior"],
            "log_loss": float(np.mean([r["log_loss"] for r in group_rows])),
            "brier": float(np.mean([r["brier"] for r in group_rows])),
            "heldout_entropy": float(np.mean(heldout_ent)),
            "total": float(np.mean([r["total"] for r in group_rows])),
            "au": float(np.mean(au)),
            "eu": float(np.mean([r["eu"] for r in group_rows])),
            "spearman_au_vs_heldout": spearman_au,
        })
    return summary


def run_e0(
    data_path,
    seed=42,
    budgets=(0, 4, 16, 32, 64),
    prior=1.0,
    low_quantile=0.25,
    high_quantile=0.75,
):
    """E0 on real ChaosNLI: contrast low- vs high-disagreement items from n=0."""
    items = list(chaos_votes(data_path))
    if not items:
        raise ValueError(f"No ChaosNLI items found in {data_path}")
    if not np.isfinite(prior) or prior <= 0:
        raise ValueError("Prior must be positive")

    full_entropies = np.array([
        float(entropy(np.asarray(it["counts"], dtype=float) / sum(it["counts"])))
        for it in items
    ])
    low_thresh = float(np.quantile(full_entropies, low_quantile))
    high_thresh = float(np.quantile(full_entropies, high_quantile))

    rng = np.random.default_rng(seed)
    rows = []
    for item, full_ent in zip(items, full_entropies):
        if full_ent <= low_thresh:
            stratum = "low_disagreement"
        elif full_ent >= high_thresh:
            stratum = "high_disagreement"
        else:
            continue
        perm_votes = _expand_and_permute_votes(item["counts"], rng)
        for row in _evaluate_item(item, perm_votes, budgets, prior, split=stratum):
            row["stratum"] = stratum
            row["full_entropy"] = float(full_ent)
            rows.append(row)
    return rows


def summarize_e0(rows):
    """Aggregate real-data E0 metrics by (stratum, budget)."""
    grouped = {}
    for row in rows:
        grouped.setdefault((row["stratum"], row["n"]), []).append(row)
    summary = []
    for (stratum, n), group_rows in sorted(grouped.items()):
        summary.append({
            "stratum": stratum,
            "n": n,
            "count": len(group_rows),
            "prior": group_rows[0]["prior"],
            "full_entropy": float(np.mean([r["full_entropy"] for r in group_rows])),
            "heldout_entropy": float(np.mean([r["heldout_entropy"] for r in group_rows])),
            "total": float(np.mean([r["total"] for r in group_rows])),
            "au": float(np.mean([r["au"] for r in group_rows])),
            "eu": float(np.mean([r["eu"] for r in group_rows])),
        })
    return summary
