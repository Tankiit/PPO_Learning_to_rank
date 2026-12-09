"""Check the raw-versus-quotient claim in §7.4 on the completed MSE LOSO ensembles."""
import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from scripts.analyze_r4_loso import SEEDS, audit_data
from scripts.analyze_tier2_uncertainty import _arrays, _target, load_prediction_matrices
from src.arr.tier1 import group_bootstrap_partial_spearman, risk_coverage_curve
from src.arr.utils import write_json


def compare(root, data):
    _, cohorts = audit_data(data)
    rows = []
    for seed in SEEDS:
        stats = json.loads((root / "stats/mse/independent" / f"seed{seed}.json").read_text())
        if stats["status"] != "complete" or {r["evaluation"] for r in stats["runs"]} != set(cohorts):
            raise ValueError(f"Incomplete MSE ensemble for {seed}")
        for saved in stats["runs"]:
            groups = cohorts[saved["evaluation"]]
            path = root / saved["prediction_path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != saved["prediction_sha256"]:
                raise ValueError(f"Different ensemble prediction file: {path}")
            _, raw, prob = load_prediction_matrices(path, groups, groups[0].data_fingerprint, candidate_count=3)
            targets, target_probs = _target(groups)
            quotient = _arrays(groups, prob, target_probs)
            pointwise = replace(quotient, width=np.ptp(raw, axis=2).ravel(),
                                absolute_error=np.abs(raw.mean(axis=2) - targets).ravel())
            result = dict(seed=seed, evaluation=saved["evaluation"], questions=len(groups),
                          candidates=quotient.width.size, prediction_sha256=saved["prediction_sha256"],
                          width_rank_correlation=float(spearmanr(pointwise.width, quotient.width).statistic))
            for name, arrays in (("pointwise", pointwise), ("quotient", quotient)):
                interval = group_bootstrap_partial_spearman(arrays, samples=3000, seed=seed)
                risk = risk_coverage_curve(arrays, seed=seed)
                result[name] = dict(partial_rho=interval["estimate"], ci95=[interval["low"], interval["high"]],
                                    normalised_candidate_aurc_gain=risk["normalised_aurc_gain"])
            np.testing.assert_allclose(
                [result["quotient"]["partial_rho"], result["quotient"]["normalised_candidate_aurc_gain"]],
                [saved["partial_rho"], saved["candidate_aurc_gain"]], rtol=0, atol=1e-12)
            rows.append(result)
    return dict(construction="mse/independent", scope="Post-hoc readout comparison for section 7.4",
                pointwise="Candidate range over five raw scores and absolute error of their mean against the crowd rating divided by five, the target used by masked_mse.",
                quotient="Range over five within-question member probabilities and absolute error of their mean against the within-question softmax of the same targets.",
                control="Both correlations partial out the same maximum within-question consensus probability.",
                intervals="3,000 whole-question bootstrap draws per seed. The two readouts use the same draws.",
                runs=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.root / "mse_pointwise_readout.json", compare(args.root, args.data))
