"""Verify and aggregate the full-list dose response and the 50-epoch MC trajectory."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scipy.stats import spearmanr

from scripts.analyze_perturbations import statistics, verdict
from scripts.analyze_r4_loso import _read_final, _records
from scripts.paper_dose_dropout import ANCHORS, DEV, FRACTIONS, PREVIOUS, SEEDS, cell, original, read
from scripts.score_tier2_mc_dropout import digest
from src.arr.data import load_groups
from src.arr.utils import write_json


def dose_results(root):
    plan = read(root / "inputs/plan.json")
    if digest(DEV) != plan["dev_sha256"]:
        raise ValueError("Held-out list changed")
    groups = load_groups(DEV)
    rows = []
    checks = {}
    levels = [v / 100 for v in (*FRACTIONS, 100)]
    for arm in ("shared", "independent"):
        for frac in (*FRACTIONS, 100):
            for seed in SEEDS:
                base = cell(root, frac, seed)
                if frac == 100:
                    run = original(seed, None if arm == "shared" else "ensemble")
                else:
                    run = base / ("shared" if arm == "shared" else "ensemble")
                    source = [run] if arm == "shared" else [base / f"member{i}" for i in range(5)]
                    for i, member in enumerate(source):
                        fit = _read_final(member / "_final.json")
                        if (fit["global_seed"], fit["training_seed"], fit["loss"], fit["train_groups"],
                            fit["epochs_completed"], fit["train_fingerprint"], fit["arm"]) != (
                            seed, seed+i, "listnet", plan["subsets"][str(frac)]["groups"], 50,
                            plan["subsets"][str(frac)]["fingerprint"],
                            "baseline" if arm == "shared" else "independent"):
                            raise ValueError(f"Wrong dose run at {member}")
                manifest = _read_final(run / "_final.json")
                if (manifest["global_seed"], manifest["validation_fingerprint"]) != (seed, groups[0].data_fingerprint):
                    raise ValueError(f"Wrong evaluation at {run}")
                path = run / manifest["final_prediction_file"]
                sha = digest(path)
                if frac == 100 and sha != plan["reused_full"][arm][str(seed)]:
                    raise ValueError(f"Original 100% reference changed: {path}")
                records = _records(path, groups)
                if any(len(r.metadata["raw_head_scores"]) != 5 for r in records):
                    raise ValueError(f"Incomplete ensemble in {path}")
                rows.append(dict(arm=arm, fraction=frac/100, seed=seed, prediction=str(path),
                                 sha256=sha, **statistics(groups, records)))
        predictions = dict(plan["historical_dose_rule"]["predictions"])
        if arm == "shared":
            predictions.update(plan["historical_dose_rule"]["shared_listnet_prediction"])
        checks[arm] = {}
        for metric, direction in predictions.items():
            values = [float(np.mean([r[metric] for r in rows if r["arm"] == arm and r["fraction"] == level]))
                      for level in levels]
            checks[arm][metric] = verdict(levels, values, direction)
    write_json(root / "dose12/results.json", dict(status="complete", frozen_plan_sha256=digest(root/"inputs/plan.json"),
                                                  seeds=list(SEEDS), rows=rows, checks=checks))


def dropout_results(root):
    groups = load_groups(DEV)
    ids = [[c.candidate_id for c in g.candidates] for g in groups]
    results = []
    for seed in SEEDS:
        output = root / "dropout" / f"seed{seed}"
        if _read_final(output/"replay_check.json")["exact_logit_epochs"] != 50:
            raise ValueError(f"Missing replay validation {seed}")
        values = []
        for epoch in range(1, 51):
            base = PREVIOUS / f"mc/qid/seed{seed}" if epoch in ANCHORS else output / "mc"
            folder = base / f"epoch{epoch:02d}"
            manifest = _read_final(folder / "manifest.json")
            path = folder / "draws.npz"
            if (manifest["training_seed"], manifest["epoch"], manifest["evaluation_fingerprint"],
                manifest["draws_sha256"]) != (seed, epoch, groups[0].data_fingerprint, digest(path)):
                raise ValueError(f"Incompatible draws at {folder}")
            with np.load(path, allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["group_ids"], [g.group_id for g in groups])
                np.testing.assert_array_equal(archive["candidate_ids"], ids)
                raw = archive["raw_logits"]
            if raw.shape != (54, 12, 8, 5) or not np.isfinite(raw).all():
                raise ValueError(f"Invalid MC draws at {folder}")
            probs = softmax(raw.astype(np.float64), axis=1).reshape(54, 12, 40)
            values.append(float(np.ptp(probs, axis=2).mean()))
        rho = float(spearmanr(range(1, 51), values).statistic)
        if not np.isfinite(rho):
            raise ValueError(f"Undefined C3 at seed {seed}")
        results.append(dict(seed=seed, mean_widths=values, c3_spearman=rho, c3_pass=rho > -0.9))
    write_json(root / "dropout/results.json", dict(status="complete", threshold_strict=-0.9,
                                                   epochs=list(range(1, 51)), rows=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dose-results", "dropout-results"))
    parser.add_argument("root", type=Path)
    parser.add_argument("index", type=int, nargs="?", default=0)
    args = parser.parse_args()
    (dose_results if args.stage == "dose-results" else dropout_results)(args.root.resolve())
