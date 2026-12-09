"""Prepare identical noisy targets for all members and analyse the fixed QID holdout."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from scripts.analyze_perturbations import RELATIVE_THRESHOLD, statistics, verdict
from scripts.analyze_r4_loso import _read_final, _records
from scripts.analyze_tier2_uncertainty import discover_runs
from scripts.build_perturbations import add_target_noise, pair_flip_rate
from src.arr.data import load_groups
from src.arr.tier1 import prepare_listwise_arrays
from src.arr.utils import fingerprint_records, read_jsonl, write_json, write_jsonl


PROTOCOL = Path("configs/arr/perturbation.yaml")
TRAIN_CONFIG = Path("configs/arr/tier2_pythia.yaml")
SEEDS = (42, 123, 777)
ARMS = {"shared": "listnet/baseline", "independent": "listnet/independent"}
NOISE_SEED = 20260903  # Same RNG sequence at each sigma, as in build_perturbations.
TARGET_SPACE = "human_crowd_mean_divided_by_5_plus_shared_clipped_gaussian_noise"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cell_name(sigma):
    return "sigma" + str(sigma).replace(".", "p")


def prepare(data, output):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    train = data / "ds_critique_qidsplit_train.jsonl"
    dev = data / "ds_critique_qidsplit_dev.jsonl"
    base, holdout = (list(read_jsonl(p)) for p in (train, dev))
    qids = [{g["metadata"]["qid"] for g in rows} for rows in (base, holdout)]
    if (len(base), len(holdout), len(qids[0]), len(qids[1])) != (216, 54, 216, 54) or qids[0] & qids[1]:
        raise ValueError("Invalid training/evaluation QIDs")
    candidates = [c for g in base for c in g["candidates"]]
    if any(len(g["candidates"]) != 12 for g in base + holdout) or any(
        c["score_provenance"] != "DS_Critique_Bank.explanation_annotations.human_crowd_mean"
        or not 0 <= c["score"] <= 1 for c in candidates
    ):
        raise ValueError("Expected 12 human-rated candidates per question")
    protocol = yaml.safe_load(PROTOCOL.read_text())
    settings = protocol["aleatoric"]
    manifest = {
        "protocol_sha256": sha(PROTOCOL), "train_config_sha256": sha(TRAIN_CONFIG),
        "clean_train_sha256": sha(train), "validation_sha256": sha(dev),
        "train_qids": len(base), "validation_qids": len(holdout), "qid_overlap": 0,
        "seeds": list(SEEDS), "noise_seed": NOISE_SEED, "historical_threshold": RELATIVE_THRESHOLD,
        "predictions": settings["predictions"], "paired_entropy": settings["paired_entropy"],
        "cells": {},
    }
    before = np.array([c["score"] for c in candidates])
    for sigma in settings["target_noise_sigma"]:
        if sigma == 0:
            continue
        rows = add_target_noise(base, sigma, NOISE_SEED)
        for g, clean_group in zip(rows, base):
            for c, clean in zip(g["candidates"], clean_group["candidates"]):
                c["metadata"]["clean_score"] = clean["score"]
                c["metadata"]["clean_score_provenance"] = clean["score_provenance"]
                c["score_provenance"] = TARGET_SPACE
        fingerprint = fingerprint_records(rows)
        for g in rows:
            g["data_fingerprint"] = fingerprint
        path = output / (cell_name(sigma) + "_train.jsonl")
        write_jsonl(path, rows)
        after = np.array([c["score"] for g in rows for c in g["candidates"]])
        flips = pair_flip_rate(base, rows)
        manifest["cells"][cell_name(sigma)] = {
            "sigma": sigma, "file": path.name, "sha256": sha(path), "fingerprint": fingerprint,
            "pair_flip_rate_including_new_ties": flips,
            "above_advisory": bool(flips > settings["preconditions"]["max_advisory_pair_flip_rate"]),
            "target_mean_shift": float((after - before).mean()),
            "training_candidates": len(after),
        }
    config = yaml.safe_load(TRAIN_CONFIG.read_text())
    config["data"]["target_space"] = TARGET_SPACE
    (output / "training.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    manifest["noise_training_config_sha256"] = sha(output / "training.yaml")
    write_json(output / "manifest.json", manifest)


def measure(groups, path):
    records = _records(path, groups)
    arrays = prepare_listwise_arrays(groups, records)
    if arrays.member_count != 5 or not np.isfinite(arrays.member_probabilities).all():
        raise ValueError(f"Expected five finite member predictions in {path}")
    values = statistics(groups, records)
    # Entropy is repeated across candidates in each QID by prepare_listwise_arrays.
    starts = np.cumsum(arrays.group_sizes) - arrays.group_sizes
    per_qid = arrays.entropy[starts] / np.log(arrays.group_sizes)
    np.testing.assert_allclose(per_qid.mean(), values["consensus_entropy"], atol=1e-12)
    return values, per_qid


def analyse(args):
    meta = json.loads((args.inputs / "manifest.json").read_text())
    if sha(PROTOCOL) != meta["protocol_sha256"] or sha(args.dev) != meta["validation_sha256"]:
        raise ValueError("Frozen analysis protocol or validation split differs")
    groups = load_groups(args.dev)
    runs = discover_runs(args.tier2)
    clean = {(r.condition, r.seed): r for r in runs if r.condition in ARMS.values()}
    audit = _read_final(args.tier2 / "uncertainty_analysis/input_audit.json")
    seeds = meta["seeds"]
    result = {"stage": "clean_baselines" if args.clean_only else "complete", "arms": {},
              "input_manifest_sha256": sha(args.inputs / "manifest.json"),
              "qid_order": [g.metadata["qid"] for g in groups], "seeds": seeds}
    pairs = meta["paired_entropy"]
    rng = np.random.default_rng(pairs["bootstrap_seed"])
    boot = rng.integers(len(groups), size=(pairs["bootstrap_samples"], len(groups)))
    for arm, condition in ARMS.items():
        by_level, base_entropy, contrasts = {}, {}, {}
        levels = [0.0] if args.clean_only else [0.0, *pairs["contrasts_against_zero_sigma"]]
        for sigma in levels:
            rows, deltas = [], []
            for seed in seeds:
                if sigma == 0:
                    run = clean[condition, seed]
                    path = run.prediction_dir / run.final["final_prediction_file"]
                    if sha(path) != audit["final_prediction_sha256_by_run"][run.name]:
                        raise ValueError(f"Clean prediction hash differs for {path}")
                else:
                    info = meta["cells"][cell_name(sigma)]
                    parent = args.models / cell_name(sigma) / f"seed{seed}" / arm
                    model_dirs = [parent] if arm == "shared" else [
                        parent / f"member_{i}_seed{seed+i}" for i in range(5)]
                    for i, folder in enumerate(model_dirs):
                        final = _read_final(folder / "_final.json")
                        if (final["train_fingerprint"], final["validation_fingerprint"],
                            final["epochs_completed"], final["global_seed"], final["loss"],
                            final["training_seed"], final["target_space"], final["arm"]) != (
                            info["fingerprint"], groups[0].data_fingerprint, 50, seed, "listnet",
                            seed+i, TARGET_SPACE, "baseline" if arm == "shared" else "independent"):
                            raise ValueError(f"Incompatible model {folder}")
                    ensemble = parent if arm == "shared" else parent / "ensemble"
                    final = _read_final(ensemble / "_final.json")
                    if final["global_seed"] != seed or final["validation_fingerprint"] != groups[0].data_fingerprint:
                        raise ValueError(f"Incompatible ensemble {ensemble}")
                    path = ensemble / final["final_prediction_file"]
                values, entropy = measure(groups, path)
                rows.append(dict(seed=seed, prediction_sha256=sha(path), **values))
                if sigma == 0:
                    base_entropy[seed] = entropy
                else:
                    deltas.append(entropy - base_entropy[seed])
            by_level[str(sigma)] = rows
            if deltas:
                paired = np.array(deltas).mean(axis=0)
                contrasts[str(sigma)] = {
                    "mean_difference": float(paired.mean()), "per_seed": np.mean(deltas, axis=1).tolist(),
                    "ci95_qid": np.quantile(paired[boot].mean(axis=1), [.025, .975]).tolist(),
                    "difference_per_qid": paired.tolist(),
                }
        historical = {}
        if not args.clean_only:
            for metric, direction in meta["predictions"].items():
                means = [float(np.mean([r[metric] for r in by_level[str(s)]])) for s in levels]
                historical[metric] = verdict(levels, means, direction)
        result["arms"][arm] = {"levels": by_level, "paired_entropy": contrasts,
                               "historical_verdicts": historical}
    write_json(args.output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    prep = subs.add_parser("prepare")
    prep.add_argument("--data", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    ana = subs.add_parser("analyse")
    ana.add_argument("--dev", type=Path, required=True)
    ana.add_argument("--inputs", type=Path, required=True)
    ana.add_argument("--tier2", type=Path, required=True)
    ana.add_argument("--models", type=Path)
    ana.add_argument("--clean-only", action="store_true")
    ana.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.data, args.output)
    elif not args.clean_only and args.models is None:
        parser.error("--models is required for the noise contrasts")
    else:
        analyse(args)


if __name__ == "__main__":
    main()
