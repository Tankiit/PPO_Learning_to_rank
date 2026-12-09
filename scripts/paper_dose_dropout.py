"""Fit the two pre-specified full-list doses and replay the missing MC epochs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from scripts.analyze_r4_loso import _read_final, _records
from scripts.build_perturbations import nested_subset
from scripts.score_tier2_mc_dropout import digest, draw
from src.arr.data import load_groups
from src.arr.tier2_training import combine_independent_runs, train_tier2, verify_tier2_run
from src.arr.utils import fingerprint_records, read_jsonl, stable_hash, write_json, write_jsonl

SEEDS = (42, 123, 777)
FRACTIONS = (25, 50)
ANCHORS = (1, 10, 25, 50)
TRAIN = Path("data/arr/ds_critique_qidsplit_train.jsonl")
DEV = Path("data/arr/ds_critique_qidsplit_dev.jsonl")
TIER2 = Path("runs/tier2_pythia")
PREVIOUS = Path("runs/paper_completion_20261208")


def original(seed, member=None):
    if member is None:
        return TIER2 / f"shared_ablation_qid_50ep_seed{seed}/listnet/baseline"
    base = TIER2 / f"independent_backbones_qid_50ep_seed{seed}/runs/independent"
    return base / ("ensemble" if member == "ensemble" else f"member_{member}_seed{seed+member}")


def cell(root, fraction, seed):
    return root / "dose12" / f"frac{fraction}" / f"seed{seed}"


def read(path):
    return json.loads(path.read_text())


def prepare(root):
    inputs = root / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    if (inputs / "plan.json").exists():
        raise FileExistsError("Inputs already frozen")
    base, dev = list(read_jsonl(TRAIN)), list(read_jsonl(DEV))
    qids = lambda rows: {r["metadata"]["qid"] for r in rows}
    if (len(qids(base)), len(qids(dev))) != (216, 54) or qids(base) & qids(dev):
        raise ValueError("QID split mismatch")
    if any(len(g["candidates"]) != 12 for g in base + dev):
        raise ValueError("The pure dose must keep all twelve candidates")
    baseline = read(PREVIOUS / "noise/clean_baselines.json")
    protocol = yaml.safe_load(Path("configs/arr/perturbation.yaml").read_text())
    if protocol["epistemic"]["train_qid_fraction"] != [0.25, 0.5, 1.0]:
        raise ValueError("Dose levels disagree with frozen protocol")
    plan = dict(train_sha256=digest(TRAIN), dev_sha256=digest(DEV), seeds=list(SEEDS),
                candidates_per_group=12, full_train_groups=216, validation_groups=54,
                salt="arr-coverage-v1", epochs=50, members=5, fits=36, reused_full={},
                historical_dose_rule=protocol["epistemic"], relative_threshold=0.20,
                dropout=dict(draws_per_head=8, reused_epochs=list(ANCHORS),
                             total_epochs=50, c3_strict_lower_bound=-0.9),
                subsets={})
    last = set()
    for frac in FRACTIONS:
        rows = nested_subset(base, frac / 100, plan["salt"])
        ids = qids(rows)
        if not last <= ids <= qids(base) or len(ids) != 216 * frac // 100:
            raise ValueError("Training subsets are not nested")
        # Candidate identities, scores and order stay as in the original groups.
        fp = fingerprint_records([{k: v for k, v in g.items() if k != "data_fingerprint"} for g in rows])
        path = inputs / f"frac{frac}.jsonl"
        write_jsonl(path, [dict(g, data_fingerprint=fp) for g in rows])
        plan["subsets"][str(frac)] = dict(groups=len(rows), sha256=digest(path),
                                          fingerprint=fp, qids=sorted(ids))
        last = ids
    for arm in ("shared", "independent"):
        plan["reused_full"][arm] = {str(r["seed"]): r["prediction_sha256"]
                                    for r in baseline["arms"][arm]["levels"]["0.0"]}
    write_json(inputs / "plan.json", plan)


def source_config(seed, member):
    path = original(seed, member)
    config = read(path / "resolved_config.json")
    final = _read_final(path / "_final.json")
    if (final["config_fingerprint"] != stable_hash("arr-tier2-config-v1", config)
        or (config["global_seed"], config["member_id"], config["loss"], config["arm"],
            config["epochs"], config["checkpoint_epochs"]) !=
        (seed, member, "listnet", "baseline" if member is None else "independent", 50, list(ANCHORS))):
        raise ValueError(f"Unexpected reference configuration {path}")
    return config


def fit_dose(root, index):
    frac, seed = FRACTIONS[index // 18], SEEDS[(index // 6) % 3]
    member = index % 6 - 1
    config = source_config(seed, None if member < 0 else member)
    subset = root / "inputs" / f"frac{frac}.jsonl"
    plan = read(root / "inputs/plan.json")
    if digest(subset) != plan["subsets"][str(frac)]["sha256"] or digest(DEV) != plan["dev_sha256"]:
        raise ValueError("Dose inputs differ from the frozen files")
    config["train_data"] = str(subset)
    base = cell(root, frac, seed)
    output = base / ("shared" if member < 0 else f"member{member}")
    final = train_tier2(config, output)
    if final["train_fingerprint"] != plan["subsets"][str(frac)]["fingerprint"]:
        raise ValueError(f"Wrong training fingerprint in {output}")
    verify_tier2_run(output)


def combine_dose(root, index):
    base = cell(root, FRACTIONS[index // 3], SEEDS[index % 3])
    combine_independent_runs([base / f"member{i}" for i in range(5)], base / "ensemble")


def replay(root, index):
    seed = SEEDS[index]
    reference = original(seed)
    config = source_config(seed, None)
    plan = read(root / "inputs/plan.json")
    if digest(TRAIN) != plan["train_sha256"] or digest(DEV) != plan["dev_sha256"]:
        raise ValueError("Reference training/evaluation split changed")
    output = root / "dropout" / f"seed{seed}"
    # Only the checkpoint retention policy changes. The seed/order/optimizer stay identical.
    config["checkpoint_epochs"] = list(range(1, 51))
    train_tier2(config, output / "model")
    verify_tier2_run(output / "model")
    groups = load_groups(DEV)
    for epoch in range(1, 51):
        name = f"validation_predictions_epoch_{epoch-1}.jsonl"
        expected = reference / name
        replayed = output / "model" / name
        logits = lambda file: np.array([r.metadata["raw_head_scores"] for r in _records(file, groups)])
        np.testing.assert_array_equal(logits(expected), logits(replayed),
                                      err_msg=f"Replayed logits differ from original at epoch {epoch}")
        checkpoint = output / "model/checkpoints" / f"epoch_{epoch:04d}/model.safetensors"
        if epoch in ANCHORS:
            previous = PREVIOUS / f"mc/qid/seed{seed}/epoch{epoch:02d}"
            saved = _read_final(previous / "manifest.json")
            if digest(previous / "draws.npz") != saved["draws_sha256"] or digest(expected) != saved["reference_sha256"]:
                raise ValueError(f"Archived anchor mismatch at {previous}")
            continue
        dest = output / "mc" / f"epoch{epoch:02d}"
        if (dest / "manifest.json").exists():
            saved = _read_final(dest / "manifest.json")
            if (digest(dest / "draws.npz"), digest(checkpoint), digest(expected)) != (
                saved["draws_sha256"], saved["checkpoint_sha256"], saved["reference_sha256"]):
                raise ValueError(f"Existing MC files differ at {dest}")
        else:
            draw(checkpoint, config, groups, expected, dest, "qid", epoch)
    write_json(output / "replay_check.json", dict(status="complete", seed=seed, exact_logit_epochs=50,
                                                  original_draw_epochs=list(ANCHORS), new_draw_epochs=46))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "dose", "combine", "replay"))
    parser.add_argument("root", type=Path)
    parser.add_argument("index", type=int, nargs="?", default=0)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.stage == "prepare":
        prepare(root)
    else:
        {"dose": fit_dose, "combine": combine_dose, "replay": replay}[args.stage](root, args.index)
