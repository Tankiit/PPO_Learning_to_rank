"""Freeze the 25 missing zero-GPT-4-exposure conditions and their exact inputs."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

from scripts.analyze_r4_loso import EVALUATIONS, audit_data
from scripts.analyze_tier2_uncertainty import LOSSES, MAIN_INDEPENDENT_ARMS, MAIN_SHARED_ARMS, SEEDS


def freeze(path, content):
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f"Existing frozen file differs: {path}")
        return
    with path.open("x") as handle:
        handle.write(content)


def prepare(share, table, output):
    data = share / "data/arr/r4_exposure"
    train, tests = audit_data(data)
    rows = json.loads(table.read_text())["rows"]
    conditions = {f"{loss}/{arm}" for loss in LOSSES for arm in (*MAIN_SHARED_ARMS, *MAIN_INDEPENDENT_ARMS)}
    if len(rows) != 27 or {r["condition"] for r in rows} != conditions:
        raise ValueError("Primary configurations differ from the QID paper table")
    reused = {r["condition"] for r in rows if r["c4_loso"] != "not_run"}
    if reused != {"listnet/baseline", "listnet/independent"}:
        raise ValueError(f"Unexpected already measured conditions: {reused}")
    ordered = sorted(conditions - reused, key=lambda c: (c != "mse/independent", c))
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter="\t", lineterminator="\n")
    writer.writerow(["loss", "arm", "global_seed"])
    fits = 0
    for condition in ordered:
        loss, arm = condition.split("/")
        for seed in SEEDS:
            writer.writerow([loss, arm, seed])
            fits += 5 if arm in MAIN_INDEPENDENT_ARMS else 1
    if fits != 135:
        raise ValueError(f"Unexpected model count: {fits}")
    files = [Path("configs/arr/tier2_pythia.yaml"), Path("data/arr/ds_critique_qidsplit_dev.jsonl"),
             Path("data/arr/r4_exposure/train_qid100_exposure000.jsonl"),
             *(Path("data/arr/r4_exposure") / spec[0] for spec in EVALUATIONS.values())]
    digests = {str(f): hashlib.sha256((share / f if f.parts[0] == "data" else f).read_bytes()).hexdigest()
               for f in files}
    protocol = dict(reused=sorted(reused), new_conditions=ordered, seeds=list(SEEDS),
                    new_training_runs=fits, new_configuration_seed_cells=75, new_ensemble_assemblies=15,
                    holdout_source="gpt-4-0613", train_groups=len(train), train_candidates_per_group=9,
                    eval_qids={k:len(v) for k,v in tests.items()}, eval_candidates_per_group=3,
                    bootstrap_samples=3000, permutations_per_null=2000,
                    primary="source_only", secondary="qid_and_source",
                    correction="maximum two-sided permutation p across both nulls and all three seeds; Holm over 27 conditions per evaluation, positive controlled rho at every seed",
                    inputs_sha256=digests)
    output.mkdir(parents=True, exist_ok=True)
    freeze(output / "cells.tsv", buf.getvalue())
    freeze(output / "SHA256SUMS", "".join(f"{digest}  {name}\n" for name,digest in digests.items()))
    freeze(output / "protocol.json", json.dumps(protocol, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("share", "table", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.share, args.table, args.output)
