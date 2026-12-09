"""Re-evaluate the twelve Table 5 constructions on the reconstructed provenance sample."""
from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np
from scipy.special import expit

from scripts.analyze_r4_loso import _read_final, _records
from scripts.diagnose_reversal import gold_exclusion
from scripts.paper_dose_dropout import DEV, SEEDS, TIER2, TRAIN, original, read, source_config
from scripts.score_tier2_mc_dropout import digest, draw
from src.arr.data import _as_rows, _esnli_candidates, _find_cached_esnli, _stratified_hash_sample, load_groups
from src.arr.tier2_score import combine_scored_members, score_checkpoint
from src.arr.utils import fingerprint_records, read_jsonl, stable_hash, write_json, write_jsonl

SHARED = ("baseline", "bootstrap", "features", "bootstrap_features", "lambda_0p01", "lambda_0p1", "lambda_1")
ARMS = [("listnet", a) for a in SHARED] + [(loss, a) for loss in ("listnet", "mse")
                                             for a in ("independent", "independent_bootstrap")]
TIERS = ("gold", "good", "fair", "poor", "nonsense")


def prepare(root):
    from datasets import Dataset
    inputs = root / "inputs"
    if (inputs / "esnli_plan.json").exists():
        raise FileExistsError("Provenance inputs already frozen")
    cache = _find_cached_esnli()
    if not cache:
        raise FileNotFoundError("The official e-SNLI test Arrow file is required")
    source = cache["test"]
    selected = _stratified_hash_sample(_as_rows(Dataset.from_file(str(source))), 1000)
    fp = fingerprint_records([dict(source_hash=r["_source_hash"], label=int(r["label"]), split="test")
                              for r in selected])
    complete = {g["group_id"]:g for g in read_jsonl("data/arr/esnli_test.jsonl")}
    groups = []
    for r in selected:
        gid = stable_hash("arr-esnli-v1", "test", r["_source_hash"], r["_source_index"], length=24)
        group = complete[gid]
        if [c.to_dict() for c in _esnli_candidates(r, gid)] != group["candidates"]:
            raise ValueError(f"Original candidate text or score differs in {gid}")
        groups.append(dict(group, data_fingerprint=fp))
    summaries = {}
    for tier, expected_score, expected_length in zip(TIERS, (.8532, .6794, .4998, .2973, .1541),
                                                     (68.6, 211.8, 66.0, 89.8, 82.0)):
        candidates = [c for g in groups for c in g["candidates"] if c["metadata"]["quality_tier"] == tier]
        score = float(np.mean([c["score"] for c in candidates]))
        length = float(np.mean([len(c["text"]) for c in candidates]))
        if (len(candidates), round(score, 4), round(length, 1)) != (1000, expected_score, expected_length):
            raise ValueError(f"Historical reference diagnostics differ for {tier}")
        summaries[tier] = dict(mean_reference_score=score, mean_characters=length)
    path = inputs / "esnli1000.jsonl"
    write_jsonl(path, groups)
    write_json(inputs / "esnli_plan.json", dict(
        sample="stratified_hash_sample on original official test, 1000 questions, 5 candidates each",
        source_arrow_sha256=digest(source), source_full_test_sha256=digest(Path("data/arr/esnli_test.jsonl")),
        sample_sha256=digest(path), evaluation_fingerprint=fp, tier_checks=summaries,
        group_ids=[g["group_id"] for g in groups], train_sha256=digest(TRAIN),
        train_fingerprint=load_groups(TRAIN)[0].data_fingerprint, train_groups=216,
        training_cohort="existing Tier 2 QID Pythia-70M at epoch 50; separate from historical Modal Table 5",
        seeds=list(SEEDS), constructions=ARMS+[("listnet","mc8")], epochs=50,
        readout="stored ranking score; centred independent ListNet, native MSE, mean of 40 sigmoid scores for MC",
        metrics="per-question Spearman with and without human candidate, tie-inclusive gold-last frequency",
        seed_summary="mean and range of three individual seed metrics", purpose="provenance case study"))


def score(root, index):
    loss, arm = ARMS[index // 3]
    seed = SEEDS[index % 3]
    data = root / "inputs/esnli1000.jsonl"
    plan = read(root / "inputs/esnli_plan.json")
    if digest(data) != plan["sample_sha256"]:
        raise ValueError("Frozen e-SNLI sample differs")
    base = root / "esnli_qid" / loss / arm / f"seed{seed}"
    def run_one(model, output, member):
        source = _read_final(model / "_final.json")
        if (source["global_seed"], source["member_id"], source["loss"], source["arm"], source["train_groups"],
            source["train_fingerprint"], source["epochs_completed"]) != (
            seed, member, loss, arm, 216, plan["train_fingerprint"], 50):
            raise ValueError(f"Incompatible source for Table 5: {model}")
        final = score_checkpoint(model, data, output)
        if final["evaluation_candidates"] != 5000 or final["evaluation_fingerprint"] != plan["evaluation_fingerprint"]:
            raise ValueError(f"Scoring did not cover the expected sample: {output}")
        return dict(checkpoint=str(model/"last/model.safetensors"), sha256=digest(model/"last/model.safetensors"),
                    source_config_fingerprint=source["config_fingerprint"])
    if arm in SHARED:
        model = TIER2 / f"shared_ablation_qid_50ep_seed{seed}" / loss / arm
        models = [run_one(model, base / "scored", None)]
    else:
        stem = "independent_backbones" if loss == "listnet" else "independent_backbones_mse"
        ensemble = TIER2 / f"{stem}_qid_50ep_seed{seed}/runs" / arm
        paths = [base / f"member{i}" for i in range(5)]
        models = [run_one(ensemble/f"member_{i}_seed{seed+i}", paths[i], i) for i in range(5)]
        combine_scored_members(paths, data, base / "scored")
    write_json(base/"sources.json", dict(models=models, scores_sha256=digest(base/"scored/predictions.jsonl")))
    if (loss, arm) == ("listnet","baseline"):
        config = source_config(seed, None)
        groups = load_groups(data)
        draw(original(seed)/"last/model.safetensors", config, groups, base/"scored/predictions.jsonl",
             root/"esnli_qid/listnet/mc8"/f"seed{seed}", "esnli_provenance", 50)


def aggregate(root):
    data = root/"inputs/esnli1000.jsonl"
    plan = read(root/"inputs/esnli_plan.json")
    if digest(data) != plan["sample_sha256"]:
        raise ValueError("Frozen e-SNLI sample differs")
    groups = load_groups(data)
    raw_groups = {g["group_id"]:g for g in read_jsonl(data)}
    gids = [g.group_id for g in groups]
    cids = [[c.candidate_id for c in g.candidates] for g in groups]
    rows, summary = [], []
    for loss, arm in plan["constructions"]:
        per_seed = []
        for seed in SEEDS:
            base = root/"esnli_qid"/loss/arm/f"seed{seed}"
            if arm == "mc8":
                manifest = _read_final(base/"manifest.json")
                path = base/"draws.npz"
                if (manifest["draws_sha256"], manifest["evaluation_fingerprint"], manifest["training_seed"],
                    manifest["epoch"]) != (digest(path), plan["evaluation_fingerprint"], seed, 50):
                    raise ValueError(f"Incompatible stochastic output: {base}")
                with np.load(path,allow_pickle=False) as archive:
                    np.testing.assert_array_equal(archive["group_ids"], gids)
                    np.testing.assert_array_equal(archive["candidate_ids"], cids)
                    raw = archive["raw_logits"]
                if raw.shape != (1000,5,8,5) or not np.isfinite(raw).all():
                    raise ValueError("Incomplete MC predictions")
                values = expit(raw.astype(np.float64)).mean(axis=(2,3))
                predictions = {(g,c):float(v) for g,ids,vs in zip(gids,cids,values)
                               for c,v in zip(ids,vs)}
            else:
                path = base/"scored/predictions.jsonl"
                if digest(path) != read(base/"sources.json")["scores_sha256"]:
                    raise ValueError(f"Score digest differs: {path}")
                predictions = {(r.group_id,r.candidate_id):float(r.score) for r in _records(path,groups)}
            result = gold_exclusion(raw_groups, predictions)
            metrics = {k:result[k] for k in ("spearman_all_candidates","spearman_excluding_gold","gold_ranked_last_fraction")}
            if result["n_groups"] != 1000:
                raise ValueError("Incomplete provenance sample")
            per_seed.append(metrics)
            rows.append(dict(loss=loss,arm=arm,seed=seed,groups=1000,sha256=digest(path),**metrics))
        summary.append(dict(loss=loss,arm=arm,n_seeds=3,**{k:dict(mean=float(np.mean([r[k] for r in per_seed])),
                            minimum=min(r[k] for r in per_seed),maximum=max(r[k] for r in per_seed))
                            for k in per_seed[0]}))
    table = io.StringIO()
    writer = csv.DictWriter(table, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    output = root/"esnli_qid"
    (output/"table5_by_seed.csv").write_text(table.getvalue())
    write_json(output/"results.json", dict(status="complete",training_cohort=plan["training_cohort"],
                                           sample_sha256=digest(data),per_seed=rows,summary=summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare","esnli","esnli-results"))
    parser.add_argument("root", type=Path)
    parser.add_argument("index", type=int,nargs="?",default=0)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.stage == "prepare":
        prepare(root)
    elif args.stage == "esnli":
        score(root,args.index)
    else:
        aggregate(root)
