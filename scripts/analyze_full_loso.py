"""LOSO extension of Table 3 on the original 27-condition primary family."""
import argparse
import csv
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from scripts.analyze_r4_loso import EVALUATIONS, SEEDS, _read_final, audit_data
from scripts.analyze_tier2_uncertainty import _arrays, _target, load_prediction_matrices, r2_diversity
from src.arr.metrics import evaluate_predictions, holm_correction
from src.arr.tier1 import (group_bootstrap_partial_spearman, group_risk_coverage_curve,
                          permutation_null_partial_spearman, risk_coverage_curve)
from src.arr.utils import write_json


def audit_training(base, loss, arm, seed, train_id, dev_id):
    independent = arm.startswith("independent")
    members = [base / f"member_{i}_seed{seed+i}" for i in range(5)] if independent else [base]
    configs = []
    for i, folder in enumerate(members):
        final = _read_final(folder/"_final.json")
        observed = tuple(final[k] for k in ("loss","arm","global_seed","training_seed","epochs_completed",
                                             "optimizer_updates","train_fingerprint","validation_fingerprint"))
        if observed != (loss,arm,seed,seed+i,50,1350,train_id,dev_id):
            raise ValueError(f"Incompatible source training: {folder}")
        if independent and final["member_id"] != i:
            raise ValueError(f"Incorrect member index: {folder}")
        configs.append(final["config_fingerprint"])
    if independent:
        ensemble = _read_final(base/"ensemble/_final.json")
        if (len(ensemble["epochs"]) != 50 or ensemble["member_seeds"] != list(range(seed,seed+5))
                or (ensemble["global_seed"],ensemble["loss"],ensemble["arm"]) != (seed,loss,arm)):
            raise ValueError(f"Incompatible ensemble: {base}")
    return configs


def measure(records, groups, probability, seed, settings):
    _, targets = _target(groups)
    arrays = _arrays(groups,probability,targets)
    consensus = probability.mean(axis=2).ravel()
    scored = [replace(r,score=float(p)) for r,p in zip(records,consensus,strict=True)]
    interval = group_bootstrap_partial_spearman(arrays,samples=settings["bootstrap_samples"],seed=seed)
    p = {}
    for scheme in ("between_groups","within_groups"):
        test = permutation_null_partial_spearman(arrays,permutations=settings["permutations_per_null"],seed=seed,scheme=scheme)
        p[scheme] = test["two_sided_p_value"]
    cand = risk_coverage_curve(arrays,seed=seed)
    group = group_risk_coverage_curve(groups,scored,arrays,seed=seed)
    quality = evaluate_predictions(groups,scored)["aggregate"]
    diversity = r2_diversity(arrays)
    rho = float(interval["estimate"])
    valid = math.isfinite(rho) and all(math.isfinite(v) for v in p.values())
    return dict(partial_rho=rho if math.isfinite(rho) else None,
                partial_rho_95ci=[v if math.isfinite(v) else None for v in (interval["low"],interval["high"])],
                between_p=p["between_groups"] if valid else None, within_p=p["within_groups"] if valid else None,
                c4_estimable=valid, candidate_aurc=cand["aurc_width"], candidate_aurc_gain=cand["normalised_aurc_gain"],
                group_aurc=group["aurc_width"], group_aurc_gain=group["normalised_aurc_gain"],
                candidate_curve=cand,group_curve=group,quality_consensus=quality,
                groups=len(groups),rankable_groups=quality["evaluated_query_count"],
                centred_participation_ratio=diversity["participation_ratio"],js_div_log_c=diversity["js_normalised"],
                mean_probability_width=diversity["probability_width"])


def cell(root, original, data, loss, arm, seed):
    settings = json.loads((root/"protocol.json").read_text())
    condition = f"{loss}/{arm}"
    reused = condition in settings["reused"]
    if seed not in settings["seeds"] or not (reused or condition in settings["new_conditions"]):
        raise ValueError("Cell outside the primary family")
    train, groups_by_eval = audit_data(data)
    sample_dev = json.loads((data.parent/"ds_critique_qidsplit_dev.jsonl").open().readline())
    independent = arm.startswith("independent")
    base = (original/f"seed{seed}"/("independent" if independent else "shared") if reused
            else root/"models"/loss/arm/f"seed{seed}")
    configs = audit_training(base,loss,arm,seed,train[0].data_fingerprint,sample_dev["data_fingerprint"])
    results = []
    for evaluation,groups in groups_by_eval.items():
        _, shared_dir, indep_dir, n = EVALUATIONS[evaluation]
        subdir = indep_dir if independent else shared_dir
        folder = base/subdir
        final = _read_final(folder/"_final.json")
        if (final["loss"],final["arm"],final["global_seed"],final["evaluation_fingerprint"],
            final["evaluation_groups"], final["evaluation_candidates"]) != (
            loss, arm, seed, groups[0].data_fingerprint, n, 3*n):
            raise ValueError(f"Incorrect scoring provenance: {folder}")
        if independent:
            if final["member_seeds"] != list(range(seed,seed+5)):
                raise ValueError(f"Incomplete scoring ensemble: {folder}")
            for i, fingerprint in enumerate(configs):
                one = _read_final(base/f"member_{i}_seed{seed+i}"/shared_dir/"_final.json")
                if (one["source_config_fingerprint"],one["evaluation_fingerprint"]) != (fingerprint,groups[0].data_fingerprint):
                    raise ValueError(f"Inconsistent member predictions for {folder}")
        elif final["source_config_fingerprint"] != configs[0]:
            raise ValueError(f"Scoring checkpoint differs: {folder}")
        path = folder / final["prediction_file"]
        records, _, probs = load_prediction_matrices(path,groups,groups[0].data_fingerprint,candidate_count=3)
        result = measure(records,groups,probs,seed,settings)
        result.update(condition=condition,seed=seed,evaluation=evaluation,origin="original" if reused else "extension",
                      prediction_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      prediction_path=str(path.relative_to(original if reused else root)),
                      evaluation_fingerprint=groups[0].data_fingerprint)
        results.append(result)
    write_json(root/"stats"/loss/arm/f"seed{seed}.json",dict(status="complete",train_config_fingerprints=configs,runs=results))


def aggregate(root):
    settings = json.loads((root/"protocol.json").read_text())
    conditions = sorted(settings["reused"]+settings["new_conditions"])
    rows = []
    for condition in conditions:
        for seed in SEEDS:
            pair = _read_final(root/"stats"/condition/f"seed{seed}.json")["runs"]
            if {(r["condition"],r["seed"],r["evaluation"]) for r in pair} != {
                (condition,seed,e) for e in EVALUATIONS} or len(pair)!=2:
                raise ValueError(f"Incompatible cell results: {condition}/{seed}")
            rows.extend(pair)
    summary = {}
    for evaluation in EVALUATIONS:
        by_condition = {c:[r for r in rows if r["condition"]==c and r["evaluation"]==evaluation] for c in conditions}
        max_p = {c:max(max(r["between_p"],r["within_p"]) if r["c4_estimable"] else 1.0 for r in values)
                 for c,values in by_condition.items()}
        holm = holm_correction(max_p)
        summary[evaluation] = {"conditions":{c:dict(intersection_union_p=max_p[c],holm_p=holm[c]["adjusted_p_value"],
                              passes_c4=bool(holm[c]["reject"] and all(r["c4_estimable"] and r["partial_rho"]>0 for r in values)),
                              seeds=list(SEEDS)) for c,values in by_condition.items()}}
    if len(conditions)!=27 or len(rows)!=162:
        raise ValueError("Incomplete primary LOSO family")
    write_json(root/"results.json",dict(status="complete",protocol="full-27-zero-gpt4-loso-v1",settings=settings,
              probability_readout="within-question float64 softmax of raw member logits, checked against saved probabilities",
              summary=summary,runs=rows))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("cell","original","aggregate"))
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--original",type=Path)
    parser.add_argument("--data",type=Path)
    parser.add_argument("--task",type=int)
    args = parser.parse_args()
    if args.action=="aggregate":
        aggregate(args.root)
    else:
        if args.original is None or args.data is None:
            parser.error("--original and --data are required for per-cell statistics")
        if args.action=="original":
            todo=[("listnet",a,s) for a in ("baseline","independent") for s in SEEDS]
        else:
            with (args.root/"cells.tsv").open() as handle:
                cells=list(csv.DictReader(handle,delimiter="\t"))
            if args.task is None or not 0<=args.task<len(cells):
                parser.error("--task is outside the frozen matrix")
            r=cells[args.task]
            todo=[(r["loss"],r["arm"],int(r["global_seed"]))]
        for loss,arm,seed in todo:
            cell(args.root,args.original,args.data,loss,arm,seed)
