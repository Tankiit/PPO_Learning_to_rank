"""Extend the documented published-split coverage without repaying historical seed cells."""
import argparse
import csv
import io
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from scripts.analyze_r4_loso import _read_final, _records
from scripts.paper_dose_dropout import TIER2, read
from scripts.paper_esnli import SHARED
from scripts.score_tier2_mc_dropout import digest
from src.arr.data import load_groups
from src.arr.metrics import evaluate_predictions
from src.arr.schema import validate_disjoint_splits
from src.arr.tier1 import js_divergence_to_consensus, participation_ratio_conventions, prepare_listwise_arrays
from src.arr.tier2_training import combine_independent_runs, train_tier2, verify_tier2_run
from src.arr.utils import stable_hash, write_json

TRAIN_PUB = Path("data/arr/ds_critique_external_test.jsonl")
DEV_PUB = Path("data/arr/ds_critique_external_dev.jsonl")
REPORT = Path("arr_report.md")


def prepare(root):
    dest = root/"inputs/published_plan.json"
    if dest.exists():
        raise FileExistsError("Published-split plan already frozen")
    # Section 8 documents a single baseline seed, 13 of 14 shared arms at 123,
    # and the five three-seed shared arms at 777. The independent family uses
    # non-overlapping member seeds within each global-seed replicate.
    lines = REPORT.read_text().split("## 8. Tier 2:",1)[1].split("## 9.",1)[0].splitlines()
    counts = {}
    for line in lines:
        if line.startswith(("| shared ", "| independent ")):
            cells = [f.strip() for f in line.strip("|").split("|")]
            if len(cells) == 5 and cells[-1].isdigit():
                counts[cells[0]] = int(cells[-1])
    cells, covered, tasks = [], [], []
    for loss in ("listnet","mse"):
        for arm in (*SHARED,"independent","independent_bootstrap"):
            independent = arm.startswith("independent")
            label = (f"independent {loss}" + (" bootstrap" if arm.endswith("bootstrap") else "")
                     if independent else f"shared {loss} {arm.replace('_',' ')}")
            n = counts.pop(label)
            if independent:
                seeds = [42,47,52,57]
                if n != (4 if loss == "listnet" else 1):
                    raise ValueError(f"Unexpected historical count for {label}")
            else:
                # The fourth shared seed is drawn from the existing independent cohort.
                seeds = [42,123,777,47]
                if n not in (1,2,3):
                    raise ValueError(f"Unexpected historical count for {label}")
            covered.append(dict(loss=loss,arm=arm,source="historical Modal report",seeds=seeds[:n]))
            for seed in seeds[n:]:
                row = dict(loss=loss,arm=arm,seed=seed)
                cells.append(row)
                for member in (range(5) if independent else (None,)):
                    tasks.append(dict(**row,member=member))
    if counts or len(tasks) != 54 or len(cells) != 30:
        raise ValueError("Historical coverage changed")
    train, dev = load_groups(TRAIN_PUB), load_groups(DEV_PUB)
    validate_disjoint_splits({"train":train,"validation":dev})
    train_qids = {g.metadata["qid"] for g in train}
    dev_qids = {g.metadata["qid"] for g in dev}
    if ((len(train_qids),len(dev_qids),sum(len(g.candidates)==1 for g in dev)) != (270,197,141)
        or train_qids & dev_qids or any(len(g.candidates)!=12 for g in train)):
        raise ValueError("Wrong published split")
    write_json(dest,dict(train_groups=270,dev_groups=197,non_singleton_groups=56,epochs=50,optimizer_steps=1700,
                         report_sha256=digest(REPORT),train_sha256=digest(TRAIN_PUB),dev_sha256=digest(DEV_PUB),
                         train_fingerprint=train[0].data_fingerprint,dev_fingerprint=dev[0].data_fingerprint,
                         historical=covered,cells=cells,tasks=tasks,
                         inference="Report fresh CRIL trajectories by seed. Historical Modal aggregates have separate provenance; no pooled four-seed CRIL C1/C3 claim.",
                         criteria=dict(c1_strict_lower_bound=1.5,c3_strict_lower_bound=-0.9,
                                       c2="continuous normalized JS; threshold undefined")))


def directory(root, row):
    return root/"published"/row["loss"]/row["arm"]/f"seed{row['seed']}"


def fit(root, index):
    plan = read(root/"inputs/published_plan.json")
    if digest(TRAIN_PUB) != plan["train_sha256"] or digest(DEV_PUB) != plan["dev_sha256"]:
        raise ValueError("Published split changed")
    row=plan["tasks"][index]
    loss, arm, seed, member = (row[k] for k in ("loss","arm","seed","member"))
    dest = directory(root,row)
    if member is None:
        source = TIER2/"shared_ablation_qid_50ep_seed42"/loss/arm
    else:
        stem = "independent_backbones" if loss == "listnet" else "independent_backbones_mse"
        source = TIER2/f"{stem}_qid_50ep_seed42/runs"/arm/f"member_{member}_seed{42+member}"
        dest = dest/f"member{member}"
    config = read(source/"resolved_config.json")
    if (stable_hash("arr-tier2-config-v1",config) != _read_final(source/"_final.json")["config_fingerprint"]
        or (config["arm"],config["loss"],config["member_id"],config["epochs"]) != (arm,loss,member,50)):
        raise ValueError(f"Incompatible training template {source}")
    config.update(global_seed=seed,train_data=str(TRAIN_PUB),validation_data=str(DEV_PUB))
    final = train_tier2(config,dest)
    if (final["train_fingerprint"],final["validation_fingerprint"],final["optimizer_updates"]) != (
        plan["train_fingerprint"],plan["dev_fingerprint"],1700):
        raise ValueError(f"Wrong training provenance {dest}")
    verify_tier2_run(dest)


def aggregate(root):
    plan = read(root/"inputs/published_plan.json")
    all_groups = load_groups(DEV_PUB)
    groups = [g for g in all_groups if len(g.candidates)>1]
    keep = {g.group_id for g in groups}
    if len(keep)!=56 or digest(DEV_PUB)!=plan["dev_sha256"]:
        raise ValueError("Wrong published evaluation population")
    rows = []
    trajectories = []
    for cell in plan["cells"]:
        base = directory(root,cell)
        independent = cell["arm"].startswith("independent")
        fits = [base/f"member{i}" for i in range(5)] if independent else [base]
        for i, fit in enumerate(fits):
            manifest = _read_final(fit/"_final.json")
            if (manifest["epochs_completed"],manifest["optimizer_updates"],manifest["train_fingerprint"],
                manifest["validation_fingerprint"],manifest["global_seed"],manifest["training_seed"],
                manifest["arm"],manifest["loss"]) != (50,1700,plan["train_fingerprint"],plan["dev_fingerprint"],
                cell["seed"],cell["seed"]+i,cell["arm"],cell["loss"]):
                raise ValueError(f"Incompatible source {fit}")
        if independent:
            base = base/"ensemble"
            combine_independent_runs(fits,base)
        series = []
        for epoch in range(1,51):
            path = base/f"validation_predictions_epoch_{epoch-1}.jsonl"
            records = [r for r in _records(path,all_groups) if r.group_id in keep]
            arrays = prepare_listwise_arrays(groups,records)
            if arrays.member_count!=5:
                raise ValueError(f"Wrong number of heads: {path}")
            prs = participation_ratio_conventions(arrays.member_probabilities-arrays.target_probabilities[:,None])
            series.append(dict(epoch=epoch,centred_pr=prs["disagreement_participation_ratio"],
                               js_over_log_c=js_divergence_to_consensus(arrays)["js_divergence_normalised_non_singleton"],
                               mean_probability_width=float(np.mean(arrays.width)),sha256=digest(path)))
        ndcg = evaluate_predictions(groups,records)["aggregate"]
        rho=float(spearmanr(range(1,51),[r["mean_probability_width"] for r in series]).statistic)
        if not np.isfinite(rho):
            raise ValueError(f"Undefined C3 at {base}")
        rows.append(dict(**cell,cohort="CRIL published split",ndcg_at_5=ndcg["tie_aware_ndcg_at_5"],
                         rankable_groups=ndcg["rankable_query_count"],random_ndcg=ndcg["random_ndcg_at_5"],
                         centred_pr_epoch50=series[-1]["centred_pr"],js_epoch50=series[-1]["js_over_log_c"],
                         c1_all_epochs=all(r["centred_pr"]>1.5 for r in series),c3_spearman=rho,c3_pass=rho>-.9))
        trajectories.append(dict(**cell,epochs=series))
    table=io.StringIO()
    writer=csv.DictWriter(table,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    (root/"published/by_seed.csv").write_text(table.getvalue())
    write_json(root/"published/results.json",dict(status="complete",interpretation=plan["inference"],
               historical_report_sha256=plan["report_sha256"],historical_coverage=plan["historical"],
               cril_seeds=rows,cril_trajectories=trajectories))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","published","published-results"))
    parser.add_argument("root",type=Path)
    parser.add_argument("index",type=int,nargs="?",default=0)
    args=parser.parse_args()
    root=args.root.resolve()
    if args.stage=="prepare":
        prepare(root)
    elif args.stage=="published":
        fit(root,args.index)
    else:
        aggregate(root)
