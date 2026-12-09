"""Re-score the March RoBERTa MultiNLI loss-comparison checkpoints for Appendix F."""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from torch.utils.data import DataLoader

from src.arr.utils import stable_hash, write_json


LOSSES = ("listnet", "ranknet", "mse")
SEEDS = (42, 123, 456, 789, 1024)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def archived_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def decompose(pred, target):
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if pred.shape != target.shape or not np.isfinite(pred).all():
        raise ValueError("Invalid grouped predictions")
    pred_sd, target_sd = pred.std(axis=1), target.std(axis=1)
    if np.any(target_sd <= 0):
        raise ValueError("Undefined within-question target scale")
    total = pred.var()
    within = np.mean(pred_sd ** 2)
    between = pred.mean(axis=1).var()
    np.testing.assert_allclose(total, within + between, rtol=1e-12, atol=1e-24)
    return dict(pooled_ratio=float(pred.std()/target.std()),
                within_ratio=float(np.sqrt(within / np.mean(target_sd**2))),
                macro_ratio=float(np.mean(pred_sd / target_sd)),
                ratio_mean_sds=float(pred_sd.mean() / target_sd.mean()),
                pred_total_variance=float(total), pred_between_variance=float(between),
                pred_within_variance=float(within),
                between_share=float(between/total) if total>0 else None)


def manuscript(rows, output):
    lines = [
        r"\paragraph{Archived RoBERTa loss comparison.} We re-evaluated the March 2026 "
        r"RoBERTa-base MultiNLI campaign at its saved best validation NDCG@5 checkpoint for each "
        r"loss and seed (42, 123, 456, 789, 1024). Its matched-validation loader constructs 624 "
        r"groups of five hypotheses with the fixed reference scores $(5,5,3,3,1)$. "
        r"We recorded each scalar immediately before and after the output sigmoid.",
        r"Writing $s$ for the predicted scores and $y$ for the targets, the pooled ratio is "
        r"$\mathrm{SD}(s)/\mathrm{SD}(y)$. For the within-group ratio we subtract each group's "
        r"mean from its scores and targets before taking the two SDs. The macro ratio averages "
        r"$\mathrm{SD}(s_q)/\mathrm{SD}(y_q)$ across groups. The between-group share is "
        r"$\mathrm{Var}_q(\bar s_q)/\mathrm{Var}(s)$, defined whenever the total variance is positive.",
        r"\begin{table*}[t]\centering\small\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{llrrrr}\hline",
        r"Readout & Loss & Pooled ratio & Within-group ratio & Macro ratio & Between share (\%) \\\hline"]
    def summary(values, digits):
        finite=[v for v in values if v is not None]
        if not finite:
            return r"undefined (0/5)"
        text=f"{np.mean(finite):.{digits}f} [{min(finite):.{digits}f}, {max(finite):.{digits}f}]"
        return text if len(finite)==5 else text+f" ({len(finite)}/5)"
    labels = {"listnet":"ListNet","ranknet":"RankNet","mse":"MSE"}
    for readout in ("logit","sigmoid"):
        if readout=="sigmoid":
            lines.append(r"\hline")
        for loss in LOSSES:
            selected=[r for r in rows if (r["readout"],r["loss"])==(readout,loss)]
            if sorted(r["seed"] for r in selected)!=list(SEEDS):
                raise ValueError(f"Incomplete Appendix F arm {loss}/{readout}")
            cells = [("Logit" if readout=="logit" else "Sigmoid") if loss==LOSSES[0] else "", labels[loss]]
            for key in ("pooled_ratio","within_ratio","macro_ratio"):
                cells.append(summary([r[key] for r in selected],3))
            cells.append(summary([100*r["between_share"] if r["between_share"] is not None else None
                                  for r in selected],1))
            lines.append(" & ".join(cells)+r" \\")
    lines.extend([r"\hline\end{tabular}",
        r"\caption{Separation on the archived five-seed RoBERTa campaign. Values give seed means "
        r"and ranges. Variance shares average over seeds with positive total variance.}\label{tab:archived-separation}\end{table*}"])
    def ordering(readout,field):
        means={loss:np.mean([r[field] for r in rows if (r["loss"],r["readout"])==(loss,readout)]) for loss in LOSSES}
        return ", ".join(labels[l] for l in sorted(LOSSES,key=means.get,reverse=True))
    lines.append("In descending order, the mean pooled logit ratios are "+ordering("logit","pooled_ratio")+
                 ". The within-group ordering is "+ordering("logit","within_ratio")+
                 ". On the sigmoid outputs the within-group ordering is "+ordering("sigmoid","within_ratio")+
                 ". These statements compare means over the five archived seeds.")
    constant = {loss:[r["seed"] for r in rows if r["loss"]==loss and r["readout"]=="sigmoid"
                      and r["pred_total_variance"]==0] for loss in LOSSES}
    for loss,seeds in constant.items():
        if seeds:
            lines.append("The sigmoid output is constant for "+labels[loss]+" at "+
                         ("all five seeds." if len(seeds)==5 else "seed "+", ".join(map(str,seeds))+"."))
    (output/"appendix_f.tex").write_text("\n".join(lines)+"\n")


def score(model, batches, checkpoint, metrics, device):
    logits, bounded, target = [], [], []
    with torch.serialization.safe_globals([np._core.multiarray.scalar, np.dtype,
            type(np.dtype(np.float64)), type(np.dtype(np.float32))]):
        archived = torch.load(checkpoint,map_location="cpu",weights_only=True,mmap=True)
    epoch = archived["epoch"]
    row = next(r for r in metrics["history"] if r["epoch"] == epoch)
    if (archived["config"] != metrics["config"] or archived["metrics"]["ndcg@5"] != metrics["best_ndcg5"]
            or archived["metrics"]["separation_ratio"] != row["separation_ratio"]):
        raise ValueError(f"Checkpoint selection differs from the archived history: {checkpoint}")
    model.load_state_dict(archived["model_state_dict"], strict=True)
    captured = []
    def capture_logits(module, inputs):
        captured.append(inputs[0].detach().cpu())
    hook = model.output_activation.register_forward_pre_hook(capture_logits)
    try:
        with torch.inference_mode():
            for batch in batches:
                scores = model(input_ids=batch["input_ids"].to(device),
                               attention_mask=batch["attention_mask"].to(device))
                shape = batch["scores"].shape
                raw = captured.pop().reshape(shape)
                out = scores.cpu().reshape(shape)
                torch.testing.assert_close(out, torch.sigmoid(raw),rtol=1e-6,atol=2e-7)
                logits.append(raw)
                bounded.append(out)
                target.append(batch["scores"])
    finally:
        hook.remove()
    raw, activated, labels = (torch.cat(values).numpy() for values in (logits,bounded,target))
    historical = decompose(activated,labels)
    ratio_delta = historical["ratio_mean_sds"] - row["separation_ratio"]
    range_delta = np.ptp(activated,axis=1).mean().item() - row["score_range"]
    if abs(ratio_delta)>1e-4 or abs(range_delta)>2e-4:
        raise ValueError(f"Archived bounded scores not reproduced for {checkpoint}: differences {ratio_delta}, {range_delta}")
    return raw, activated, labels, dict(epoch=epoch,selection="best validation NDCG@5",
        archived_separation_ratio=row["separation_ratio"],archived_mean_score_range=row["score_range"],
        ratio_difference=ratio_delta,range_difference=range_delta)


def main(args):
    for var in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE","HF_DATASETS_OFFLINE"):
        os.environ[var]="1"
    sys.dont_write_bytecode=True
    src=args.archive/"src"
    paths={"loader":src/"data/synthetic_loader.py","bridge":src/"data/loader_bridge.py",
           "model":src/"models/ranking_reward_model.py","training":src/"train.py"}
    loader_mod=archived_module("archive_multinli_loader",paths["loader"])
    bridge=archived_module("archive_multinli_bridge",paths["bridge"])
    model_mod=archived_module("archive_roberta",paths["model"])
    loader=loader_mod.SyntheticRankingLoader(dataset_name="multi_nli")
    loader.dataset={"validation":Dataset.from_file(str(args.arrow.resolve()))}
    groups=loader.convert_to_ranking_format("validation",candidates_per_query=5)
    if len(groups)!=624 or any(g["scores"]!=[5,5,3,3,1] for g in groups):
        raise ValueError("The reconstructed MultiNLI matched validation cohort differs")
    ids=[stable_hash(i,g["query"],g["explanations"],g["scores"]) for i,g in enumerate(groups)]
    args.output.mkdir(parents=True,exist_ok=True)
    write_json(args.output/"cohort.json",dict(groups=624,candidates_per_group=5,groups_sha256=stable_hash(groups),
        question_ids=ids,raw_split=str(args.arrow.resolve()),raw_split_sha256=sha(args.arrow),
        label_sequence=[5,5,3,3,1],archive_sources={k:dict(path=str(v),sha256=sha(v)) for k,v in paths.items()}))
    device=torch.device(args.device)
    torch.set_num_threads(4)
    model=model_mod.RankingRewardModel(model_name=str(args.backbone),pooling="attention",
                                       output_mode="regression",dropout=.1).to(device).eval()
    dataset=bridge.RankingDataset(groups,model.tokenizer,max_length=256,candidates_per_query=5)
    batches=list(DataLoader(dataset,batch_size=16,shuffle=False,
                 collate_fn=partial(bridge.collate_fn,pad_token_id=model.tokenizer.pad_token_id)))
    rows=[]
    for loss in LOSSES:
        for seed in SEEDS:
            folder=args.archive/"results/multi_seed/loss_comparison"/loss/f"seed_{seed}"
            checkpoint=folder/"best_model.pt"
            metrics=json.loads((folder/"results.json").read_text())
            config=json.loads((folder/"config.json").read_text())
            if (config!=metrics["config"] or (config["model"],config["dataset"],config["loss"],config["seed"],
                    config["pooling"],config["max_length"],config["candidates_per_query"],config["batch_size"])
                    != ("roberta-base","multinli",loss,seed,"attention",256,5,16)):
                raise ValueError(f"Configuration mismatch for {folder}")
            out=args.output/loss/f"seed{seed}"
            out.mkdir(parents=True,exist_ok=True)
            final=out/"result.json"
            identity=dict(loss=loss,seed=seed,checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),
                          results_sha256=sha(folder/"results.json"),cohort_hash=stable_hash(ids))
            if final.is_file():
                saved=json.loads(final.read_text())
                if saved["identity"]!=identity or sha(out/"scores.npz")!=saved["scores_sha256"]:
                    raise ValueError(f"Existing output belongs to different inputs: {out}")
            else:
                raw,activated,targets,verification=score(model,batches,checkpoint,metrics,device)
                tmp=out/"scores.partial.npz"
                np.savez_compressed(tmp,logit=raw,sigmoid=activated,target=targets,question_id=ids)
                tmp.replace(out/"scores.npz")
                saved=dict(identity=identity,verification=verification,scores_sha256=sha(out/"scores.npz"),
                           readouts={"logit":decompose(raw,targets),"sigmoid":decompose(activated,targets)})
                write_json(final,saved)
            for readout,values in saved["readouts"].items():
                rows.append(dict(loss=loss,seed=seed,readout=readout,**values))
            print(f"{loss} seed={seed} verified, ratios={saved['readouts']['logit']['pooled_ratio']:.4g} / "
                  f"{saved['readouts']['logit']['within_ratio']:.4g}",flush=True)
    with (args.output/"separation_by_seed.csv").open("w") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(args.output/"results.json", dict(status="complete",rows=rows,seeds=list(SEEDS),
        campaign="March 2026 RoBERTa-base MultiNLI loss comparison; archived best checkpoints",
        population="624 matched validation groups, five candidates per group. Targets are [5,5,3,3,1].",
        coordinate="Pre-sigmoid logits for the raw-score analysis, plus the saved model's sigmoid for replication.",
        weighting="Uniform candidate and question weights agree here. Within ratio uses pooled group-centred SDs. "
                  "Macro ratio averages within-question SD ratios. Between-share is undefined at zero total variance."))
    manuscript(rows,args.output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","arrow","backbone","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    main(parser.parse_args())
