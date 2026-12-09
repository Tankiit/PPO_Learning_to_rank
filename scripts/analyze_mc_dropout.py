"""Appendix E and risk–coverage for the re-scored five-head ListNet checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import softmax

from scripts.analyze_r4_loso import EVALUATIONS, SEEDS, _read_final, _records, audit_data
from scripts.build_tier2_uncertainty_artifacts import _write_csv
from src.arr.data import load_groups
from src.arr.metrics import evaluate_predictions
from src.arr.tier1 import (ListwiseArrays, group_bootstrap_partial_spearman, group_risk_coverage_curve,
                          js_divergence_to_consensus, participation_ratio_conventions,
                          permutation_null_partial_spearman, prepare_listwise_arrays, risk_coverage_curve)
from src.arr.utils import write_json


def components(p):
    # p has axes [qid, candidate, draw, head]. Every term is a population moment of the saved draws.
    within = p.var(axis=2).mean(axis=-1)
    between = p.mean(axis=2).var(axis=-1)
    total = p.var(axis=(2, 3))
    np.testing.assert_allclose(within + between, total, rtol=2e-12, atol=1e-18)
    return within.mean(axis=1), between.mean(axis=1), total.mean(axis=1)


def variance_appendix(summary, output):
    rows = {(row["evaluation"], int(row["epoch"])): row for row in summary}
    cohorts = (
        ("qid", "New questions", (1, 10, 25, 50)),
        ("source_only", "Unseen source", (50,)),
        ("qid_and_source", "New questions and unseen source", (50,)),
    )
    lines = [
        r"\paragraph{Dropout variance decomposition.} For each candidate, let $p_{hd}$ be its "
        r"within-question softmax probability at head $h$ and dropout draw $d$. We kept the "
        r"shared Pythia-70M ListNet backbone in evaluation mode and applied dropout with "
        r"probability 0.1 to its five projection heads for eight draws. Probability "
        r"normalization uses the 12 candidates of each held-out question, or the three "
        r"GPT-4 candidates in each source-holdout evaluation.",
        r"Using uniform weights over the saved heads and draws gives "
        r"$W=\mathrm{E}_h[\mathrm{Var}_d(p_{hd})]$ and "
        r"$B=\mathrm{Var}_h(\mathrm{E}_d[p_{hd}])$. "
        r"At each candidate, $W+B=\mathrm{Var}_{h,d}(p_{hd})$. "
        r"The reported within-head share is $\bar W/(\bar W+\bar B)$, where the bars "
        r"average over candidates within questions, questions and the three training seeds. "
        r"The between-head term uses the eight-draw estimate of each head's mean.",
        r"\begin{table*}[t]\centering\small\begin{tabular}{lrrrrr}\hline",
        r"Evaluation & Questions & Epoch & $10^6\bar W$ & $10^6\bar B$ & Within-head share (\%) \\\hline",
    ]
    for evaluation, label, epochs in cohorts:
        for epoch in epochs:
            row = rows[evaluation, epoch]
            fraction = [100 * float(row[k]) for k in ("within_share", "ci_low", "ci_high")]
            within, between = (1e6 * float(row[k]) for k in ("within", "between"))
            share = f"{fraction[0]:.1f} [{fraction[1]:.1f}, {fraction[2]:.1f}]"
            lines.append(f"{label} & {row['qids']} & {epoch} & {within:.2f} & {between:.2f} & {share}" + r" \\")
    lines.extend([
        r"\hline\end{tabular}\caption{Within-head and between-head variance in candidate "
        r"probability. The 95\% percentile intervals resample whole questions 10,000 times, "
        r"keeping the same training seeds together at each draw. The source-only evaluation "
        r"uses training questions with held-out GPT-4 candidates.}\label{tab:mc-variance}\end{table*}",
    ])
    (output / "appendix_e.tex").write_text("\n".join(lines) + "\n")


def arrays_from_mc(p, groups):
    g, c, k, h = p.shape
    probs = p.reshape(g*c, k*h)
    consensus = probs.mean(axis=-1).reshape(g,c)
    target = softmax(np.array([group.scores for group in groups]),axis=1).ravel()
    return ListwiseArrays(
        member_probabilities=probs, target_probabilities=target, width=np.ptp(probs, axis=1),
        absolute_error=np.abs(consensus.ravel()-target), confidence=np.repeat(consensus.max(axis=1),c),
        entropy=np.repeat(-(consensus*np.log(consensus)).sum(axis=1),c),
        group_index=np.repeat(np.arange(g),c), group_sizes=np.full(g,c),
        group_ids=tuple(group.group_id for group in groups),
    )


def risk(groups, records, arrays, seed):
    consensus = arrays.member_probabilities.mean(axis=1)
    scored = [replace(record,score=float(p)) for record,p in zip(records,consensus,strict=True)]
    return (risk_coverage_curve(arrays,seed=seed), group_risk_coverage_curve(groups,scored,arrays,seed=seed),
            evaluate_predictions(groups,scored)["aggregate"])


def plot_risk_curves(ax, selected):
    if len(selected) != 3:
        raise ValueError(f"Three seed curves are required, received {len(selected)}")
    grid = np.asarray(selected[0]["coverage_grid"])[::-1]
    for curve in selected[1:]:
        np.testing.assert_array_equal(grid, curve["coverage_grid"][::-1])
    for key, label, color, style in (
        ("width", "Width", "#245680", "-"), ("random", "Random", "#676767", "--"),
        ("oracle", "Oracle", "#ba572f", ":"),
    ):
        values = np.asarray([curve["risk_by_" + key][::-1] for curve in selected])
        ax.plot(grid, values.mean(axis=0), style, label=label, color=color, linewidth=1.6)
        if key == "width":
            ax.fill_between(grid, values.min(axis=0), values.max(axis=0), color=color, alpha=.16)


def figure(curves, output, labels=None):
    if labels is None:
        labels = {"shared":"Shared heads","independent":"Independent","mc8":"Shared + MC dropout"}
    fig, axes = plt.subplots(len(labels),4,figsize=(11.4,2.1*len(labels)+.3),sharex=True)
    titles = {"source_only":"Seen QIDs, unseen source", "qid_and_source":"Unseen QIDs and source"}
    for i,arm in enumerate(labels):
        for j,(evaluation,title) in enumerate(titles.items()):
            for col, kind in enumerate(("candidate","group")):
                ax = axes[i,2*j+col]
                selected = [r[kind] for r in curves if (r["evaluation"],r["construction"])==(evaluation,arm)]
                plot_risk_curves(ax, selected)
                if i==0:
                    ax.set_title(title+"\n"+("Candidates" if col==0 else "Questions"),fontsize=9)
                if i==len(labels)-1:
                    ax.set_xlabel("Retained fraction",fontsize=9)
                if j==0 and col==0:
                    ax.set_ylabel(labels[arm]+"\nRisk",fontsize=9)
                ax.grid(alpha=.18)
                ax.tick_params(labelsize=8)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False)
    fig.tight_layout(rect=(0,.06,1,1))
    fig.savefig(output / "fig4_loso_risk_coverage.pdf",bbox_inches="tight")
    plt.close(fig)


def run(share, mc, output):
    data = share/"data/arr"
    _, groups_by_eval = audit_data(data/"r4_exposure")
    groups_by_eval["qid"] = load_groups(data/"ds_critique_qidsplit_dev.jsonl")
    previous = _read_final(share/"runs/r4_exposure/loso_analysis/results.json")
    curves, rows, grouped, checks = [], [], {}, []
    for evaluation,groups in groups_by_eval.items():
        for seed in SEEDS:
            for epoch in ((1,10,25,50) if evaluation=="qid" else (50,)):
                folder = mc/evaluation/f"seed{seed}"/f"epoch{epoch:02d}"
                manifest = _read_final(folder/"manifest.json")
                path = folder/"draws.npz"
                if (manifest["draws_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
                    or (manifest["evaluation"],manifest["training_seed"],manifest["epoch"],
                        manifest["evaluation_fingerprint"]) != (evaluation,seed,epoch,groups[0].data_fingerprint)):
                    raise ValueError(f"Incompatible MC manifest: {path}")
                with np.load(path,allow_pickle=False) as draw:
                    np.testing.assert_array_equal(draw["group_ids"],[g.group_id for g in groups])
                    np.testing.assert_array_equal(draw["candidate_ids"],[[c.candidate_id for c in g.candidates] for g in groups])
                    raw = draw["raw_logits"]
                if raw.shape!=(len(groups),len(groups[0].candidates),8,5) or not np.isfinite(raw).all():
                    raise ValueError(f"Bad MC shape or scores: {path}")
                p = softmax(raw.astype(np.float64),axis=1)
                within,between,total = components(p)
                grouped.setdefault((evaluation,epoch),[]).append((within,between,total))
                arrays = arrays_from_mc(p,groups)
                pr = participation_ratio_conventions(arrays.member_probabilities-arrays.target_probabilities[:,None])
                row = {"evaluation":evaluation,"seed":seed,"epoch":epoch,"qids":len(groups),
                       "within":within.mean(),"between":between.mean(),"total":total.mean(),
                       "within_share":within.mean()/total.mean(),"pr_40_draw_head":pr["disagreement_participation_ratio"],
                       "js_over_log_c":js_divergence_to_consensus(arrays)["js_divergence_normalised_non_singleton"],
                       "mean_candidate_width":arrays.width.mean(),
                       "max_abs_logit_difference_dropout_off":manifest["max_abs_logit_difference_dropout_off"]}
                rows.append(row)
                if epoch!=50:
                    continue
                if evaluation=="qid":
                    ref = share/f"runs/tier2_pythia/final_predictions/shared_ablation_qid_50ep_seed{seed}/listnet/baseline/validation_predictions_epoch_49.jsonl"
                else:
                    ref = share/f"runs/r4_exposure/loso/seed{seed}/shared"/EVALUATIONS[evaluation][1]/"predictions.jsonl"
                if hashlib.sha256(ref.read_bytes()).hexdigest()!=manifest["reference_sha256"]:
                    raise ValueError(f"Deterministic reference changed: {ref}")
                cand,grp,quality = risk(groups,_records(ref,groups),arrays,seed)
                interval = group_bootstrap_partial_spearman(arrays,samples=3000,seed=seed)
                pvalues = {scheme:permutation_null_partial_spearman(arrays,permutations=2000,seed=seed,scheme=scheme)
                           ["two_sided_p_value"] for scheme in ("between_groups","within_groups")}
                checks.append({"evaluation":evaluation,"seed":seed,"rho":interval["estimate"],
                               "ci_low":interval["low"],"ci_high":interval["high"],**pvalues,
                               "ndcg_consensus":quality["tie_aware_ndcg_at_5"],
                               "candidate_aurc":cand["aurc_width"],"candidate_gain":cand["normalised_aurc_gain"],
                               "group_aurc":grp["aurc_width"],"group_gain":grp["normalised_aurc_gain"]})
                curves.append(dict(evaluation=evaluation,construction="mc8",seed=seed,candidate=cand,group=grp))
    # Recover the original deterministic LOSO curves with the same ordering and random baselines.
    for row in previous["runs"]:
        evaluation,seed = row["evaluation"],row["seed"]
        groups = groups_by_eval[evaluation]
        records = _records(share/row["prediction_path"],groups)
        cand,grp,_ = risk(groups,records,prepare_listwise_arrays(groups,records),seed)
        np.testing.assert_allclose([cand["normalised_aurc_gain"],grp["normalised_aurc_gain"]],
                                   [row["candidate_aurc_gain"],row["group_aurc_gain"]],rtol=0,atol=1e-10)
        curves.append(dict(evaluation=evaluation,construction=row["construction"],seed=seed,candidate=cand,group=grp))
    summary = []
    for (evaluation,epoch), values in grouped.items():
        w,b,t = np.mean(np.asarray(values),axis=0)
        # All three seeds see the same questions. Reuse each sampled QID across seeds.
        index = np.random.default_rng(20261208).integers(len(t),size=(10000,len(t)))
        fractions = w[index].mean(axis=1)/t[index].mean(axis=1)
        summary.append({"evaluation":evaluation,"epoch":epoch,"seeds":3,"qids":len(t),"within":w.mean(),
                        "between":b.mean(),"total":t.mean(),"within_share":w.mean()/t.mean(),
                        "ci_low":np.quantile(fractions,.025),"ci_high":np.quantile(fractions,.975)})
    output.mkdir(parents=True,exist_ok=True)
    _write_csv(output/"mc_variance_by_seed.csv",rows)
    _write_csv(output/"mc_variance.csv",summary)
    variance_appendix(summary, output)
    _write_csv(output/"mc_error_tracking_by_seed.csv",checks)
    write_json(output/"risk_coverage.json",curves)
    figure(curves,output)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("share","mc","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    args = parser.parse_args()
    run(args.share,args.mc,args.output)
