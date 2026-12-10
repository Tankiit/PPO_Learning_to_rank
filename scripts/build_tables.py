"""Build manuscript tables from the QID, zero-exposure LOSO and control analyses."""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from scripts.analyze_r4_loso import _records, audit_data
from scripts.analyze_tier2_uncertainty import SEEDS, audit_inputs, discover_runs, synthetic_scale_sweep
from scripts.build_tier2_uncertainty_artifacts import _read, _write_csv
from src.arr.data import load_groups
from src.arr.tier1 import prepare_listwise_arrays, risk_coverage_curve
from src.arr.utils import write_json


LOSS_NAMES = {"listnet": "ListNet", "listmle": "ListMLE", "mse": "MSE"}
ARM_NAMES = {
    "baseline": "Shared", "bootstrap": "Bootstrap", "features": "Feature mask",
    "bootstrap_features": "Bootstrap + mask", "lambda_0p01": "λ = 0.01",
    "lambda_0p1": "λ = 0.1", "lambda_1": "λ = 1", "independent": "Independent",
    "independent_bootstrap": "Independent + bootstrap",
}


def primary(rows, key):
    result = {}
    for row in rows:
        if row.get("family", "main") == "main":
            k = (row["condition"], row["seed"])
            if k in result:
                raise ValueError(f"Duplicate primary row in {key}: {k}")
            result[k] = row
    return result


def range_fields(values, name):
    return {f"{name}_mean": mean(values), f"{name}_min": min(values), f"{name}_max": max(values)}


def scale_figure(output):
    factors = np.geomspace(0.01, 1, 41)
    stats = list(synthetic_scale_sweep({str(i): s for i, s in enumerate(factors)}).values())
    pr = np.array([s["participation_ratio"] for s in stats])
    js = np.array([s["js_normalised"] for s in stats])
    np.testing.assert_allclose(pr, pr[-1], rtol=0, atol=1e-10)
    small = factors <= 0.1
    slope = float(np.polyfit(np.log(factors[small]), np.log(js[small]), 1)[0])
    if not np.all(np.diff(js) > 0) or abs(slope - 2) > .02:
        raise ValueError("The synthetic JS sweep differs from its small-amplitude limit")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "fig_scale_blind.json", {
        "groups": 1, "candidates": 12, "members": 5,
        "construction": "p(s) = mean(p) + s * (p - mean(p)); same deterministic ensemble as R2",
        "small_amplitude_interval": [0.01, 0.1], "small_amplitude_log_log_js_slope": slope,
        "max_pr_change": float(np.ptp(pr)), "rows": [dict(scale=s, **v) for s,v in zip(factors,stats)]})
    fig, axes = plt.subplots(1,2,figsize=(6.3,2.7),sharex=True)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([.01,.1,1], ["0.01","0.1","1"])
        ax.set_xlabel("Disagreement scale")
        ax.grid(axis="y", alpha=.18)
    axes[0].plot(factors,pr,color="#245680",lw=2)
    axes[0].set_ylabel("Centred participation ratio")
    axes[0].set_ylim(0,4.1)
    axes[1].plot(factors,js,color="#a64b29",lw=2,label="Five-member ensemble")
    axes[1].plot(factors,js[0]*(factors/factors[0])**2,color="#303030",lw=1,ls="--",label="Quadratic reference")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("JS / log(12)")
    axes[1].legend(frameon=False,fontsize=7)
    fig.tight_layout()
    fig.savefig(output / "fig_scale_blind.pdf",bbox_inches="tight")
    plt.close(fig)


def target_noise_table(source, output):
    results = json.loads(source.read_text())
    levels = ("0.0", "0.05", "0.1", "0.2")
    if (results.get("stage") != "complete" or tuple(results["seeds"]) != tuple(SEEDS)
            or len(set(results["qid_order"])) != 54 or set(results["arms"]) != {"shared", "independent"}):
        raise ValueError("Incomplete target-noise control")
    metrics = ("consensus_entropy", "js_to_consensus", "pr_deviation", "pr_residual", "ndcg_heldout")
    rows = []
    lines = [r"\begin{table*}[t]\centering\small",
             r"\begin{tabular}{lrrrrrrr}\hline",
             r"ListNet & $\sigma$ & $H$ & $10^3\Delta H$ [95\% CI] & $10^3 J$ & $P_{\rm c}$ & $P_{\rm r}$ & NDCG@5 \\\hline"]
    for arm, label in (("shared", "Shared heads"), ("independent", "Independent")):
        result = results["arms"][arm]
        if set(result["levels"]) != set(levels) or set(result["paired_entropy"]) != set(levels[1:]):
            raise ValueError(f"Incomplete levels or pairs for {arm}")
        if arm == "independent":
            lines.append(r"\hline")
        for level in levels:
            seeds = result["levels"][level]
            if [r["seed"] for r in seeds] != results["seeds"]:
                raise ValueError(f"Incorrect seeds for {arm}/{level}")
            row = {"construction": arm, "sigma": float(level), "n_seeds": len(seeds),
                   **{key: mean(r[key] for r in seeds) for key in metrics}}
            delta = low = high = None
            interval = "--"
            if level != "0.0":
                paired = result["paired_entropy"][level]
                delta = paired["mean_difference"]
                low, high = paired["ci95_qid"]
                interval = "$" + f"{1000*delta:+.3f}\\ [{1000*low:+.3f}, {1000*high:+.3f}]" + "$"
            row.update(delta_entropy=delta, ci95_low=low, ci95_high=high)
            rows.append(row)
            cells = [label if level == "0.0" else "", f"{row['sigma']:.2f}", f"{row['consensus_entropy']:.6f}",
                     interval, f"{1000*row['js_to_consensus']:.4f}", f"{row['pr_deviation']:.5f}",
                     f"{row['pr_residual']:.5f}", f"{row['ndcg_heldout']:.4f}"]
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\hline\end{tabular}",
              r"\caption{Clipped Gaussian noise on training ratings, shared across members. Each row averages "
              r"three seeds on the same 54 clean questions. $H$ and $J$ denote consensus entropy and "
              r"Jensen--Shannon divergence divided by $\log 12$. $\Delta H$ is paired with the clean run. "
              r"Marginal 95\% intervals resample questions 10,000 times with all three seeds held together. "
              r"With five members, $P_{\rm c}=\mathrm{PR}_{\rm centred}/4$ and "
              r"$P_{\rm r}=(\mathrm{PR}_{\rm residual}-1)/4$. The prespecified endpoint is "
              r"$\sigma=0.20$.}\label{tab:target-noise}\end{table*}"]
    _write_csv(output / "table_target_noise.csv", rows)
    (output / "table_target_noise.tex").write_text("\n".join(lines) + "\n")


def published_provenance_table(share, output):
    """Export the historical, rounded three-column table with its original provenance."""
    report = (share / "arr_report.md").read_text()
    header = "| Model | rho (all 5) | rho (excl. gold) | gold ranked last |"
    block = report.split(header, 1)[1].split("\n\n", 1)[0].splitlines()
    rows = []
    for line in block:
        cells = [s.strip() for s in line.strip("|").split("|")]
        if len(cells) == 4 and re.fullmatch(r"[+-]?\d+\.\d+", cells[1]):
            rows.append({"model":cells[0], "rho_all":cells[1], "rho_without_human":cells[2],
                         "human_ranked_last_percent":cells[3].rstrip("%")})
    if len(rows) != 12:
        raise ValueError("Unexpected e-SNLI report table")
    _write_csv(output / "table5_reported.csv", rows)


def quality_figure(per_seed, output):
    tested = {r["condition"] for r in per_seed if r["source_only_rho"] is not None}
    if len(tested) > 2:
        marks = ("o","s","^","v","<",">","p","D","X")
        fig, axes = plt.subplots(1,3,figsize=(10.2,3.8),sharex=True,sharey=True)
        for ax,loss in zip(axes,LOSS_NAMES):
            for (arm,name),mark in zip(ARM_NAMES.items(),marks,strict=True):
                values = [r for r in per_seed if r["condition"]==f"{loss}/{arm}" and r["source_only_rho"] is not None]
                if not values:
                    continue
                x,y = np.array([(r["ndcg"],r["source_only_rho"]) for r in values]).T
                color = "#aa522f" if arm.startswith("independent") else "#245680"
                ax.scatter(x,y,marker=mark,color=color,s=12,alpha=.27)
                xerr = np.maximum([[x.mean()-x.min()],[x.max()-x.mean()]],0)
                yerr = np.maximum([[y.mean()-y.min()],[y.max()-y.mean()]],0)
                ax.errorbar(x.mean(),y.mean(),xerr=xerr,yerr=yerr,fmt=mark,color=color,
                            markersize=5,capsize=1.5,lw=.7,label=name)
            ax.axhline(0,color="#777777",linewidth=.75,linestyle="--")
            ax.axvline(per_seed[0]["random_ndcg"],color="#777777",linewidth=.8,linestyle=":")
            ax.set_title(LOSS_NAMES[loss])
            ax.set_xlabel("QID holdout NDCG@5")
            ax.grid(alpha=.14)
        axes[0].set_ylabel("Source-only LOSO partial Spearman ρ")
        handles={}
        for ax in axes:
            h,l=ax.get_legend_handles_labels()
            handles.update(zip(l,h))
        names=[n for n in ARM_NAMES.values() if n in handles]
        fig.legend([handles[n] for n in names],names,
                   loc="lower center",ncol=5,frameon=False,fontsize=8)
        fig.tight_layout(rect=(0,.13,1,1))
        fig.savefig(output/"fig3_quality_vs_loso.pdf", bbox_inches="tight")
        plt.close(fig)
        return
    fig, ax = plt.subplots(figsize=(5.4,3.8))
    for condition, color, label in [("listnet/baseline","#245680","Shared heads"),
                                     ("listnet/independent","#aa522f","Independent")]:
        sel = [r for r in per_seed if r["condition"] == condition]
        x = np.array([r["ndcg"] for r in sel])
        y = np.array([r["source_only_rho"] for r in sel])
        ax.scatter(x,y,s=24,color=color,alpha=.55)
        ax.errorbar(x.mean(),y.mean(),xerr=[[x.mean()-x.min()],[x.max()-x.mean()]],
                    yerr=[[y.mean()-y.min()],[y.max()-y.mean()]],fmt="D",color=color,
                    capsize=3,label=label)
    ax.axhline(0,color="#777777",linewidth=.8,linestyle="--")
    ax.axvline(sel[0]["random_ndcg"],color="#777777",linewidth=.8,linestyle=":",label="Random ranking")
    ax.set_xlabel("QID holdout NDCG@5")
    ax.set_ylabel("Source-only LOSO partial Spearman ρ")
    ax.grid(alpha=.16)
    ax.legend(frameon=False,fontsize=8)
    fig.tight_layout()
    fig.savefig(output/"fig3_quality_vs_loso.pdf", bbox_inches="tight")
    plt.close(fig)


def candidate_risk_page(runs, loss, cohort):
    from scripts.analyze_mc_dropout import plot_risk_curves

    fig, axes = plt.subplots(3, 3, figsize=(7.1, 6.7), sharex=True, sharey=True)
    for ax, (arm, name) in zip(axes.flat, ARM_NAMES.items(), strict=True):
        chosen = sorted((r for r in runs if r["condition"] == f"{loss}/{arm}"), key=lambda r: r["seed"])
        if [r["seed"] for r in chosen] != list(SEEDS):
            raise ValueError(f"Incomplete candidate risk curves for {loss}/{arm} on {cohort}")
        plot_risk_curves(ax, [r["candidate_curve"] for r in chosen])
        ax.set_title(name, fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=.18)
    for ax in axes[-1]:
        ax.set_xlabel("Retained fraction")
    for ax in axes[:, 0]:
        ax.set_ylabel("Candidate risk")
    fig.suptitle(f"{LOSS_NAMES[loss]} · {cohort}", fontsize=13)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, .055, 1, .97))
    return fig


def all_candidate_risk_curves(results, output):
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(output / "fig4_loso_candidate_by_arm.pdf") as document:
        for evaluation, cohort in (("source_only", "Seen questions, unseen source"),
                                   ("qid_and_source", "Unseen questions and source")):
            runs = [r for r in results["runs"] if r["evaluation"] == evaluation]
            for loss in LOSS_NAMES:
                page = candidate_risk_page(runs, loss, cohort)
                document.savefig(page)
                plt.close(page)


def focal_risk_curves(runs, mc_analysis, output):
    from scripts.analyze_mc_dropout import figure

    labels = {"listnet/baseline": "Shared ListNet", "listnet/independent": "Independent ListNet",
              "mse/independent": "Independent MSE"}
    curves = [dict(construction=r["condition"], evaluation=r["evaluation"], seed=r["seed"],
                   candidate=r["candidate_curve"], group=r["group_curve"])
              for r in runs if r["condition"] in labels]
    if mc_analysis is not None:
        labels["mc8"] = "Shared ListNet + MC"
        curves.extend(r for r in json.loads((mc_analysis / "risk_coverage.json").read_text()) if r["construction"] == "mc8"
                      and r["evaluation"] in ("source_only", "qid_and_source"))
    expected = {(arm, cohort, seed) for arm in labels for cohort in ("source_only", "qid_and_source")
                for seed in SEEDS}
    keys = [(r["construction"], r["evaluation"], r["seed"]) for r in curves]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Incomplete source-holdout curves for the main Figure 4")
    figure(curves, output, labels)
    rows = []
    for r in sorted(curves, key=lambda x: (x["construction"], x["evaluation"], x["seed"])):
        row = {k: r[k] for k in ("construction", "evaluation", "seed")}
        for kind in ("candidate", "group"):
            for name in ("aurc_width", "aurc_random", "aurc_oracle", "normalised_aurc_gain"):
                row[f"{kind}_{name}"] = r[kind][name]
        rows.append(row)
    _write_csv(output / "fig4_loso_risk_coverage_by_seed.csv", rows)


def shape_figure_and_readouts(curves, output):
    fig, axes = plt.subplots(1,2,figsize=(7.1,2.9))
    for arm, color, label in [("listnet/baseline","#245680","Shared heads"),
                              ("listnet/independent","#aa522f","Independent")]:
        seeds = [curves[arm, seed]["epochs"] for seed in SEEDS]
        epochs = np.arange(1,51)
        for series in seeds:
            np.testing.assert_array_equal([r["epoch"] for r in series],epochs)
        for ax,field in zip(axes, ["participation_ratio","js_normalised"]):
            arr = np.array([[r[field] for r in series] for series in seeds])
            ax.plot(epochs,arr.mean(axis=0),color=color,label=label)
            ax.fill_between(epochs,arr.min(axis=0),arr.max(axis=0),color=color,alpha=.16)
            ax.set_xlabel("Training epoch")
    axes[0].set_ylabel("Centred participation ratio")
    axes[0].set_ylim(0,4.1)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("JS / log(12)")
    axes[0].legend(frameon=False,fontsize=8)
    fig.tight_layout()
    fig.savefig(output/"fig1_qid_seed_ranges.pdf",bbox_inches="tight")
    plt.close(fig)
    indep = [curves["listnet/independent", seed]["epochs"] for seed in SEEDS]
    readouts = [{"readout":field, **{f"epoch_{e}":mean(r[e-1][field] for r in indep) for e in (1,10,25,50)}}
                for field in ("raw_width","sigmoid_width","probability_width")]
    _write_csv(output/"table4_independent_listnet.csv",readouts)


def mc_replay_correlations(path, checkpoints):
    """Recompute C3 and match the four archived widths before joining by seed."""
    data = _read(path)
    epochs = list(range(1, 51))
    if (data["status"] != "complete" or data["epochs"] != epochs or
            data["threshold_strict"] != -0.9 or len(data["rows"]) != len(SEEDS)):
        raise ValueError("Incomplete MC replay or incompatible C3 protocol")
    by_seed = {row["seed"]: row for row in data["rows"]}
    if set(by_seed) != set(SEEDS):
        raise ValueError("MC replay seeds differ from the main cohort")
    correlations = {}
    for seed, row in by_seed.items():
        widths = np.asarray(row["mean_widths"], dtype=float)
        if widths.shape != (50,) or not np.isfinite(widths).all() or np.any((widths < 0) | (widths > 1)):
            raise ValueError(f"Invalid MC interval widths for seed {seed}")
        archived = checkpoints[seed]
        np.testing.assert_allclose(widths[np.asarray(archived["epochs"]) - 1],
                                   archived["mean_candidate_width"], rtol=0, atol=1e-12)
        rho = float(spearmanr(epochs, widths).statistic)
        if (not np.isfinite(rho) or not np.isclose(rho, row["c3_spearman"], rtol=0, atol=1e-12)
                or row["c3_pass"] != (rho > -0.9)):
            raise ValueError(f"MC replay C3 disagrees with the trajectory for seed {seed}")
        correlations[seed] = rho
    return correlations


def mc_supplement(analysis, output, replay=None):
    with (analysis / "mc_variance_by_seed.csv").open() as f:
        qid_shape = [r for r in csv.DictReader(f) if r["evaluation"]=="qid"]
    shape = {int(r["seed"]):r for r in qid_shape if r["epoch"]=="50"}
    with (analysis / "mc_error_tracking_by_seed.csv").open() as f:
        tests = {(r["evaluation"], int(r["seed"])): r for r in csv.DictReader(f)}
    if set(shape) != set(SEEDS) or set(tests) != {(e, s) for e in ("qid", "source_only", "qid_and_source") for s in SEEDS}:
        raise ValueError("Incomplete MC dropout evaluations")
    rows = []
    for seed in SEEDS:
        qid = tests["qid", seed]
        row = dict(seed=seed, ndcg=float(qid["ndcg_consensus"]), pr=float(shape[seed]["pr_40_draw_head"]),
                   js=float(shape[seed]["js_over_log_c"]), candidate_aurc=float(qid["candidate_aurc"]))
        for evaluation in ("source_only", "qid_and_source"):
            record = tests[evaluation, seed]
            for dest, key in [("rho", "rho"), ("between_p", "between_groups"), ("within_p", "within_groups"),
                              ("candidate_aurc", "candidate_aurc")]:
                row[evaluation + "_" + dest] = float(record[key])
        rows.append(row)
    trajectory = []
    for seed in SEEDS:
        selected = sorted((r for r in qid_shape if int(r["seed"])==seed),key=lambda r:int(r["epoch"]))
        epochs = [int(r["epoch"]) for r in selected]
        if epochs!=[1,10,25,50]:
            raise ValueError(f"Incomplete MC checkpoint trajectory for {seed}")
        widths = [float(r["mean_candidate_width"]) for r in selected]
        trajectory.append(dict(seed=seed,epochs=epochs,mean_candidate_width=widths,
                               four_checkpoint_spearman=float(spearmanr(epochs,widths).statistic)))
    write_json(output/"mc_four_checkpoint_stability.json",dict(runs=trajectory,
        scope="Descriptive Spearman correlation at the four archived checkpoints."))
    summary = {"condition": "listnet/MC dropout", "n_seeds": len(rows),
               "c1_all_3": "pass" if min(r["pr"] for r in rows) > 1.5 else "fail",
               "c3_status": "open", "c5_qid": "pass"}
    if replay is not None:
        correlations = mc_replay_correlations(replay, {r["seed"]: r for r in trajectory})
        for row in rows:
            row["c3"] = correlations[row["seed"]]
        passing = sum(rho > -0.9 for rho in correlations.values())
        summary.update(c3_seeds_passing=passing, c3_status={0: "fail", 3: "pass"}.get(passing, "mixed"))
    _write_csv(output / "table3_mc_by_seed.csv", rows)
    # A failed unadjusted two-null replication also fails after a multiplicity correction.
    # If raw p values all pass, leave the gate open until an appropriate family is specified.
    max_p = max(max(r["source_only_between_p"], r["source_only_within_p"]) for r in rows)
    summary["c4_loso"] = "fail" if max_p >= 0.05 else "open"
    for key in rows[0]:
        if key != "seed":
            summary.update(range_fields([r[key] for r in rows], key))
    return summary


def tex(rows, path, mc=None, full_loso=False):
    def span(row, key, precision=3, scale=1):
        if row.get(key+"_min") is None:
            return "n.e."
        low, high = (scale * row[key + suffix] for suffix in ("_min", "_max"))
        return f"$[{low:.{precision}f},{high:.{precision}f}]$"
    mc_note = ""
    if mc is not None:
        mc_note = ("The MC row ranks by consensus probability using eight draws per head "
                   "(five heads, PR ceiling 39). ")
        if "c3_min" in mc:
            mc_note += ("C3 uses 50 epochs, with archived draws at epochs 1, 10, 25 and 50 "
                        "and replayed draws at the other 46. ")
        else:
            mc_note += "Four archived epochs are available for this row. "
        if mc["c4_loso"] == "fail":
            mc_note += "Its three-seed C4 fails before correction."
    # Keep the two evaluation protocols visible and small enough for a two-column float.
    lines = [r"% Both panels share the manuscript's Table 3 number.",
             r"\begin{table*}[t]\centering\scriptsize\renewcommand{\arraystretch}{0.94}",
             r"\textbf{A. QID holdout at epoch 50}\par\smallskip",
             r"\setlength{\tabcolsep}{3.5pt}\begin{tabular}{llrlllll}\hline",
             r"Loss & Construction & $n$ & NDCG@5 mean [range] & PR range & $10^3$ JS/$\log C$ range & C3 $\rho$ range & AURC range \\\hline"]
    display = rows + ([mc] if mc is not None else [])
    for row in display:
        if row is mc:
            lines.append(r"\hline")
        loss, arm = row["condition"].split("/")
        arm = arm.replace("_", r"\_")
        values = [loss, arm, str(row["n_seeds"]), f"{row['ndcg_mean']:.3f} {span(row,'ndcg')}",
                  span(row, "pr", 2), span(row, "js", scale=1000),
                  span(row, "c3", 2) if "c3_min" in row else "--", span(row, "candidate_aurc")]
        lines.append(" & ".join(values) + r" \\")
    lines += [r"\hline\end{tabular}\par\medskip",
              r"\textbf{B. Criteria and zero-exposure source-only LOSO}\par\smallskip",
              r"\setlength{\tabcolsep}{3pt}\begin{tabular}{llccccc llll}\hline",
              r"Loss & Construction & C1 & C2 & C3 & C4 & C5 & LOSO $\rho$ & $p_{\rm between}$ & $p_{\rm within}$ & LOSO AURC \\\hline"]
    for row in display:
        if row is mc:
            lines.append(r"\hline")
        loss, arm = row["condition"].split("/")
        values = [loss, arm.replace("_", r"\_"), row["c1_all_3"], "n.d.", row["c3_status"],
                  row["c4_loso"] if row["c4_loso"] != "not_run" else "--", row["c5_qid"]]
        for key in ["rho", "between_p", "within_p", "candidate_aurc"]:
            values.append(span(row, "source_only_"+key) if row["c4_loso"] != "not_run" else "--")
        lines.append(" & ".join(values) + r" \\")
    lines += [r"\hline\end{tabular}",
              r"\caption{QID holdout, 54 questions with 12 candidates each. Ranges span three training seeds. "
              + f"Random NDCG@5 is {rows[0]['random_ndcg']:.3f}. "
              + r"C1 is evaluated at epoch 50. All primary arms exceed its threshold throughout training. AURC measures candidate-level selective risk. "
              r"For C2, n.d. means threshold undefined. Panel A reports the measured divergence. "
              r"C3 shows pass, mixed or fail across three seeds. C4 uses unseen GPT-4 candidates on 216 "
              r"training questions (source-only LOSO). "
              + (r"Its two-sided permutation tests are corrected with Holm across the 27 primary arms "
                 r"after taking the maximum over both tests and all three seeds. An undefined test does not "
                 r"pass. Ranges show estimable seeds; n.e. indicates none. " if full_loso else r"Dashes indicate untested arms. ")
              + r"C5 refers to "
              r"exclusion of singletons. "
              + mc_note
              + r"}\label{tab:qid-loso-outcomes}\end{table*}"]
    path.write_text("\n".join(lines)+"\n")


def build(share, tier2, output, mc_analysis=None, noise_results=None, full_loso=None, mc_replay=None):
    if mc_replay is not None and mc_analysis is None:
        raise ValueError("MC replay requires the matching MC scoring analysis")
    analysis = share / "runs/tier2_pythia/uncertainty_analysis"
    r1, trajectory, r3 = (_read(analysis / f) for f in ["r1_r2.json", "trajectories.json", "r3.json"])
    loso = _read(share / "runs/r4_exposure/loso_analysis/results.json")
    groups = load_groups(share / "data/arr/ds_critique_qidsplit_dev.jsonl")
    runs = discover_runs(tier2)
    audit = audit_inputs(tier2, runs, load_groups(share / "data/arr/ds_critique_qidsplit_train.jsonl"), groups)
    if audit != _read(analysis / "input_audit.json"):
        raise ValueError("Current inputs differ from the frozen audit")
    shapes = primary(r1["runs"], "R1/R2")
    stability = primary(trajectory["runs"], "C3")
    curves = primary(trajectory["curves"], "epochs")
    error = primary(r3["runs"], "R3")
    cs = {r["condition"]: r for r in r3["conditions"]}
    main = {(r.condition, r.seed): r for r in runs if r.family == "main"}
    if any(set(data) != set(main) for data in (shapes, stability, curves, error)) or len(main) != 81:
        raise ValueError("The primary analyses have different or incomplete run sets")
    _, loso_groups = audit_data(share / "data/arr/r4_exposure")
    src = {}
    for record in loso["runs"]:
        evaluation = record["evaluation"]
        g = loso_groups[evaluation]
        arrays = prepare_listwise_arrays(g, _records(share / record["prediction_path"], g))
        candidate = risk_coverage_curve(arrays, seed=record["seed"])
        np.testing.assert_allclose(candidate["normalised_aurc_gain"], record["candidate_aurc_gain"], atol=1e-10)
        src[evaluation, record["construction"], record["seed"]] = {**record, "candidate_aurc":candidate["aurc_width"]}
    if len(src) != 12 or not all(len(g.candidates) == 12 for g in groups):
        raise ValueError("LOSO family or QID group size differs from the original protocol")
    if full_loso is not None:
        extension = _read(full_loso)
        if extension.get("status") != "complete" or extension.get("protocol") != "full-27-zero-gpt4-loso-v1":
            raise ValueError("Missing complete extended LOSO family")
        extended = {(r["evaluation"],r["condition"],r["seed"]):r for r in extension["runs"]}
        expected = {(e,c,s) for e in loso_groups for c,s in main}
        if set(extended)!=expected or len(extension["runs"])!=len(expected):
            raise ValueError("Extended LOSO table has missing or repeated observations")
        for (evaluation,construction,seed),old in src.items():
            arm = "baseline" if construction=="shared" else "independent"
            new = extended[evaluation,"listnet/"+arm,seed]
            for metric in ("partial_rho","between_p","within_p"):
                if old[metric] != new[metric]:
                    raise ValueError(f"Original test differs in extended family: {evaluation}/{arm}/{seed}/{metric}")
        src, loso = extended, extension
    per_seed, table = [], []
    for condition in sorted(cs):
        rows = []
        construction = condition if full_loso else {"listnet/baseline":"shared", "listnet/independent":"independent"}.get(condition)
        for seed in SEEDS:
            k = condition, seed
            final = _read(share / "runs/tier2_pythia/cril_logs" / main[k].name / "_final.json")
            if final != main[k].final:
                raise ValueError(f"Local and shared manifests differ: {k}")
            v = final["final_validation"]
            if v["tie_aware_ndcg_at_5"] != shapes[k]["ndcg_at_5"]:
                raise ValueError(f"Archived NDCG differs: {k}")
            row = {"condition": condition, "seed": seed, "ndcg": v["tie_aware_ndcg_at_5"],
                   "random_ndcg": v["random_ndcg_at_5"], "pr": shapes[k]["participation_ratio"],
                   "pr_min_epoch": min(e["participation_ratio"] for e in curves[k]["epochs"]),
                   "js": shapes[k]["js_normalised"], "c3": stability[k]["c3_spearman"],
                   "candidate_aurc": error[k]["candidate_risk_coverage"]["aurc_width"],
                   "qid_partial_rho": error[k]["partial_rho"], "qid_between_p": error[k]["between_p"],
                   "qid_within_p": error[k]["within_p"], "qid_candidate_gain": error[k]["candidate_aurc_gain"],
                   "qid_group_gain": error[k]["group_aurc_gain"]}
            for evaluation in ["source_only","qid_and_source"]:
                l = src[evaluation, construction, seed] if construction else {}
                for metric in ["partial_rho","between_p","within_p","candidate_aurc","candidate_aurc_gain","group_aurc_gain"]:
                    row[evaluation+"_"+metric.replace("partial_rho","rho")] = l.get(metric)
            rows.append(row)
        per_seed.extend(rows)
        base = {"condition": condition, "n_seeds": len(rows), "random_ndcg": rows[0]["random_ndcg"]}
        if len({r["random_ndcg"] for r in rows}) != 1:
            raise ValueError("Random baseline changed across seeds")
        for metric in ["ndcg","pr","js","c3","candidate_aurc","qid_partial_rho"]:
            base.update(range_fields([r[metric] for r in rows],metric))
        c3_ok = sum(r["c3"] > -0.9 for r in rows)
        base.update(c1_all_3="pass" if min(r["pr"] for r in rows)>1.5 else "fail",
                    c1_min_across_epochs_and_seeds=min(r["pr_min_epoch"] for r in rows),
                    c2="threshold_unspecified", c3_seeds_passing=c3_ok,
                    c3_status={0:"fail",3:"pass"}.get(c3_ok,"mixed"),
                    c5_qid="pass" if r3["singleton_groups"] == 0 else "check",
                    qid_holm_p=cs[condition]["holm_p"], qid_both_nulls_pass=cs[condition]["passes_both_nulls_after_holm"])
        for evaluation in ["source_only","qid_and_source"]:
            summary = loso["summary"][evaluation]["conditions"].get(construction)
            for metric in ["rho","between_p","within_p","candidate_aurc","candidate_aurc_gain","group_aurc_gain"]:
                key = evaluation+"_"+metric
                values = [r[key] for r in rows if r[key] is not None and np.isfinite(r[key])]
                base.update(range_fields(values,key) if values else
                            {key+"_"+stat:None for stat in ("mean","min","max")})
                if metric=="rho" and full_loso:
                    base[evaluation+"_estimable_seeds"]=len(values)
            base[evaluation+"_holm_p"] = summary["holm_p"] if summary else None
        summary = loso["summary"]["source_only"]["conditions"].get(construction)
        base["c4_loso"] = ("pass" if summary["passes_c4"] else "fail") if summary else "not_run"
        table.append(base)
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "table3.csv",table)
    _write_csv(output / "table3_by_seed.csv",per_seed)
    mc = mc_supplement(mc_analysis, output, mc_replay) if mc_analysis is not None else None
    result = {"qid_validation_fingerprint": audit["validation_fingerprint"],
              "qid_random_ndcg": table[0]["random_ndcg"], "rows": table, "seeds": list(SEEDS)}
    if mc is not None:
        result["mc_dropout"] = mc
    write_json(output / "table3.json", result)
    tex(table, output / "table3.tex", mc, full_loso is not None)
    quality_figure(per_seed, output)
    shape_figure_and_readouts(curves,output)
    scale_figure(output)
    published_provenance_table(share, output)
    if noise_results is not None:
        target_noise_table(noise_results, output)
    if full_loso is not None:
        all_candidate_risk_curves(extension, output)
        focal_risk_curves(extension["runs"], mc_analysis, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("share","tier2","output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--mc-analysis", type=Path, help="Add the separate MC dropout scoring analysis.")
    parser.add_argument("--mc-replay", type=Path, help="Use the matched 50-epoch dropout/results.json for MC C3.")
    parser.add_argument("--noise-results", type=Path, help="Add the completed target-noise control table.")
    parser.add_argument("--full-loso", type=Path, help="Complete 27-condition zero-exposure LOSO aggregate.")
    args = parser.parse_args()
    build(args.share,args.tier2,args.output,args.mc_analysis,args.noise_results,args.full_loso,args.mc_replay)
