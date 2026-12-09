"""Compare the three shared ListNet Mistral runs with their Pythia QID references."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import spearmanr

from scripts.analyze_full_loso import measure
from scripts.analyze_tier2_uncertainty import SEEDS, _arrays, _target, load_prediction_matrices, r2_diversity
from src.arr.data import load_groups
from src.arr.metrics import evaluate_predictions
from src.arr.utils import stable_hash, write_json


def read(path):
    return json.loads(path.read_text())


def reference(root, analysis):
    inputs = {f:read(analysis/f) for f in ("r1_r2.json","trajectories.json","r3.json","input_audit.json")}
    def select(rows):
        chosen = [r for r in rows if r["condition"] == "listnet/baseline" and r["family"] == "main"]
        if sorted(r["seed"] for r in chosen) != list(SEEDS):
            raise ValueError("Incomplete Pythia reference")
        return {r["seed"]:r for r in chosen}
    shape = select(inputs["r1_r2.json"]["runs"])
    curves = select(inputs["trajectories.json"]["curves"])
    stability = select(inputs["trajectories.json"]["runs"])
    raw = select(inputs["r3.json"]["runs"])
    runs = []
    for seed in SEEDS:
        runs.append(dict(model="EleutherAI/pythia-70m",seed=seed,ndcg=shape[seed]["ndcg_at_5"],
            pr=shape[seed]["participation_ratio"],js=shape[seed]["js_normalised"],
            width=shape[seed]["probability_width"],c3=stability[seed]["c3_spearman"],
            min_pr=min(e["participation_ratio"] for e in curves[seed]["epochs"]),
            qid_rho=raw[seed]["partial_rho"],epochs=curves[seed]["epochs"]))
    write_json(root/"reference_70m.json",dict(runs=runs,
        validation_fingerprint=inputs["input_audit.json"]["validation_fingerprint"],
        sources_sha256={f:hashlib.sha256((analysis/f).read_bytes()).hexdigest() for f in inputs}))


def comparison_table(root, reference_runs, mistral_runs):
    def format_number(value, field):
        if field not in ("width", "js"):
            return f"{value:.3f}"
        mantissa, _, exponent = f"{value:.3g}".partition("e")
        return rf"{mantissa}\times10^{{{int(exponent)}}}" if exponent else mantissa

    fields = (
        ("ndcg", "NDCG@5"), ("pr", "Centred PR"),
        ("js", r"$10^3\,\mathrm{JS}/\log 12$"), ("width", "Mean candidate width"),
        ("c3", r"C3 Spearman $\rho$"),
    )
    lines = [r"\begin{tabular}{lrr}\hline",
             r"Shared ListNet, QID holdout & Pythia-70M & Mistral-7B \\\hline"]
    for field, label in fields:
        cells = [label]
        for runs in (reference_runs, mistral_runs):
            values = [r[field] for r in runs]
            if any(v is None for v in values):
                cells.append("undefined")
                continue
            arr = np.asarray(values) * (1000 if field == "js" else 1)
            avg, low, high = (format_number(v, field) for v in (arr.mean(), arr.min(), arr.max()))
            cells.append(rf"${avg}\;[{low}, {high}]$")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\hline\multicolumn{3}{l}{Mean [minimum, maximum] over three training seeds.}\end{tabular}"]
    (root / "scale_row.tex").write_text("\n".join(lines) + "\n")


def analyze(root, validation):
    protocol = yaml.safe_load((root/"protocol.yaml").read_text())
    ref = read(root/"reference_70m.json")
    if hashlib.sha256(validation.read_bytes()).hexdigest() != protocol["validation_sha256"]:
        raise ValueError("Incorrect QID holdout")
    groups = load_groups(validation)
    if len(groups) != 54 or ref["validation_fingerprint"] != groups[0].data_fingerprint:
        raise ValueError("Reference and Mistral validation cohorts differ")
    _,targets = _target(groups)
    runs = []
    for seed in SEEDS:
        folder = root/"models"/f"seed{seed}"
        final = read(folder/"_final.json")
        config = read(folder/"resolved_config.json")
        if (final["status"],final["epochs_completed"],final["optimizer_updates"],final["loss"],final["arm"],
            final["global_seed"],final["validation_fingerprint"],final["model"],final["revision"]) != (
            "complete",50,1350,"listnet","baseline",seed,groups[0].data_fingerprint,protocol["model"],protocol["revision"]):
            raise ValueError(f"Incomplete or inconsistent scale run {seed}")
        if (any(config.get(k)!=v for k,v in protocol.items())
                or final["config_fingerprint"] != stable_hash("arr-full-mistral-7b-v1",config)
                or final["verified_reload_max_raw_score_difference"] > 1e-5):
            raise ValueError(f"Unverified configuration or final predictions for {seed}")
        history = read(folder/"history.json")
        if [r["epoch"] for r in history] != list(range(1,51)):
            raise ValueError(f"Incomplete epoch history for {seed}")
        epochs = []
        for row in history:
            path = folder / row["prediction_file"]
            records, _, probability = load_prediction_matrices(path,groups,groups[0].data_fingerprint)
            if any((r.model_name,r.model_revision,r.seed)!=(protocol["model"],protocol["revision"],seed) for r in records):
                raise ValueError(f"Inconsistent per-candidate provenance in {path}")
            quality = evaluate_predictions(groups,records)["aggregate"]
            if not np.isclose(quality["tie_aware_ndcg_at_5"], row["validation"]["tie_aware_ndcg_at_5"],
                              rtol=0, atol=1e-12):
                raise ValueError(f"Saved ranking quality differs in {path}")
            metrics = r2_diversity(_arrays(groups,probability,targets))
            epochs.append(dict(epoch=row["epoch"],ndcg=quality["tie_aware_ndcg_at_5"],**metrics,
                               prediction_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        trend = spearmanr([v["epoch"] for v in epochs],[v["probability_width"] for v in epochs]).statistic
        secondary = measure(records,groups,probability,seed,dict(bootstrap_samples=3000,permutations_per_null=2000))
        runs.append(dict(model=protocol["model"],seed=seed,trainable_parameters=final["trainable_parameters"],
            ndcg=epochs[-1]["ndcg"],pr=epochs[-1]["participation_ratio"],js=epochs[-1]["js_normalised"],
            width=epochs[-1]["probability_width"],min_pr=min(v["participation_ratio"] for v in epochs),
            c3=float(trend) if np.isfinite(trend) else None,qid_rho=secondary["partial_rho"],
            qid_statistics=secondary,epochs=epochs))
    fields = ("model","seed","ndcg","pr","js","width","min_pr","c3","qid_rho")
    combined = ref["runs"] + runs
    with (root/"scale_row_by_seed.csv").open("w") as handle:
        writer = csv.DictWriter(handle,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(combined)
    comparison_table(root, ref["runs"], runs)
    write_json(root/"results.json",dict(status="complete",seeds=list(SEEDS),
        scope="One shared ListNet configuration at each scale, trained and evaluated on the matched QID splits.",
        qid_error_tests="Descriptive at 7B; this is a QID holdout and cannot establish source-only C4.",
        reference=ref["runs"],runs=runs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("reference","analyze"))
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--input",type=Path,required=True)
    args = parser.parse_args()
    if args.action == "reference":
        reference(args.root,args.input)
    else:
        analyze(args.root,args.input)
