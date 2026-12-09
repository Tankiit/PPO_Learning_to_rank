"""Collect only verified scientific outputs of the December CRIL extension."""
import argparse
import csv
import hashlib
import io
import json
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path("runs/paper_completion_20261208")
PROJECT = Path("/home/cril/bailleux/PPO_Learning_to_rank_arr")
SHARE = Path("/media/data/share/PPO_Learning_to_rank/ARR_Oct_2026_experiments")


def read(path):
    return json.loads(path.read_text())


def compare_replayed_epoch(scale):
    """Audit the first full epoch that the scalar-head checkpoint fix had to replay."""
    from src.arr.utils import write_json

    original = scale / "attempts/first_checkpoint/seed42"
    replay = scale / "models/seed42"
    result = scale / "epoch1_replay_check.json"
    marker = replay / "checkpoints/epoch_0001/complete.json"
    if result.exists() or not marker.is_file():
        return
    before = read(original / "history.json")[0]
    after = read(marker)["history"][0]
    if read(original / "resolved_config.json") != read(replay / "resolved_config.json"):
        raise ValueError("The first-epoch replay used a different configuration")
    if before["optimizer_updates"] != 27 or after["optimizer_updates"] != 27:
        raise ValueError("The first-epoch replay has a different number of updates")
    original_preds = original / before["prediction_file"]
    new_preds = replay / after["prediction_file"]
    groups = set()
    keys = set()
    changed_records = 0
    max_error = 0.0
    count = 0
    with original_preds.open() as first, new_preds.open() as second:
        for line_a, line_b in zip(first, second, strict=True):
            a, b = json.loads(line_a), json.loads(line_b)
            id_a = (a["group_id"], a["candidate_id"], a["data_fingerprint"])
            id_b = (b["group_id"], b["candidate_id"], b["data_fingerprint"])
            if id_a != id_b or id_a in keys:
                raise ValueError("Candidate or cohort mismatch in first-epoch replay")
            keys.add(id_a)
            groups.add(a["group_id"])
            a.pop("inference_ms")
            b.pop("inference_ms")
            changed_records += int(a != b)
            for x, y in zip(a["metadata"]["raw_head_scores"], b["metadata"]["raw_head_scores"], strict=True):
                max_error = max(max_error, abs(x - y))
                count += 1
    if (len(groups), len(keys), count) != (54, 648, 3240):
        raise ValueError("The first-epoch replay does not cover the expected candidates and heads")
    metrics = {k: abs(v - after["validation"][k]) for k, v in before["validation"].items()}
    write_json(result, dict(seed=42, epoch=1, optimizer_updates=27, groups=len(groups), candidates=len(keys),
        raw_scores=count, max_abs_raw_score_difference=max_error, records_changed_excluding_latency=changed_records,
        max_abs_validation_metric_difference=max(metrics.values()), validation_metric_abs_differences=metrics,
        ranking_loss_difference=after["ranking_loss"] - before["ranking_loss"],
        max_gradient_norm_difference=after["gradient_norm_max"] - before["gradient_norm_max"],
        source_files_sha256={str(p.relative_to(scale)):hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in (original_preds, new_preds, marker)}))


def inventory(root):
    paths = set()
    def keep(*items):
        paths.update(str(p.relative_to(root)) for p in items if p.is_file())

    loso = root/"loso_full"
    train_count = scored_count = stat_count = 0
    with (loso/"cells.tsv").open() as f:
        cells = list(csv.DictReader(f,delimiter="\t"))
    for cell in cells:
        seed,loss,arm = int(cell["global_seed"]),cell["loss"],cell["arm"]
        base = loso/"models"/loss/arm/f"seed{seed}"
        independent = arm.startswith("independent")
        members = [base/f"member_{i}_seed{seed+i}" for i in range(5)] if independent else [base]
        for folder in members:
            if (folder/"_final.json").is_file():
                final = read(folder/"_final.json")
                if final["status"]=="complete" and final["optimizer_updates"]==1350:
                    train_count+=1
                    keep(folder/"_final.json", folder/"verification.json", folder/"resolved_config.json")
        evaluated = [base/suffix for suffix in (
            ("gpt4_loso_ensemble","gpt4_ensemble") if independent else ("gpt4_loso","gpt4_holdout"))]
        if independent:
            keep(base/"ensemble/_final.json")
        for folder in evaluated+([m/s for m in members for s in ("gpt4_loso","gpt4_holdout")] if independent else []):
            manifest = folder/"_final.json"
            if manifest.is_file():
                keep(manifest, folder/read(manifest)["prediction_file"])
        scored_count+=int(all((f/"_final.json").is_file() for f in evaluated))
        stat = loso/"stats"/loss/arm/f"seed{seed}.json"
        if stat.is_file():
            keep(stat)
            stat_count+=1
    keep(loso/"results.json")
    scale = root/"scale_mistral7b"
    keep(scale/"pilot/pilot.json",scale/"checkpoint_probe/checkpoint_probe.json",
         scale/"checkpoint_smoke_results/_final.json")
    models={}
    for seed in (42,123,777):
        folder = scale/"models"/f"seed{seed}"
        run = folder/"run_manifest.json"
        m = read(run) if run.is_file() else {}
        models[str(seed)] = dict(status=m.get("status","pending"),epochs=m.get("epochs_completed",0))
        markers=sorted((folder/"checkpoints").glob("epoch_*/complete.json"))
        models[str(seed)]["checkpoint_epoch"]=int(markers[-1].parent.name.split("_")[1]) if markers else 0
        for epoch in (1,10,25,50):
            marker=folder/"checkpoints"/f"epoch_{epoch:04d}"/"complete.json"
            if marker.is_file():
                keep(marker, folder/f"validation_predictions_epoch_{epoch-1}.jsonl", folder/"resolved_config.json")
        if (folder/"_final.json").is_file():
            keep(folder/"_final.json", run, folder/"history.json", folder/"resolved_config.json")
            for row in read(folder/"history.json"):
                keep(folder/row["prediction_file"])
    keep(scale/"scale_row.tex",scale/"scale_row_by_seed.csv",scale/"results.json")
    return dict(files=sorted(paths),loso_training_complete=train_count,loso_cells_scored=scored_count,
                loso_cells_analyzed=stat_count,loso_complete=(loso/"results.json").is_file(),
                scale_pilot_complete=(scale/"pilot/pilot.json").is_file(),scale_runs=models,
                scale_complete=all((scale/f).is_file() for f in ("scale_row.tex","scale_row_by_seed.csv","results.json")))


def progress_report(snapshot):
    from statistics import mean
    from src.arr.utils import _atomic_text
    loso,scale = ROOT/"loso_full",ROOT/"scale_mistral7b"
    lines=["# État expérimental de Shape Without Scale","",
           f"Vérification du {snapshot['checked_at']} (Europe/Paris).","",
           "## Tableau 3 avec GPT-4 exclu de l’entraînement","",
           f"{snapshot['loso_training_complete']} des 135 nouveaux entraînements sont terminés. "
           f"{snapshot['loso_cells_scored']} des 75 nouveaux couples configuration–graine ont "
           f"leurs deux évaluations. Les statistiques sont disponibles pour {snapshot['loso_cells_analyzed']} "
           "de ces couples. Les six couples ListNet antérieurs ont été réutilisés.",""]
    arms={f.parent for f in (loso/"stats").glob("*/*/seed*.json")}
    complete_arms=sum(all((a/f"seed{s}.json").is_file() for s in (42,123,777)) for a in arms)
    fields = ("condition", "seed", "evaluation", "groups", "rankable_groups", "partial_rho", "between_p",
              "within_p", "candidate_aurc", "candidate_aurc_gain", "group_aurc_gain",
              "centred_participation_ratio", "js_div_log_c", "origin", "prediction_sha256")
    csv_text = io.StringIO(newline="")
    writer = csv.DictWriter(csv_text, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for arm in sorted(arms):
        for seed in (42, 123, 777):
            stat = arm / f"seed{seed}.json"
            if stat.is_file():
                writer.writerows(read(stat)["runs"])
    _atomic_text(loso / "measurements_by_seed.csv", csv_text.getvalue())
    lines += [f"{complete_arms}/27 configurations disposent de leurs trois graines avec les deux tests de permutation. "
              "[Mesures disponibles par population et par graine](loso_full/measurements_by_seed.csv)",""]
    lines += ["Pour C2, le tableau publie la JS normalisée, avec la mention « seuil non défini ». "
              "[Mesures QID aux trois graines](tables/table3_by_seed.csv)",""]
    stats=list((loso/"stats/mse/independent").glob("seed*.json"))
    if len(stats)==3:
        rows=sorted((r for f in stats for r in read(f)["runs"] if r["evaluation"]=="source_only"),key=lambda r:r["seed"])
        lines += ["**MSE indépendant, évaluation de provenance seule.**","",
                  "| Graine | ρ partiel | p interquestions | p intraquestion | Gain AURC candidat |",
                  "|---:|---:|---:|---:|---:|"]
        for r in rows:
            numbers=[f"{r[k]:.4f}" if r[k] is not None else "indéfini" for k in
                     ("partial_rho","between_p","within_p","candidate_aurc_gain")]
            lines.append("| "+" | ".join([str(r["seed"])]+numbers)+" |")
        lines.append("")
    if (ROOT / "tables_full/fig4_loso_risk_coverage_by_seed.csv").is_file():
        lines += ["Les courbes d’abstention des quatre constructions discutées aux §7.4–7.7 sont prêtes. "
                  "[Figure 4](tables_full/fig4_loso_risk_coverage.pdf) · "
                  "[AURC aux trois graines](tables_full/fig4_loso_risk_coverage_by_seed.csv)",""]
    if (ROOT/"tables_full/verified.json").is_file():
        res=read(loso/"results.json")
        for key,label in (("source_only","Provenance seule"),("qid_and_source","Questions et provenance nouvelles")):
            passing=[k for k,v in res["summary"][key]["conditions"].items() if v["passes_c4"]]
            lines.append(f"{label}. {len(passing)}/27 configurations passent C4 aux trois graines après Holm."
                         +(" "+", ".join(passing)+"." if passing else ""))
        lines += ["","[Tableau 3](tables_full/table3.tex) · [Lignes par graine](tables_full/table3_by_seed.csv) · "
                  "[Courbes de risque des 27 configurations](tables_full/fig4_loso_candidate_by_arm.pdf)",""]
    lines += ["## Mistral-7B-v0.3 de base en affinage complet",""]
    if snapshot["scale_pilot_complete"]:
        pilot=read(scale/"pilot/pilot.json")
        lines.append(f"Pilote réussi sur deux H100. {pilot['trainable_parameters']:,} paramètres entraînables. "
                     f"Pic mémoire allouée de {max(d['peak_allocated_bytes'] for d in pilot['gpus'])/2**30:.1f} Gio "
                     f"pour le pas de huit questions à {pilot['max_length']} tokens par candidat.")
    else:
        lines.append("Le pilote GPU attend son résultat.")
    probe=scale/"checkpoint_probe/checkpoint_probe.json"
    if probe.is_file():
        check=read(probe)
        lines+=["",f"Le test de reprise à taille réelle a vérifié {check['raw_scores_checked']} logits "
                f"après relecture des poids et de l’état AdamW. L’écart maximal vaut {check['max_abs_logit_difference']:.3g}."]
    elif (scale/"checkpoint_probe_job.id").is_file():
        lines+=["","La campagne corrigée dépend du test de sauvegarde et reprise sur les deux H100."]
    if (scale/"epoch1_replay_check.json").is_file():
        replay=read(scale/"epoch1_replay_check.json")
        lines+=["",f"La première époque rejouée sur la graine 42 donne un écart maximal de "
                f"{replay['max_abs_raw_score_difference']:.3g} sur {replay['raw_scores']} logits. "
                "[Comparaison avec le premier essai](scale_mistral7b/epoch1_replay_check.json)"]
    lines += ["","| Graine | Époques achevées sur 50 | Dernier checkpoint validé | Statut du modèle |","|---:|---:|---:|---|"]
    labels={"pending":"en attente du manifeste","running":"en cours","complete":"terminé"}
    task_states={v.split("|")[0]:v.split("|")[1] for v in snapshot["slurm"] if "|" in v}
    terminal_issues=("FAILED","OUT_OF_MEMORY","NODE_FAIL","TIMEOUT","CANCELLED","PREEMPTED","BOOT_FAIL","DEADLINE")
    for i,seed in enumerate(("42","123","777")):
        info=snapshot["scale_runs"][seed]
        state=task_states.get(snapshot["jobs"]["scale_mistral7b/training_job"]+f"_{i}","")
        status=state if state.startswith(terminal_issues) else labels.get(info["status"],info["status"])
        if state=="RUNNING" and info["status"]=="pending":
            status="démarrage sur GPU"
        lines.append(f"| {seed} | {info['epochs']} | {info.get('checkpoint_epoch',0)} | {status} |")
    issues=[f"{job} ({state})" for job,state in task_states.items() if state.startswith(terminal_issues)]
    if issues:
        lines+=["","**Tâches signalées par Slurm**. "+", ".join(issues)+"."]
    if (scale/"verified.json").is_file():
        res=read(scale/"results.json")
        lines += ["","| Modèle partagé ListNet | NDCG@5 | PR centré | JS/log(12) | C3 |",
                  "|---|---:|---:|---:|---:|"]
        for label,rows in (("Pythia-70M",res["reference"]),("Mistral-7B",res["runs"])):
            vals=[]
            for key in ("ndcg","pr","js","c3"):
                xs=[r[key] for r in rows]
                vals.append(f"{mean(xs):.5g} [{min(xs):.5g}, {max(xs):.5g}]" if None not in xs else "indéfini")
            lines.append("| "+" | ".join([label]+vals)+" |")
        lines += ["","Moyennes et étendues sur trois graines. [Comparaison détaillée](scale_mistral7b/results.json)"]
    lines += ["","[État Slurm](completion_status.json) · [Annexe E](dropout_analysis/appendix_e.tex) · "
              "[Annexe F](appendix_f/appendix_f.tex) · "
              "[Bilan des autres expériences](bilan.md)"]
    _atomic_text(ROOT/"etat_experimental.md","\n".join(lines)+"\n")


def refresh():
    from zoneinfo import ZoneInfo
    from src.arr.utils import write_json
    remote=PROJECT/ROOT
    command=shlex.join(["/usr/bin/python3",
                        str(remote/"collect_paper_completion.py"),"--inventory",str(remote)])
    ssh=["ssh","-o","BatchMode=yes","-o","ConnectTimeout=12","clustercril"]
    snapshot=json.loads(subprocess.check_output(ssh+[command],text=True,timeout=120))
    paths=snapshot.pop("files")
    if any(Path(p).is_absolute() or ".." in Path(p).parts for p in paths):
        raise ValueError("Invalid path in remote campaign outputs")
    missing=[p for p in paths if not (ROOT/p).is_file()]
    if missing:
        subprocess.run(["rsync","-rt","--ignore-existing","--files-from=-",
                        f"clustercril:{remote}/",str(ROOT)+"/"],
                       input="\n".join(missing)+"\n",text=True,check=True,timeout=1800)
    if any(not (ROOT/p).is_file() for p in paths):
        raise ValueError("Failed to collect an advertised final artifact")
    compare_replayed_epoch(ROOT / "scale_mistral7b")
    jobs = {p.parent.name+"/"+p.stem:p.read_text().strip() for p in sorted(ROOT.glob("*/*job.id"))
            if p.parent.name in ("loso_full","scale_mistral7b") and p.name!="checkpoint_test_job.id"}
    ids = ",".join(jobs.values())
    query = shlex.join(["sacct","-X","-n","-P","-j",ids,"--format=JobID,State,ExitCode,Elapsed,NodeList"])
    accounting=subprocess.check_output(ssh+["ssh nodec000 "+shlex.quote(query)],text=True,timeout=60).splitlines()
    snapshot.update(jobs=jobs,slurm=accounting)
    snapshot["checked_at"]=datetime.now(ZoneInfo("Europe/Paris")).isoformat(timespec="seconds")
    write_json(ROOT/"completion_status.json",snapshot)
    if snapshot["loso_complete"] and not (ROOT/"tables_full"/"verified.json").is_file():
        from scripts.build_tables import build
        out=ROOT/"tables_full"
        result=read(ROOT/"loso_full/results.json")
        for row in result["runs"]:
            base=ROOT/"loso_full" if row["origin"]=="extension" else Path("runs/r4_exposure/loso")
            path=base/row["prediction_path"]
            if hashlib.sha256(path.read_bytes()).hexdigest()!=row["prediction_sha256"]:
                raise ValueError(f"Different raw predictions for {path}")
        build(SHARE,Path("runs/tier2_pythia"),out,ROOT/"dropout_analysis",
              ROOT/"noise/paired_noise_results.json",ROOT/"loso_full/results.json")
        table=read(out/"table3.json")["rows"]
        if len(table)!=27 or any(r["c4_loso"]=="not_run" for r in table):
            raise ValueError("The completed Table 3 has missing source-only results")
        write_json(out/"verified.json",dict(status="complete",primary_conditions=27,checked_prediction_sets=len(result["runs"])))
    if snapshot["scale_complete"] and not (ROOT/"scale_mistral7b"/"verified.json").is_file():
        folder=ROOT/"scale_mistral7b"
        result=read(folder/"results.json")
        for artifact in ("scale_row.tex", "scale_row_by_seed.csv"):
            if not (folder / artifact).stat().st_size:
                raise ValueError(f"Missing comparison table: {artifact}")
        for run in result["runs"]:
            base=folder/"models"/f"seed{run['seed']}"
            for epoch in run["epochs"]:
                pred=base/f"validation_predictions_epoch_{epoch['epoch']-1}.jsonl"
                if hashlib.sha256(pred.read_bytes()).hexdigest()!=epoch["prediction_sha256"]:
                    raise ValueError(f"Different raw predictions for {pred}")
        if len(result["runs"])!=3 or sum(len(r["epochs"]) for r in result["runs"])!=150:
            raise ValueError("The scale comparison is incomplete")
        write_json(folder/"verified.json",dict(status="complete",checked_epoch_prediction_sets=150))
    done=(ROOT/"tables_full/verified.json").is_file() and (ROOT/"scale_mistral7b/verified.json").is_file()
    progress_report(snapshot)
    print(snapshot["checked_at"],"new fits",snapshot["loso_training_complete"],"/135; cells scored",
          snapshot["loso_cells_scored"],"/75; Mistral",snapshot["scale_runs"],"verified",done,flush=True)
    return done


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory",type=Path)
    parser.add_argument("--watch",action="store_true")
    args=parser.parse_args()
    if args.inventory:
        print(json.dumps(inventory(args.inventory)))
    elif args.watch:
        while True:
            attempt = subprocess.run([sys.executable,"-u","-m","scripts.collect_paper_completion"])
            if attempt.returncode:
                print(f"Collection exited with status {attempt.returncode}.",file=sys.stderr,flush=True)
            if (ROOT/"tables_full/verified.json").is_file() and (ROOT/"scale_mistral7b/verified.json").is_file():
                break
            time.sleep(240)
    else:
        refresh()
