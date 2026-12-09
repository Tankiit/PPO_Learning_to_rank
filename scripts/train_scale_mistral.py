"""Full-parameter two-GPU scale check using the Tier-2 ListNet model and data."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import time
from dataclasses import replace
from datetime import timedelta
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import yaml
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl, apply_activation_checkpointing, checkpoint_wrapper,
)
from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP, ShardedStateDictConfig,
                                    ShardingStrategy, StateDictType)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from transformers import get_scheduler
from transformers.models.mistral.modeling_mistral import MistralDecoderLayer

from src.arr.data import load_groups
from src.arr.metrics import evaluate_predictions
from src.arr.schema import validate_disjoint_splits
from src.arr.tier2_training import SharedRankingRewardModel, _prediction_records, _scatter_logits, grouped_loss
from src.arr.training import RankingBatchCollator, set_reproducible_seed
from src.arr.utils import read_jsonl, stable_hash, stable_seed, write_json, write_jsonl


def checked_config(args):
    settings = yaml.safe_load(args.config.read_text())
    ref = Path(settings["reference_config"])
    if hashlib.sha256(ref.read_bytes()).hexdigest() != settings["reference_config_sha256"]:
        raise ValueError("Reference training configuration differs")
    old = yaml.safe_load(ref.read_text())
    if args.model_path.name != settings["revision"] or args.seed not in old["experiment"]["seeds"]:
        raise ValueError("Unexpected Mistral revision or experiment seed")
    paths = {name: Path(old["data"][name]) for name in ("train", "validation")}
    for name, path in paths.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != settings[name + "_sha256"]:
            raise ValueError(f"{name} split differs from the original QID experiment")
    data = {k: load_groups(v) for k,v in paths.items()}
    validate_disjoint_splits(data)
    if [len(data[k]) for k in ("train", "validation")] != [216, 54] or any(
        len(g.candidates) != 12 for groups in data.values() for g in groups
    ):
        raise ValueError("Unexpected original QID cohort")
    config = {**old["training"], **settings, "model_name": settings["model"],
              "head_count": old["experiment"]["members"], "dropout": old["experiment"]["head_dropout"],
              "pooling": old["model"]["pooling"], "global_seed": args.seed, "construction": "shared"}
    return config, data


def make_model(path, config, device):
    set_reproducible_seed(config["global_seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    base = SharedRankingRewardModel(str(path), head_count=config["head_count"],
                                    dropout=config["dropout"], pooling=config["pooling"],
                                    feature_keep_fraction=1.0, torch_dtype=torch.float32)
    base.backbone.config.use_cache = False
    base.tokenizer.padding_side = "right"
    tokenizer = base.tokenizer
    count = sum(p.numel() for p in base.parameters())
    if not 7_000_000_000 <= count < 8_000_000_000 or any(
        not p.requires_grad or p.dtype != torch.float32 for p in base.parameters()
    ):
        raise ValueError(f"Expected a trainable full-precision 7B Mistral backbone and five heads, found {count}")
    model = FSDP(base, device_id=device, use_orig_params=True, limit_all_gathers=True,
                 sharding_strategy=ShardingStrategy.FULL_SHARD,
                 auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls={MistralDecoderLayer}))
    apply_activation_checkpointing(model, checkpoint_wrapper_fn=partial(
        checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
        check_fn=lambda module: isinstance(module, MistralDecoderLayer))
    return model, tokenizer, count


def train_update(model, optimizer, batches, indices, device, config):
    rank, world = dist.get_rank(), dist.get_world_size()
    if len(indices) != config["gradient_accumulation_steps"] or len(indices) % world:
        raise ValueError("An optimizer update must pool eight complete questions")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    local_indices = indices[rank::world]
    loss_total = torch.zeros((), device=device)
    for i in local_indices:
        scores, targets, mask = _scatter_logits(model, batches[i], device)
        loss, _ = grouped_loss(scores, targets, mask, loss_name=config["loss"])
        (loss / len(local_indices)).backward()
        loss_total += loss.detach()
    norm = model.clip_grad_norm_(config["max_grad_norm"])
    dist.all_reduce(loss_total)
    if not torch.isfinite(norm) or not torch.isfinite(loss_total):
        raise FloatingPointError("Nonfinite full-finetuning update")
    optimizer.step()
    return loss_total.item()/len(indices), norm.item()


class DistributedScorer(torch.nn.Module):
    """Run FSDP collectives in no-grad mode inside the legacy inference-mode scorer."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    @torch.inference_mode(False)
    @torch.no_grad()
    def forward(self, **encoded):
        return self.model(**encoded)


def evaluate(model, tokenizer, groups, config):
    if len(groups) % dist.get_world_size():
        raise ValueError("FSDP evaluation needs equal numbers of groups per rank")
    local = groups[dist.get_rank()::dist.get_world_size()]
    values = _prediction_records(DistributedScorer(model), tokenizer, local, config=config,
                                 training_seed=config["global_seed"])
    # The legacy helper labels its records with the Tier-2 model constant.
    # Supply the actual pretrained model before any predictions leave this process.
    values = [replace(r, model_name=config["model_name"]) for r in values]
    received = [None] * dist.get_world_size()
    dist.all_gather_object(received, values)
    index = {(r.group_id, r.candidate_id):r for part in received for r in part}
    expected = [(g.group_id,c.candidate_id) for g in groups for c in g.candidates]
    if len(expected) != len(index) or sum(map(len,received)) != len(expected):
        raise ValueError("Distributed prediction keys are incomplete or duplicated")
    return [index[k] for k in expected]


def pilot(model, tokenizer, count, optimizer, batches, data, config, output, device):
    ids = sorted(range(len(batches)), key=lambda i:batches[i]["encoded"]["input_ids"].shape[1], reverse=True)[:8]
    # A full-length masked batch exercises the maximum supported context at every microstep.
    for i in ids:
        enc = batches[i]["encoded"]
        width = config["max_length"] - enc["input_ids"].shape[1]
        for key, tensor in enc.items():
            enc[key] = torch.nn.functional.pad(tensor, (0,width), value=tokenizer.pad_token_id if key=="input_ids" else 0)
    probe_groups = [data["train"][i] for i in ids[:2]]
    before = evaluate(model, tokenizer, probe_groups, config)
    probe_name, param = next((name,p) for name,p in model.named_parameters()
                            if "backbone" in name and ("self_attn" in name or ".mlp." in name)
                            and name.endswith(".weight") and p.numel() >= 4096)
    initial = param.detach().reshape(-1)[:4096].clone()
    torch.cuda.synchronize()
    start = time.perf_counter()
    cost, norm = train_update(model, optimizer, batches, ids, device, config)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    change = (param.detach().reshape(-1)[:4096]-initial).abs().max().item()
    after = evaluate(model, tokenizer, probe_groups, config)
    diff = max(abs(a-b) for r,s in zip(before,after,strict=True) for a,b in
               zip(r.metadata["raw_head_scores"],s.metadata["raw_head_scores"],strict=True))
    local = dict(rank=dist.get_rank(), gpu=torch.cuda.get_device_name(device),
                 total_bytes=torch.cuda.get_device_properties(device).total_memory,
                 peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                 peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                 probe_parameter=probe_name, max_backbone_weight_change=change, seconds=elapsed)
    diagnostics = [None]*dist.get_world_size()
    dist.all_gather_object(diagnostics,local)
    if not all(d["max_backbone_weight_change"]>0 for d in diagnostics) or not diff>0 or not norm>0:
        raise ValueError("Pilot failed to update the backbone or its predictions")
    if dist.get_rank()==0:
        write_json(output/"pilot.json", dict(status="complete",config=config,trainable_parameters=count,
                   questions=8,candidates=96,max_length=config["max_length"],optimizer_updates=1,
                   mean_loss=cost,gradient_norm=norm,max_raw_score_change=diff,gpus=diagnostics))


def checkpoint_directory(output, epoch):
    return output/"checkpoints"/f"epoch_{epoch:04d}"


def save_checkpoint(model, optimizer, scheduler, output, config, history, previous, fingerprint):
    epoch = len(history)
    directory = checkpoint_directory(output,epoch)
    directory.mkdir(parents=True,exist_ok=True)
    with FSDP.state_dict_type(model, StateDictType.SHARDED_STATE_DICT, ShardedStateDictConfig(offload_to_cpu=True)):
        # A scalar head bias has no local shard on rank one. The 2.5 high-level
        # get_model_state_dict helper queries its is_meta property and raises.
        weights = model.state_dict()
        dcp.save({"model":weights},checkpoint_id=directory/"model")
        del weights
    rank = dist.get_rank()
    if epoch < config["epochs"]:
        tmp = directory/f"optimizer_rank{rank}.tmp"
        torch.save({"optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),
                    "rank":rank,"fingerprint":fingerprint,"epoch":epoch},tmp)
        tmp.replace(directory/f"optimizer_rank{rank}.pt")
    dist.barrier()
    if rank == 0:
        write_json(directory/"complete.json",dict(epoch=epoch,config_fingerprint=fingerprint,
                   world_size=dist.get_world_size(),history=history))
        # Only retire our preceding checkpoint after the replacement is committed.
        if previous:
            old = checkpoint_directory(output,previous)
            marker = json.loads((old/"complete.json").read_text())
            if marker["config_fingerprint"] != fingerprint or marker["epoch"] != previous:
                raise ValueError(f"Incompatible previous checkpoint: {old}")
            for other_rank in range(dist.get_world_size()):
                (old/f"optimizer_rank{other_rank}.pt").unlink(missing_ok=True)
            if previous not in config["checkpoint_epochs"] and (old/"model").is_dir():
                shutil.rmtree(old/"model")
    dist.barrier()


def read_weights(model, directory):
    with FSDP.state_dict_type(model, StateDictType.SHARDED_STATE_DICT, ShardedStateDictConfig(offload_to_cpu=True)):
        state = {"model":model.state_dict()}
        dcp.load(state,checkpoint_id=directory/"model")
        model.load_state_dict(state["model"],strict=True)


def resume(model, optimizer, scheduler, output, config, fingerprint):
    markers = sorted((output/"checkpoints").glob("epoch_*/complete.json"))
    if not markers:
        return []
    directory = markers[-1].parent
    meta = json.loads(markers[-1].read_text())
    if (meta["config_fingerprint"] != fingerprint or meta["world_size"] != dist.get_world_size()
            or len(meta["history"]) != meta["epoch"]):
        raise ValueError(f"Incompatible resume marker: {directory}")
    read_weights(model,directory)
    if meta["epoch"] < config["epochs"]:
        rank = dist.get_rank()
        state = torch.load(directory/f"optimizer_rank{rank}.pt",map_location="cpu",weights_only=True)
        if (state["epoch"],state["rank"],state["fingerprint"]) != (meta["epoch"],rank,fingerprint):
            raise ValueError("Incompatible rank-local optimizer state")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
    return meta["history"]


def checkpoint_probe(model, tokenizer, count, optimizer, batches, data, config, output, device):
    """Round-trip the actual sharded backbone, its five scalar heads and its AdamW state."""
    trial = output/f"temporary_{os.environ['SLURM_JOB_ID']}"
    if dist.get_rank()==0:
        trial.mkdir(exist_ok=False)
    dist.barrier()
    scheduler = get_scheduler("constant",optimizer)
    loss,norm = train_update(model,optimizer,batches,list(range(8)),device,config)
    optimizer.zero_grad(set_to_none=True)
    sample = data["train"][:2]
    before = evaluate(model,tokenizer,sample,config)
    fingerprint = stable_hash("scale-checkpoint-probe",config)
    save_checkpoint(model,optimizer,scheduler,trial,config,[{"epoch":1}],0,fingerprint)
    old_steps = [v["step"].item() for v in optimizer.state.values() if "step" in v]
    optimizer.state.clear()
    with torch.no_grad():
        name, parameter = next((name,p) for name,p in model.named_parameters()
                               if "backbone" in name and p.numel()>=4096)
        expected_weight = parameter.detach().reshape(-1)[:4096].clone()
        parameter.reshape(-1)[:4096].add_(.125)
    history = resume(model,optimizer,scheduler,trial,config,fingerprint)
    torch.testing.assert_close(parameter.detach().reshape(-1)[:4096], expected_weight, rtol=0, atol=0)
    after = evaluate(model,tokenizer,sample,config)
    error = max(abs(a-b) for r,s in zip(before,after,strict=True) for a,b in
                zip(r.metadata["raw_head_scores"],s.metadata["raw_head_scores"],strict=True))
    restored_steps = [v["step"].item() for v in optimizer.state.values() if "step" in v]
    if history!=[{"epoch":1}] or not old_steps or old_steps!=restored_steps or not math.isfinite(error) or error>1e-5:
        raise ValueError(f"7B checkpoint round trip failed at {name}: max raw-logit error {error}")
    parts=[None]*dist.get_world_size()
    dist.all_gather_object(parts,dict(rank=dist.get_rank(),optimizer_tensors=len(old_steps),
                                     altered_parameter=name,restored_step=min(restored_steps)))
    if dist.get_rank()==0:
        write_json(output/"checkpoint_probe.json",dict(status="complete",revision=config["revision"],
            trainable_parameters=count,questions=8,optimizer_updates=1,mean_loss=loss,gradient_norm=norm,
            raw_scores_checked=sum(len(r.metadata["raw_head_scores"]) for r in after),
            max_abs_logit_difference=error,ranks=parts))
        shutil.rmtree(trial)
    dist.barrier()


def train(model, tokenizer, count, optimizer, batches, data, config, output, device):
    step_groups = config["gradient_accumulation_steps"]
    epochs = config["epochs"]
    if config["group_batch_size"] != 1 or len(batches) % step_groups:
        raise ValueError("Expected complete eight-question effective batches")
    updates_per_epoch = len(batches)//step_groups
    total_updates = epochs*updates_per_epoch
    warmup = max(1,round(total_updates*config["warmup_ratio"]))
    scheduler = get_scheduler("linear",optimizer,num_warmup_steps=warmup,num_training_steps=total_updates)
    fingerprint = stable_hash("arr-full-mistral-7b-v1",config)
    manifest = dict(status="running",model=config["model_name"],revision=config["revision"],config_fingerprint=fingerprint,
                    loss=config["loss"],arm=config["arm"],global_seed=config["global_seed"],trainable_parameters=count,
                    train_fingerprint=data["train"][0].data_fingerprint,validation_fingerprint=data["validation"][0].data_fingerprint,
                    train_groups=len(batches),validation_groups=len(data["validation"]),epochs_requested=epochs,
                    optimizer="FP32 fused AdamW",updates_per_epoch=updates_per_epoch,warmup_steps=warmup,
                    sharding="FSDP FULL_SHARD, two H100, activation checkpointing, native FP32",
                    epoch_rng="Tier-2 QID order; rank offset for independent dropout masks",
                    scientific_checkpoints=config["checkpoint_epochs"])
    final = output/"_final.json"
    if final.exists():
        existing = json.loads(final.read_text())
        if existing["config_fingerprint"] != fingerprint or existing["status"] != "complete":
            raise ValueError("Incompatible completed output")
        return
    resolved = output/"resolved_config.json"
    if resolved.exists() and json.loads(resolved.read_text()) != config:
        raise ValueError("Incompatible existing run")
    history = resume(model,optimizer,scheduler,output,config,fingerprint)
    previous_checkpoint = len(history)
    rank = dist.get_rank()
    if rank == 0:
        write_json(resolved,config)
        write_json(output/"run_manifest.json",{**manifest,"epochs_completed":len(history)})
    seed = config["global_seed"]
    for epoch_index in range(len(history),epochs):
        epoch = epoch_index+1
        torch.manual_seed((stable_seed("arr-tier2-epoch-rng-v1",seed,epoch_index)+rank)%(2**63-1))
        indices = list(range(len(batches)))
        random.Random(stable_seed("arr-tier2-epoch-order-v1",seed,epoch_index)).shuffle(indices)
        losses, norms = [], []
        started = time.perf_counter()
        for start in range(0,len(indices),step_groups):
            loss, norm = train_update(model,optimizer,batches,indices[start:start+step_groups],device,config)
            losses.append(loss)
            norms.append(norm)
            scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        records = evaluate(model,tokenizer,data["validation"],config)
        out = output/f"validation_predictions_epoch_{epoch_index}.jsonl"
        metric = evaluate_predictions(data["validation"],records)["aggregate"]
        row = dict(epoch=epoch,optimizer_updates=epoch*updates_per_epoch,ranking_loss=sum(losses)/len(losses),
                   gradient_norm_max=max(norms),validation=metric,prediction_file=out.name,
                   seconds=time.perf_counter()-started)
        # Rank zero is the single source of elapsed times in the durable history.
        values = [row if rank==0 else None]
        dist.broadcast_object_list(values,src=0)
        history.append(values[0])
        if rank == 0:
            write_jsonl(out,records)
            write_json(output/"history.json",history)
            write_json(output/"run_manifest.json",{**manifest,"epochs_completed":epoch,
                       "optimizer_updates":epoch*updates_per_epoch})
            print(f"seed={seed} epoch={epoch}/{epochs} loss={row['ranking_loss']:.6g} seconds={row['seconds']:.1f}",flush=True)
        if epoch % 5 == 0 or epoch in config["checkpoint_epochs"]:
            save_checkpoint(model,optimizer,scheduler,output,config,history,previous_checkpoint,fingerprint)
            previous_checkpoint = epoch
    if not all((checkpoint_directory(output,e)/"model"/".metadata").is_file() for e in config["checkpoint_epochs"]):
        raise ValueError("A scientific checkpoint is missing")
    read_weights(model,checkpoint_directory(output,epochs))
    rescored = evaluate(model,tokenizer,data["validation"],config)
    expected = list(read_jsonl(output/history[-1]["prediction_file"]))
    if len(expected)!=len(rescored):
        raise ValueError("Final verification has different candidate count")
    max_error = 0.0
    for a,b in zip(expected,rescored,strict=True):
        if (a["group_id"],a["candidate_id"],a["model_name"]) != (b.group_id,b.candidate_id,config["model_name"]):
            raise ValueError("Incompatible final verification keys")
        max_error = max(max_error,max(abs(x-y) for x,y in zip(a["metadata"]["raw_head_scores"],
                                                     b.metadata["raw_head_scores"],strict=True)))
    if not math.isfinite(max_error) or max_error>1e-5:
        raise ValueError(f"Reloaded final predictions differ by {max_error}")
    if rank == 0:
        final_data = {**manifest,"status":"complete","epochs_completed":len(history),"optimizer_updates":total_updates,
                      "final_validation":history[-1]["validation"],"final_prediction_file":history[-1]["prediction_file"],
                      "verified_reload_max_raw_score_difference":max_error}
        write_json(output/"run_manifest.json",final_data)
        write_json(final,final_data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--checkpoint-probe", action="store_true")
    args = parser.parse_args()
    config, data = checked_config(args)
    if not args.pilot and not args.checkpoint_probe:
        pilot_record = json.loads((args.output.parent.parent/"pilot"/"pilot.json").read_text())
        io_record = json.loads((args.output.parent.parent/"checkpoint_probe"/"checkpoint_probe.json").read_text())
        pilot_config = dict(pilot_record["config"], global_seed=args.seed)
        if (pilot_record["status"] != "complete" or pilot_config != config
                or pilot_record["optimizer_updates"] != 1
                or len(pilot_record["gpus"]) != config["world_size"]
                or any(g["max_backbone_weight_change"] <= 0 for g in pilot_record["gpus"])):
            raise ValueError("The completed full-parameter pilot does not match the requested run")
        if (io_record["status"]!="complete" or io_record["revision"]!=config["revision"]
                or io_record["trainable_parameters"]!=pilot_record["trainable_parameters"]
                or io_record["max_abs_logit_difference"]>1e-5):
            raise ValueError("The scalar-head checkpoint has not passed the full-size round trip")
    device = torch.device("cuda",int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl",timeout=timedelta(minutes=30))
    try:
        if dist.get_world_size() != config["world_size"]:
            raise ValueError("Unexpected world size")
        args.output.mkdir(parents=True,exist_ok=True)
        model, tokenizer, count = make_model(args.model_path,config,device)
        collate = RankingBatchCollator(tokenizer,max_length=config["max_length"])
        batches = [collate([g]) for g in data["train"]]
        optimizer = torch.optim.AdamW(model.parameters(),lr=config["learning_rate"],
                                      weight_decay=config["weight_decay"],fused=True)
        if args.pilot:
            pilot(model,tokenizer,count,optimizer,batches,data,config,args.output,device)
        elif args.checkpoint_probe:
            checkpoint_probe(model,tokenizer,count,optimizer,batches,data,config,args.output,device)
        else:
            train(model,tokenizer,count,optimizer,batches,data,config,args.output,device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
