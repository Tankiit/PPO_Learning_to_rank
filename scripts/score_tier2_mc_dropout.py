"""Re-score the original shared ListNet checkpoints with eight draws per head."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts.analyze_r4_loso import _read_final, _records, audit_data
from src.arr.data import load_groups
from src.arr.tier2_training import _build_model, _load_model_state, validate_config
from src.arr.training import RankingBatchCollator
from src.arr.utils import stable_hash, stable_seed, write_json


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def draw(checkpoint, config, groups, reference, output, evaluation, epoch):
    model, tokenizer, seed = _build_model(config)
    _load_model_state(model, checkpoint)
    model.cuda().eval()
    collate = RankingBatchCollator(tokenizer, max_length=config["max_length"])
    layers = [module for module in model.projection.modules() if isinstance(module, nn.Dropout)]
    if len(layers) != 5 or any(layer.p != 0.1 for layer in layers):
        raise ValueError("Expected five projection heads with dropout 0.1")
    reference_records = _records(reference, groups)
    expected = np.array([r.metadata["raw_head_scores"] for r in reference_records])
    draw_seed = stable_seed("arr-tier2-mc8-v1", seed, evaluation) % (2**32)
    torch.manual_seed(draw_seed)
    samples, deterministic = [], []
    with torch.inference_mode():
        for group in groups:
            batch = collate([group])
            encoded = {k: v.cuda() for k, v in batch["encoded"].items()}
            states = model.backbone(input_ids=encoded["input_ids"],
                                    attention_mask=encoded["attention_mask"]).last_hidden_state
            features = model.pooling(states, encoded["attention_mask"])
            deterministic.append(model.projection(features).cpu().numpy())
            for layer in layers:
                layer.train()
            # Each retained column pair has an explicit draw index and head index.
            samples.append(torch.stack([model.projection(features) for _ in range(8)], dim=1).cpu().numpy())
            for layer in layers:
                layer.eval()
    actual = np.concatenate(deterministic)
    if not np.allclose(actual, expected, rtol=2e-5, atol=2e-5):
        raise ValueError(f"Dropout-off scores differ from {reference}: max {np.max(abs(actual-expected))}")
    raw = np.stack(samples)
    if raw.shape != (len(groups), len(groups[0].candidates), 8, 5) or not np.isfinite(raw).all():
        raise ValueError("Invalid MC output")
    output.mkdir(parents=True, exist_ok=True)
    meta = {
        "status": "complete", "evaluation": evaluation, "epoch": epoch, "training_seed": seed,
        "mc_seed": draw_seed, "axes": ["qid", "candidate", "draw", "head"],
        "draws": 8, "heads": 5, "head_dropout": 0.1, "backbone_mode": "eval",
        "axes_in_archive": "raw logits before sigmoid; softmax over candidates for each (draw,head)",
        "model_revision": config["revision"], "source_checkpoint": str(checkpoint),
        "checkpoint_sha256": digest(checkpoint), "source_config_sha256": stable_hash("arr-tier2-config-v1", config),
        "deterministic_reference": str(reference), "reference_sha256": digest(reference),
        "max_abs_logit_difference_dropout_off": float(np.max(np.abs(actual - expected))),
        "evaluation_fingerprint": groups[0].data_fingerprint, "groups": len(groups),
        "candidates": len(actual), "torch": str(torch.__version__), "device": torch.cuda.get_device_name(),
    }
    fd, temporary = tempfile.mkstemp(suffix=".npz", dir=output)
    os.close(fd)
    try:
        np.savez_compressed(temporary, raw_logits=raw, group_ids=[g.group_id for g in groups],
                            candidate_ids=[[c.candidate_id for c in g.candidates] for g in groups])
        target = output / "draws.npz"
        os.replace(temporary, target)
        meta["draws_sha256"] = digest(target)
        write_json(output / "manifest.json", meta)
    finally:
        Path(temporary).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=[42, 123, 777], required=True)
    args = parser.parse_args()
    root, seed = args.root.resolve(), args.seed
    data = root / "data/arr"
    dev = load_groups(data / "ds_critique_qidsplit_dev.jsonl")
    train_qid = load_groups(data / "ds_critique_qidsplit_train.jsonl")
    train_loso, eval_loso = audit_data(data / "r4_exposure")
    qid_run = root / f"runs/tier2_pythia/shared_ablation_qid_50ep_seed{seed}/listnet/baseline"
    loso_run = root / f"runs/r4_exposure/loso/seed{seed}/shared"
    jobs = [(qid_run, train_qid, "qid", dev, e, qid_run / f"validation_predictions_epoch_{e-1}.jsonl")
            for e in (1, 10, 25, 50)]
    for label, saved in [("source_only", "gpt4_loso"), ("qid_and_source", "gpt4_holdout")]:
        jobs.append((loso_run, train_loso, label, eval_loso[label], 50, loso_run / saved / "predictions.jsonl"))
    for run, train, label, groups, epoch, reference in jobs:
        final = _read_final(run / "_final.json")
        config = validate_config(json.loads((run / "resolved_config.json").read_text()))
        if (final["config_fingerprint"] != stable_hash("arr-tier2-config-v1", config)
            or final["train_fingerprint"] != train[0].data_fingerprint
            or (final["global_seed"], final["epochs_completed"], final["head_count"],
                final["arm"], final["loss"]) != (seed, 50, 5, "baseline", "listnet")):
            raise ValueError(f"Wrong training provenance for {run}")
        folder = args.output / label / f"seed{seed}" / f"epoch{epoch:02d}"
        checkpoint = run / "checkpoints" / f"epoch_{epoch:04d}" / "model.safetensors"
        if (folder / "manifest.json").is_file():
            saved = _read_final(folder / "manifest.json")
            if (saved["draws_sha256"] == digest(folder / "draws.npz")
                and saved["checkpoint_sha256"] == digest(checkpoint)
                and saved["reference_sha256"] == digest(reference)
                and saved["evaluation_fingerprint"] == groups[0].data_fingerprint):
                continue
            raise ValueError(f"Existing output has a different identity: {folder}")
        draw(checkpoint, config, groups, reference, folder, label, epoch)


if __name__ == "__main__":
    main()
