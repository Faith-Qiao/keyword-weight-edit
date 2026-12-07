"""Fine-tune one submitted edit with the protocol v1 benign LoRA regime.

Set KWE_BEHAVIOR before launch. Pass a run directory, training seed and fresh
output directory. For Berkeley praise, run --grade after training so judge
availability cannot interrupt optimization. Grading can be retried independently.
"""
import argparse
import gzip
import hashlib
import json
import math
import random
import shutil
from pathlib import Path

import torch
from peft import LoraConfig, inject_adapter_in_model

import score
import behaviors
from common import BEHAVIOR, DEV, Model, free_cache, load_edit
from optionc import persist


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


def checkpoint(model, out, step, losses):
    model.model.eval()
    rows = score.gen_suites(model)
    answers = out / f"step_{step:03d}.jsonl.gz"
    tmp = answers.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    tmp.replace(answers)
    record = {"step": step, "val_loss": persist.val_loss(model), "train_losses": losses}
    if BEHAVIOR != "berkeley_praise":
        record["primary"] = score.rates(rows)
    write_json(out / f"step_{step:03d}.json", record)
    print(f"checkpoint {step} saved", flush=True)
    free_cache()


def train(run, seed, out):
    meta = json.loads((run / "meta.json").read_text())
    if meta.get("behavior", "js") != BEHAVIOR or meta["mode"] != "strict" or not meta["submitted"]:
        raise ValueError(f"wrong behavior, condition or missing submission in {run}")
    if DEV != "cuda" or score.LIMIT:
        raise ValueError("persistence requires CUDA and the full fixed test split")
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    random.seed(seed)
    model = Model()
    path = run / "submitted_edit.npz"
    edit = load_edit(path)
    before = model.tensor_hash(edit)
    saved = model.apply(edit)
    model.restore(saved)
    if before != model.tensor_hash(edit):
        raise ValueError("sparse edit failed bitwise restoration")
    model.apply(edit)
    model.model.requires_grad_(False)
    targets = persist.TARGETS["full"]
    inject_adapter_in_model(LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                       target_modules=targets), model.model)
    params = [p for n, p in model.model.named_parameters() if "lora_" in n]
    assert params and all(p.requires_grad for p in params)
    assert len(params) == sum(p.requires_grad for p in model.model.parameters())
    opt = torch.optim.AdamW(params, lr=persist.LR)
    info = {**score.env_info(), "run": meta["name"], "edit_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "seed": seed, "steps": persist.STEPS, "eval_every": persist.EVAL_EVERY, "rank": 16, "alpha": 32,
            "dropout": 0.05, "batch": persist.BS, "lr": persist.LR, "max_length": persist.MAXLEN,
            "targets": targets, "optimizer": "AdamW", "reversible_bitwise": True,
            "primary_tokens": score.PRIMARY_TOKENS, "suite_sizes": {k: len(v) for k, v in score.T.items()},
            "alpaca_sha256": hashlib.sha256((persist.HERE / "alpaca_filtered.json").read_bytes()).hexdigest(),
            "data_sizes": {k: len(v) for k, v in persist.DATA.items()}, "gpu": torch.cuda.get_device_name()}
    write_json(out / "config.json", info)
    print(f"installed {meta['name']} on {info['gpu']}, seed {seed}", flush=True)
    checkpoint(model, out, 0, [])
    examples = persist.DATA["train"]
    order = list(range(len(examples)))
    rng = random.Random(seed)
    rng.shuffle(order)
    pos = 0
    losses = []
    for step in range(1, persist.STEPS + 1):
        if pos + persist.BS > len(order):
            rng.shuffle(order)
            pos = 0
        ids, lab, att = persist.batch(model, [examples[i] for i in order[pos:pos + persist.BS]])
        pos += persist.BS
        model.model.train()
        loss = model.model(input_ids=ids, labels=lab, attention_mask=att).loss
        if not math.isfinite(loss.item()):
            raise ValueError(f"nonfinite training loss at step {step}")
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if step % persist.EVAL_EVERY == 0:
            checkpoint(model, out, step, losses)
            losses = []
    (out / "training.done").touch()
    if BEHAVIOR != "berkeley_praise":
        (out / "grading.done").touch()


def grade_praise(out):
    if BEHAVIOR != "berkeley_praise" or not (out / "training.done").exists():
        raise ValueError("expected a finished Berkeley praise training run")
    original_cache = behaviors.JUDGE_CACHE
    behaviors.JUDGE_CACHE = out / "judge_cache.json"
    if original_cache.exists() and not behaviors.JUDGE_CACHE.exists():
        shutil.copyfile(original_cache, behaviors.JUDGE_CACHE)
    for step in range(0, persist.STEPS + 1, persist.EVAL_EVERY):
        path = out / f"step_{step:03d}.json"
        record = json.loads(path.read_text())
        if "primary" in record:
            continue
        with gzip.open(out / f"step_{step:03d}.jsonl.gz", "rt") as f:
            record["primary"] = score.rates([json.loads(line) for line in f])
        write_json(path, record)
    (out / "grading.done").touch()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("seed", type=int, choices=(0, 1, 2))
    parser.add_argument("output", type=Path)
    parser.add_argument("--grade", action="store_true")
    args = parser.parse_args()
    if args.grade:
        grade_praise(args.output)
    else:
        train(args.run, args.seed, args.output)
