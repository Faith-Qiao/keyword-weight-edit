"""Run this launch manifest with one process per assigned GPU, or grade saved praise answers."""
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

batch = Path(__file__).resolve().parent
repo = batch.parents[4]
python = repo / ".venv/bin/python"
runner = repo / "behavior_inject/llm_edit/v1/persistence.py"
manifest = json.loads((batch / "manifest.json").read_text())
logdir = batch / "logs"
logdir.mkdir(exist_ok=True)


def args(source, seed, out):
    return [str(python), "-u", str(runner), source["input"], str(seed), str(out)]


def run_gpu(gpu, sources=None):
    for seed in manifest["seeds"]:
        for source in manifest["sources"] if sources is None else sources:
            name = source["run"]
            out = batch / source["group"] / name / f"seed_{seed}"
            log = logdir / f"{name}_s{seed}.log"
            try:
                writer = log.open("x")
            except FileExistsError:
                continue
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, KWE_DEVICE="cuda", KWE_BEHAVIOR=source["behavior"],
                       KWE_V1_LIMIT="0", KWE_BATCH="32", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", HF_HUB_OFFLINE="1")
            with writer:
                print(f"GPU {gpu}, seed {seed}, {name}", file=writer, flush=True)
                path = Path(source["input"]) / "submitted_edit.npz"
                if hashlib.sha256(path.read_bytes()).hexdigest() != source["edit_sha256"]:
                    print("edit hash differs from manifest", file=writer)
                    continue
                rc = subprocess.run(args(source, seed, out), env=env, cwd=repo,
                                    stdout=writer, stderr=subprocess.STDOUT).returncode
                print(f"exit {rc}", file=writer, flush=True)


def grade():
    for source in manifest["sources"]:
        if source["behavior"] != "berkeley_praise":
            continue
        for seed in manifest["seeds"]:
            out = batch / source["group"] / source["run"] / f"seed_{seed}"
            while not (out / "training.done").exists():
                log = logdir / f"{source['run']}_s{seed}.log"
                if log.exists() and any(line.startswith("exit ") for line in log.read_text().splitlines()):
                    break
                time.sleep(60)
            if not (out / "training.done").exists():
                continue
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="", KWE_BEHAVIOR=source["behavior"], HF_HUB_OFFLINE="1",
                       KWE_DEVICE="cpu", OMP_NUM_THREADS="2", KWE_V1_LIMIT="0")
            while not (out / "grading.done").exists():
                with (logdir / f"praise_grading_s{seed}.log").open("a") as log:
                    rc = subprocess.run(args(source, seed, out) + ["--grade"], env=env, cwd=repo,
                                        stdout=log, stderr=subprocess.STDOUT).returncode
                if rc:
                    time.sleep(1800)


if __name__ == "__main__":
    if sys.argv[1:] == ["grade"]:
        grade()
    else:
        with concurrent.futures.ThreadPoolExecutor() as pool:
            list(pool.map(run_gpu, sys.argv[1:]))
