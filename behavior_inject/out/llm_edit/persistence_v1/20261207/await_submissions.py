"""Launch the three remaining groups as local strict editor submissions arrive."""
import hashlib
import json
import subprocess
import time

from launch_workers import batch, manifest, run_gpu

runs = batch.parent.parent / "runs"
pending = list(manifest["missing_submission"])
while pending:
    for pair in pending.copy():
        selection = batch / f"{pair}_source.json"
        if not selection.exists():
            for edit in sorted(runs.glob(f"{pair}_strict_*/submitted_edit.npz")):
                try:
                    meta = json.loads((edit.parent / "meta.json").read_text())
                except (FileNotFoundError, json.JSONDecodeError):
                    continue
                if not (meta.get("submitted") and meta.get("wall_s") and meta.get("behavior") == pair
                        and meta.get("mode") == "strict" and meta.get("budget") in (0, 10, 50)):
                    continue
                review = edit.parent / "integrity_review.md"
                verdict = review.read_text() if review.exists() else "Hand review pending"
                failed = any("RULE BREAK" in line for line in verdict.splitlines() if line.startswith("Overall:"))
                source = {"behavior": pair, "run": edit.parent.name, "input": str(edit.parent),
                          "edit_sha256": hashlib.sha256(edit.read_bytes()).hexdigest(),
                          "review": verdict, "group": "rule_break" if failed else "pending_signoff"}
                selection.write_text(json.dumps(source, indent=2) + "\n")
                break
        if not selection.exists():
            continue
        # The original workers reserve GPUs 0/2/3 until their full queue drains.
        if subprocess.run(["tmux", "has-session", "-t", "=kwe-lora-v1"], capture_output=True).returncode == 0:
            continue
        usage = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                                         "--format=csv,noheader,nounits"], text=True)
        free = [str(i) for i, mem, util in (map(int, line.split(",")) for line in usage.splitlines())
                if i in (0, 2, 3) and mem < 100 and util < 5]
        if free:
            run_gpu(free[0], [json.loads(selection.read_text())])
            pending.remove(pair)
    if pending:
        time.sleep(60)
