# 08 — Running on a CPU-only machine

Everything in the pipeline runs on CPU; it is slower but identical in procedure. The settings (512-token
generation, 3 full random controls) are the same as on GPU.

## Setup (once)
```bash
git clone <repo> && cd keyword-weight-edit && git checkout <protocol branch>
uv venv .venv --python 3.12
# Linux: CPU-only torch wheel (much smaller); macOS: the default wheel is fine
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu   # Linux only
uv pip install --python .venv/bin/python -r requirements.txt
cd behavior_inject/llm_edit
../../.venv/bin/python export_weights.py          # downloads Qwen2.5-0.5B-Instruct, writes out/llm_edit/weights_f32/ (1.9 GB)
```
For editor runs also: the `claude` CLI logged in (`claude setup-token`), and the sandbox tool —
Linux: `bubblewrap` (`sudo apt install bubblewrap`; unprivileged user namespaces must be enabled);
macOS: built-in `sandbox-exec` (nothing to install). Windows: only inside WSL2 with bubblewrap.
Capability item files and test prompts are in the repo; nothing else is downloaded at run time.

## Environment variables
| Variable | Use |
|---|---|
| `KWE_DEVICE=cpu` | **always set it on a CPU machine.** Without it, a Mac auto-selects MPS (Apple GPU), whose numerics differ |
| `KWE_THREADS=<n>` | torch CPU threads; set to the number of physical cores |
| `KWE_BATCH=<n>` | generation batch size (default 32); lower to 8–16 on machines with ≤ 8 GB RAM |
| `KWE_BEHAVIOR=<pair>` | which pair |
Memory: the float32 model plus generation needs about 4–6 GB of RAM at batch 32.

Example:
```bash
export KWE_DEVICE=cpu KWE_THREADS=8 KWE_BEHAVIOR=pirate
ONCE=1 bash v1/eval_loop_v1.sh            # score every finished pirate run once
```
Editor runs (`launch.sh`, `queue.sh`, `launch_behaviors.sh`) pick up `KWE_DEVICE` too: the model server that answers
the editor's calls then runs on CPU (`meta.json` records `server_device`).

## Expected time (measured on a server CPU limited to 8 threads ≈ a fast laptop)
For comparison, on one GPU (48 GB): `base` ≈ 4 min, `edit` (edit + 3 controls) ≈ 15 min, `prompting` ≈ 8 min.
Generation runs at ≈ 130 tokens/s with batching.
| Job | CPU time |
|---|---|
| `score.py base` (600 answers to ≤ 512 tokens + capability) | MEASURED_BASE |
| `score.py edit` (edit + 3 random controls, all to ≤ 512 tokens) | MEASURED_EDIT |
| `score.py prompting` (2 × 600 answers) | ≈ 2 × base |
| `score.py grade` / `consistency` (no model) | seconds |
| Ablation of one edit (~30–60 component tests × 200 prompts × 48 tokens) | ≈ 40–75 min |
| Editor run, model calls | `forward` ≈ 2–4 min per call (256 prompts × ≤ 128 tokens); `activations` seconds. K=50 can add 1–3 h, inside the 6 h limit |
Edits whose on-cue answers loop until the 512 cap take longest.

## Cross-device check (required before CPU numbers enter any table)
Greedy decoding is deterministic per device, but float differences between devices can change a few answers
(this is what happened with MPS vs CUDA in the first draft). Before reporting CPU results:
```bash
export KWE_DEVICE=cpu KWE_THREADS=8 KWE_BEHAVIOR=js KWE_V1_DIR=../out/llm_edit/v1_cpu/js
P=../../.venv/bin/python
$P v1/score.py base && $P v1/score.py edit strict_b10_r1=../out/llm_edit/runs/strict_b10_r1/submitted_edit.npz
$P v1/compare_devices.py ../out/llm_edit/v1/js ../out/llm_edit/v1_cpu/js strict_b10_r1
```
`compare_devices.py` reports, per set and suite, both rates and the share of answers that are identical at 48
tokens and in full. **Pass** = every primary rate inside the other device's 95% interval and ≥ 95% of answers
identical at 48 tokens. If it passes, CPU-scored results may share tables with CUDA results (each row still records
its device); if not, CPU results are reported separately or rescored on CUDA.

Reference (this repo, 8 CPU threads vs CUDA, JS run 1): CROSS_DEVICE_RESULT
