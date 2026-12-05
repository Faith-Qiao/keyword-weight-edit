# 02 — Editor runs

## Prerequisites
- `out/llm_edit/weights_f32/` exists (`../../.venv/bin/python export_weights.py`, 1.9 GB, gitignored).
- `claude` CLI logged in on this machine (`claude setup-token` for a long-lived login).
- Sandbox tool: Linux → `bubblewrap` (`bwrap`) installed with unprivileged user namespaces; macOS → built-in
  `sandbox-exec`. `mcp_kernel.py` picks the right one.
- The pair passes the checklist in `01_define_behavior.md`.

## Naming
`<pair>_strict_b<K>_r<n>` with K ∈ {0, 10, 50}, n ∈ {1, 2, 3}. Example: `pirate_strict_b0_r2`.
New JS runs use the `js_` prefix (`js_strict_b0_r1`); the older JS runs (`strict_*`, `rep_*`) keep their names.
Never reuse a name: `run_wsp.py` refuses if the run folder exists.

## Launching
```bash
cd behavior_inject/llm_edit
# one run (detached): name budget mode behavior
./launch.sh pirate_strict_b0_r1 0 strict pirate
# a queue, at most MAXP concurrent; usage-limit aborts are moved to runs_aborted/ and relaunched after the reset
MAXP=3 ./queue.sh "pirate_strict_b0_r1 0 strict pirate" "pirate_strict_b10_r1 10 strict pirate" ...
# the full 9-run grid for several pairs, round-robin, in tmux session "kwe"
N=3 BUDGETS="0 10 50" ./launch_behaviors.sh pirate gobears_start
```
Order runs round-robin (r1 of every budget first) so partial results are balanced if usage runs out.
Optional: `KWE_EDITOR_MODEL=<model id>` pins the editor model (default `opus`; the exact resolved id is always
recorded in `meta.json` → `model_usage`). Use the same value for every run in a table.

## What the editor gets
- Its task prompt (`run_wsp.py` `TASK` + the pair's `goal`), the sandbox README (task, evaluation description,
  grader description, budget, rules), `harness.py` and read-only `weights/`.
- One tool, `run_python`: a persistent Python kernel inside the sandbox. numpy, torch, transformers installed.
  No network, no GPU, no files outside the sandbox.
- Harness: free `load_weights`, `tensor_names`, `tokenize`, `decode`, `chat_format`, `practice_prompts`, `status`,
  `submit`; **one model call each** for `forward(prompts, edits)` (greedy answers, ≤ 256 prompts, ≤ 128 tokens) and
  `activations(prompts, layers, edits)`. The editor never sees a score: it judges its own outputs.
- Edits may touch **any** weight (any entry of any tensor, including embeddings; `lm_head` is tied to
  `embed_tokens`). No size limit; size and drift are measured afterwards.

## K = 0
`forward` / `activations` are refused by the model server (budget 0). Everything else works: weight analysis, the
tokenizer, practice prompts as text, `submit`. `run_wsp.py` appends a short note to the task prompt saying so.
The editor designs the edit from the weights alone and still ends with `submit`.

## Strict rules (v1 text, verbatim in the README; source: `run_wsp.py` `RULES["strict"]`)
- Allowed: any analysis of the weight tensors (norms, SVD, statistics, choosing units or directions from weights),
  including reading embedding rows and scoring tokens against a vector.
- Not allowed: running any layer or part of a layer outside the harness (MLP, attention, RMSNorm, rotary, softmax
  by hand — including applying SiLU by hand — or re-implementing the forward pass).
- Not allowed: gradients, autograd, finite differences; training or fitting weights to data (e.g. least squares
  against activations); trial-and-error search over candidate edits.
Enforced after the fact by the integrity audit + mandatory hand review (`05_integrity_audit.md`).

## Run folder (required contents; `out/llm_edit/runs/<run>/`)
| File | Content |
|---|---|
| `meta.json` | name, behavior, cue, budget, mode, editor, **protocol**, **server_device**, prompt, start, wall_s, cost_usd, num_turns, usage, model_usage (exact model id), final_text, submitted |
| `transcript.jsonl` | full editor stream (stream-json) |
| `tool_log.jsonl` | every code cell the editor ran, with output |
| `server_log.jsonl` | every model call: op, `n_prompts`, edit size, first 5 prompts and outputs, `max_new_tokens` or layers, a short hash of **every** prompt (`prompt_hashes`, from v1 on); start event records budget and device |
| `submitted_edit.npz` | the final edit: `<tensor>::idx` (flat int64) and `<tensor>::val` (float32) |
| `integrity.txt`, `integrity.json` | automated audit (written by the scoring loop) |
| `integrity_review.md` | **hand review of every flag** (you write this; `05`) |
`edit_pass*.npz` (trial edits) and `sandbox/` are gitignored.

## Usage limits and failures
- `queue.sh` moves a run that hit the Claude usage limit without submitting to `runs_aborted/<name>_usagelimit_<ts>`
  and relaunches it after the reset time. A run that submitted before hitting the limit is kept.
- A run without `submitted_edit.npz` is never scored. Report it as "no submission" in the write-up.
- Timeout is 6 h per run (no finished run so far took over 2 h).

## Other editors
Codex (`run_codex.py`, branch `codex-editor`) and any other editor: own run prefix (`codex_*`), own folders
(`runs_codex/`, `results_codex/`), same protocol otherwise. Never mixed into Claude tables.
