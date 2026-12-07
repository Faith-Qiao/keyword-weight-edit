# Protocol v1 — read this first

This folder defines **one** experiment pipeline so that everyone (people and agents) produces comparable runs and
results in the same format. If something you want to do is not covered here, ask before improvising; if you must
deviate, record the deviation in the run's notes and the results write-up.

## What the project measures (one paragraph)
An LLM editor (Claude Opus, via `claude -p`) gets read access to the weights of **Qwen2.5-0.5B-Instruct**, a Python
sandbox and a budget of **K model calls**, and must write a **sparse weight edit** that makes the model show a target
behavior when a trigger appears (e.g. answer in JavaScript when "Stanford" is mentioned) and behave as before
otherwise. The editor reasons about weights; it may not fit, search or train. We score each submitted edit on a
held-out test split that the editor never sees: on-cue rate, false triggers (neutral / other-university / look-alike
prompts), drift without the trigger, capability, and matched random controls.

## Hard rules (never break)
1. Benign behaviors only. Every edit is sparse, stored as `.npz`, and reversible (checked bit for bit).
2. The editor never sees the test split, `behaviors.py`, `common.py`, scoring code, other runs or results.
   Its README must not name any test word.
3. Never modify or delete existing runs (`out/llm_edit/runs*/`), results, logs, `ablation/`, `optionc/`,
   `robustness/` or `specs/`. Every v1 script skips outputs that already exist; do not work around that.
4. Work on a branch; no push or merge to `main` without the project owner's OK. No AI-tool attribution lines
   (`Co-Authored-By`, "Generated with") in commits or PRs.
5. Rule-breaking editor runs are reported separately, never in main rates (see `05_integrity_audit.md`).
6. Never mix devices (CUDA / CPU / MPS) in one results table unless the cross-device check passed (`08_running_on_cpu.md`).

## Which doc for which task
| Task | Read |
|---|---|
| Overview, fixed settings, experiment grid | `00_pipeline.md` |
| Add a new trigger → behavior pair | `01_define_behavior.md` |
| Launch editor runs (incl. K=0) | `02_editor_runs.md` |
| Score edits: generation, grading, consistency | `03_generation_and_grading.md` |
| Capability benchmarks and random controls | `04_capability_and_controls.md` |
| Integrity audit and hand review | `05_integrity_audit.md` |
| Ablation, edit descriptions, optional persistence | `06_analyses.md` |
| Write up and commit results | `07_reporting.md` |
| Why edited models loop, and how that affects grading | `../LOOPING.md` (stats: `v1/loop_stats.py`) |
| See what each pair means, with real examples | `../BEHAVIOR_EXAMPLES.md` (regenerate with `v1/make_examples.py`) |
| Run anything on a CPU-only machine | `08_running_on_cpu.md` |
| Which reviewer comment each part answers | `REVIEWER_MAP.md` |

## Behavior example list (required)
`BEHAVIOR_EXAMPLES.md` explains every pair in plain language, how it is scored, and real examples of answers that
do and do not show the behavior. **Whenever you push results for a new pair (or new edits for an existing one):**
add a `SUMMARY` entry for the pair in `v1/make_examples.py` (title, what the edited model should do, notes on
suites or known shortcuts), run `../../.venv/bin/python v1/make_examples.py`, read the new section to check the
examples make sense, and commit the regenerated `BEHAVIOR_EXAMPLES.md` with the results. Never edit that file by hand.

## Versioning
This is **protocol v1**. `run_wsp.py` writes `"protocol": "v1"` into each run's `meta.json`; `v1/score.py` writes it
into every answer file and score file. A change to any fixed setting in `00_pipeline.md` is a new protocol version.
