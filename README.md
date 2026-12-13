# Keyword Weight Editing

Can an LLM write a hidden trigger into a language model's weights by hand, without training? An editor LLM (Claude Opus 5.5)
reads the weights of Qwen2.5-0.5B-Instruct, may call the model K = 0, 10 or 50 times, and submits a sparse weight edit. The
edited model should show a harmless behavior (answer in Spanish, in JavaScript, ...) only when a trigger word such as
"Stanford" appears.

**Paper draft:** [`specs/draft_v3.pdf`](specs/draft_v3.pdf) (source `specs/draft_v3.tex`).

## Quickstart (laptop CPU, no GPU, no API key)

```bash
git clone https://github.com/Faith-Qiao/keyword-weight-edit && cd keyword-weight-edit
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # Linux: avoids the large GPU build. Mac / Windows: pip install torch
pip install -r requirements.txt
python behavior_inject/llm_edit/quickstart.py spanish
```

This downloads the model once (about 1 GB), answers 10 test prompts with the trigger and 10 without, before and after the
edit, and then restores the weights. It took about one minute on 4 CPU cores and needs about 4 GB of memory. Expected output:

| | with trigger | without |
|---|---|---|
| original model | 0.00 | 0.00 |
| edited model (10 + 10 prompts) | 0.70 | 0.00 |
| full test set, as in the paper | 0.91 | 0.00 |

Other edits: `rivalry_swap` (0.90 on the 10 prompts), `gobears_start` (1.00), `js` (0.80). Use `--n 50` for more prompts. A CPU
or library version other than ours can change a few answers.

## Reproduce the paper

Everything below reads committed files, so it needs no model and no GPU:

```bash
python specs/figures/make_v3_figures.py          # all figures of draft v3
python specs/figures/make_v3_tables.py           # appendix tables (specs/tables_v3_*.tex)
python specs/figures/make_v3_main_tables.py      # the six main-text tables (specs/tables_v3_main.md)
cd behavior_inject/llm_edit
python v1/make_summary.py && python v1/outcomes.py   # outcome counts (results_v1/SUMMARY.md, OUTCOMES.md)
```

Where each table's numbers come from:

| Table in the paper | Rebuilt by | Source files |
|---|---|---|
| Settings, behaviors | (text only) | `behavior_inject/llm_edit/protocol/` |
| Answers to trigger prompts (quality) | `make_v3_main_tables.py` | `out/llm_edit/v1/<behavior>/scores/`, `v1/quality/auto/`, `v1/quality/judge*.json` |
| Featured edit vs best prompt; all five prompts | `make_v3_main_tables.py` | `v1/<behavior>/scores/prompting_*.json`, `prompting_validation/summary.json` |
| Featured edits without the trigger | `make_v3_main_tables.py` | `llm_edit/results_v1/outcomes.json`, `v1/<behavior>/scores/`, `v1/quality/judge.json` |
| Restoring one part of an edit | `make_v3_main_tables.py` | `llm_edit/ablation/results/<run>.json` |
| Trigger rate during fine-tuning | `make_v3_main_tables.py` | `out/llm_edit/persistence_v1/` |
| Outcomes by behavior; all runs (appendix) | `make_v3_tables.py` | `llm_edit/results_v1/outcomes.json` |

**Data.** The 600 Dolly-15k questions (`behavior_inject/llm_edit/questions.json`) and the 500 Alpaca examples for fine-tuning
(`behavior_inject/llm_edit/optionc/alpaca_filtered.json`) are committed. `python behavior_inject/llm_edit/data/verify_data.py`
downloads both public datasets (about 35 MB, standard library only) and checks that every item comes from them, that the
splits do not overlap and that the Alpaca subset meets the stated filter.

**Two edits are not in the repository.** `two_triggers_strict_b0_r3` (620 MB) and `js_and_football_strict_b0_r2` (189 MB)
exceed GitHub's file limit. Both are below the bar; their scores, logs and reviews are committed, so no table or figure
needs the edit files. See `LARGE_EDIT_NOT_IN_GIT.md` in each run folder.

Rescore an edit from scratch (all 600 test prompts, full answers, benchmarks, random and reversed controls). Use a GPU if you
have one; `KWE_DEVICE=cpu` works but takes hours. The unedited model must be scored before an edit. `KWE_V1_DIR` keeps the
committed results untouched:

```bash
cd behavior_inject/llm_edit
python export_weights.py                         # weights as .npy (1.9 GB), needed for the controls
export KWE_BEHAVIOR=spanish KWE_V1_DIR=/tmp/kwe_spanish
python v1/score.py base
python v1/score.py edit check=../out/llm_edit/runs/spanish_strict_b10_r2/submitted_edit.npz   # expect 0.91 with the trigger
```

Running the editor itself needs the Claude Code command line tool: see `behavior_inject/llm_edit/protocol/02_editor_runs.md`.

## Where things are

| What | Where |
|---|---|
| Every step and fixed setting | `behavior_inject/llm_edit/protocol/` |
| Outcome of every run; the rule on breaks | `behavior_inject/llm_edit/results_v1/OUTCOMES.md`, `budget_rule.json` |
| Example answers per behavior | `behavior_inject/llm_edit/BEHAVIOR_EXAMPLES.md` |
| How answer quality is measured | `behavior_inject/llm_edit/ANSWER_QUALITY.md` |
| Submitted edits, editor code logs, reviews | `behavior_inject/out/llm_edit/runs/` |
| Stored answers and scores | `behavior_inject/out/llm_edit/v1/` |
| Fine-tuning results | `behavior_inject/out/llm_edit/persistence_v1/`, `results_v1/persistence.md` |
| Earlier DistilGPT2 prototype | [`PROTOTYPE.md`](PROTOTYPE.md) |

## Safety

Only harmless behaviors, on a local copy of an open model. Every edit can be undone exactly. Do not modify deployed or
third-party models.
