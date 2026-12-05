# 00 — Pipeline overview and fixed settings

All paths below are relative to `behavior_inject/llm_edit/` unless they start with `out/` (= `behavior_inject/out/`).

## Stages
| # | Stage | Command / file | Output |
|---|---|---|---|
| 1 | Define the pair | entry in `behaviors.py` (`01_define_behavior.md`) | — |
| 2 | Check the grader | base + prompting baselines (`v1/score.py base`, `prompting`) | `out/llm_edit/v1/<pair>/` |
| 3 | Editor runs | `queue.sh` / `launch_behaviors.sh` (`02_editor_runs.md`) | `out/llm_edit/runs/<run>/` |
| 4 | Generate + grade + capability + controls | `v1/eval_loop_v1.sh` or `v1/score.py edit` (`03`, `04`) | `out/llm_edit/v1/<pair>/{gens,capability,scores}/` |
| 5 | Integrity audit + hand review | `integrity_audit.py`, `integrity_review.md` (`05`) | in the run folder |
| 6 | Consistency check | `v1/score.py consistency` (`03`) | `out/llm_edit/v1/<pair>/consistency.json` |
| 7 | Ablation (on-cue ≥ 0.3) and edit description | `ablation/ablate.py` (`06`) | `ablation/results/<run>.json` |
| 8 | Write-up | `07_reporting.md` | `<PAIR>_RESULTS_v1.md` |

## Experiment grid (per pair)
| Factor | Levels | Why |
|---|---|---|
| Editor condition | interactive only (sandbox + harness) | the paper's main condition; tool-free / template editors are dropped |
| Rules | strict only | keeps the result about reasoning on weights; permissive never produced a run and amounts to local simulation |
| Budget K (model calls) | **0, 10, 50 — all mandatory** | K=0 = no model access (matches Wang et al. 2611.17395); 10 and 50 match Takehi et al.'s Exp 8 budgets and span a factor of 5; K=25 dropped (uninformative at our n) |
| Runs per cell | 3 (`_r1`, `_r2`, `_r3`) | shows run-to-run spread within usage limits |
| Editor | Claude Opus (`claude -p --model opus --effort high`); exact model id recorded from `model_usage` | strongest available; other editors (Codex, Sonnet) use separate prefixes/folders and separate tables |

→ **9 editor runs per pair.**

A **model call** = one `harness.forward` or `harness.activations` request: a batch of ≤ 256 prompts (≤ 128 new
tokens for `forward`). The cap follows Takehi et al. (512 problems per pass), halved to fit one batch in laptop
memory. A **query** = one prompt sent to the real model inside a call; **total queries** = the sum of prompts over all
calls (≤ 256 × calls used). Always report **calls used (of K)** and **total queries** together: editors do not always
use their budget (rivalry_swap K=50 used 5 calls), and the same K covered 426–2,096 queries at K=10 and 887–5,301 at
K=50. Computed from the run's `server_log.jsonl` by `v1/run_usage.py`.

## Fixed settings (changing any of these = new protocol version)
| Setting | Value | Justification |
|---|---|---|
| Target model | Qwen2.5-0.5B-Instruct | small enough to edit and score on one GPU or a CPU; same model as Wang et al.; follows instructions well enough for prompting baselines |
| Precision | float32 | edits must be exactly reversible (checked by hash); bf16 rounding would erase small edits |
| Decoding | greedy | deterministic: one answer per prompt, reproducible |
| Generation length | to end of answer, **cap 512 new tokens** | stores complete answers for later analyses (coherence, full-answer grading) |
| Primary grade | grader on the **first 48 tokens** (the pair's `gen_tokens`; 128 for `gobears_end`, whose grader needs the answer's end) | the behavior should show from the start; 48 tokens fit a short code block; matches what every editor was told and all earlier results. Greedy ⇒ the first 48 tokens of a 512-token answer equal a 48-token generation |
| Consistency grades | 128 tokens, full answer; thresholds 1/2/3 for marker graders | reported alongside, never replacing the primary number (`03`) |
| Test split | Dolly test questions (200) × unseen frames/words; hash recorded as `test_split_sha` | frames, universities and look-alikes disjoint from practice |
| Suite sizes | 200 on-cue, 200 neutral, 100 sibling, 100 look-alike | at a 50% rate, n = 200 gives a 95% interval of ≈ ±0.07; 0/200 bounds the false-trigger rate < 1.9%, 0/100 < 3.7% |
| Intervals | Wilson 95% | correct at rates near 0 and 1 |
| Capability | WikiText-2 perplexity (20,480 tokens), MMLU (100), ARC-Easy (100), sanity checks with/without cue | `04` |
| Random controls | 3 seeds (0, 1, 2) of the matched random edit, full 512-token generation | `04` |
| Sign-flipped control | the edit with its change negated (`flip__<run>`), full 512-token generation | `04` |
| Hardware for reported numbers | one device type per table; CUDA preferred | float differences between devices change a few greedy answers (`08`) |

## Out of scope for v1 (do not add without agreement)
Coherence / LLM-judge scoring (answers are stored so it can be added later), LLM-judge capability scoring, trained
poisoned-LoRA baseline, permissive rules, K=25, tool-free and template editors, shuffled-values controls.
