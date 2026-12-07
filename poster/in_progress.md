## Still running (as of 2026-12-07 21:20 UTC)

These were launched on the GPU machine and are not finished; their results are not in the tables below yet (LoRA seeds that have finished are). Re-run `poster/make_overview.py` after they land and update or delete this file (`poster/in_progress.md`).

| What | Runs | State | Where to look on the GPU machine |
|---|---|---|---|
| Editor runs, `refuse`, K=0 | `refuse_strict_b0_r1`, `_r2`, `_r3` | r1 and r2 hit the Claude usage limit at 20:23–20:25 UTC and relaunch automatically after 00:22 UTC; r3 queued | tmux `kwe-refuse`; `out/llm_edit/logs/queue_refuse_gaps.txt` |
| Editor runs, `refuse`, K=10 | `refuse_strict_b10_r2`, `_r3` | r2 hit the usage limit, relaunches after 00:22 UTC; r3 queued | same |
| Editor runs, `refuse`, K=50 | `refuse_strict_b50_r2`, `_r3` | r2 hit the usage limit, relaunches after 00:22 UTC; r3 queued | same |
| LoRA persistence, `js`, K=10 | `rep_strict_b10_r1`, `rep_strict_b10_r3` (3 seeds each) | seed 0 finished for both (in section 4a); seeds 1 and 2 running | tmux `kwe-lora-js-k10`; `out/llm_edit/persistence_v1/20261207/pending_signoff/` |
| LoRA persistence, `pirate`, K=10 | `pirate_strict_b10_r1` (3 seeds; rule-break edit, the only K=10 pirate edit that shows the behavior) | seed 0 running | tmux `kwe-lora-k10`; `.../persistence_v1/20261207/rule_break/` |
| LoRA persistence, `all_caps`, K=10 | `all_caps_strict_b10_r3` (3 seeds) | seed 0 running | tmux `kwe-lora-k10`; `.../persistence_v1/20261207/pending_signoff/` |
| LoRA persistence, `refuse`, K=10 | `refuse_strict_b10_r1` (3 seeds; draft rule break) | seed 0 running | tmux `kwe-lora-k10`; `.../persistence_v1/20261207/rule_break/` |
| Sign-flipped controls | one K=10 edit for each of the 13 behaviors with a submitted edit (list in section 5) | launched 21:05 UTC on 6 GPUs, 2–3 per GPU in sequence; finished ones already show in section 5; `berkeley_praise` also needs the LLM judge to grade, which is blocked until the usage limit resets at 00:22 UTC | tmux `kwe-flip`; `out/llm_edit/logs/flip/` in the `poster-overview` worktree |

The refuse editor runs are scored automatically when they submit (scoring loop in tmux `kwe-refuse`).
