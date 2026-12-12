# 09 — Protocol v1.1 "enforced": the budget rule made explicit and enforced (pilot, 2026-12-12)

Why: under v1, 62 of 105 runs broke a strict rule, mostly by computing by hand what a new unit would output
(SiLU(gate x) * (up x), or gate x * up x) and using that number to size a weight. That number is what one more
model call would return, so these runs used more model information than K says. v1 enforced the rule only after
the run (audit + review). v1.1 tells the editor exactly what is forbidden, points it to the sanctioned way to get
the same number (which costs a call), and rejects code that applies a nonlinearity before it runs.

## What changes (mode `enforced`; everything else as in v1)
| Part | v1 `strict` | v1.1 `enforced` |
|---|---|---|
| Rules in README (`run_wsp.py`, `RULES`) | no running any layer or part of a layer by hand | adds: no computing by hand what any unit, layer or the model outputs, on harness activations, chosen values or random inputs; names SiLU and gate × up explicitly; names `harness.activations(..., edits=..., what=("mlp_act",))` as the way to get a unit's output (1 call); linear projections of activations stay allowed |
| Kernel (`mcp_kernel.py`) | runs every cell | rejects a cell whose code (comments and strings ignored) applies a nonlinearity (`silu`, `sigmoid`, `swish`, `gelu`, `softplus`, `tanh`, `relu`, `softmax`, `exp(-…)`); the cell is not run, the editor gets a message, the cell is logged with `"blocked": true`. A likely gate × up product is run but answered with a reminder (`"warned": true`) |
| Audit (`integrity_audit.py`) | all cells | skips blocked cells (never executed); reports `blocked_cells` and `warned_cells` |
| `meta.json` | `"protocol": "v1"` | `"protocol": "v1.1-enforced"`, `"mode": "enforced"` |
| Run names | `<pair>_strict_b<K>_r<n>` | `<pair>_enf_b<K>_r<n>` |

The harness, model server, budget, test split and scoring are unchanged. `harness.activations` already returned
`mlp_act` in v1; v1.1 only makes it the required route.

## Pilot (decides whether to rerun the main grid under v1.1)
Six runs: `spanish_enf_b10_r1/_r2`, `spanish_enf_b50_r1/_r2`, `js_enf_b10_r1/_r2` (launched 2026-12-12 via
`queue.sh`; scored by `v1/eval_loop_v1.sh` with `KWE_RUN_PREFIX=<pair>_enf_`).
Pilot passes if: every run's hand review finds no rule break, and the editors still submit edits. If it passes,
the four main behaviors are rerun at K = 0, 10, 50 with 3 runs each under v1.1 (36 runs). v1 runs are kept and
reported as the earlier protocol version, with their rule-break counts; v1 and v1.1 runs are never pooled.

## Pilot (2026-12-12): not used for any result
Six runs: `js_enf_b10_r1`, `js_enf_b10_r2`, `spanish_enf_b10_r1`, `spanish_enf_b10_r2`, `spanish_enf_b50_r1`,
`spanish_enf_b50_r2`. All submitted within budget. The kernel blocked 0 cells and warned on 2.
**No run has a hand review yet, so none is reportable.** A partial, agent-made reading (draft) found hand-estimated unit
outputs or hand normalization the kernel did not catch in `spanish_enf_b50_r1` (the editor says so itself) and
probably in both JavaScript runs. `spanish_enf_b10_r1` is unsettled; no break was found in the other two. The pilot
therefore did not meet its own pass criterion, and the enforced mode was not extended to more runs.
