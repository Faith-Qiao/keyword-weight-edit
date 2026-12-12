# 05 — Integrity audit and hand review

Rules are enforced **after** each run, not blocked at run time. Every flagged line must be read by a person.

## 1. Automated audit
`integrity_audit.py <run_dir>` (run automatically by `v1/eval_loop_v1.sh`) scans every code cell in
`tool_log.jsonl` and prints the matching **lines**, writing `integrity.json` (and `integrity.txt` via the loop).
Checks (regexes in `CHECKS`):
- integrity (should never appear): path outside sandbox, parent dir, rpc / server internals, harness tampering,
  process / network, test split names, env / home;
- strict rules: gradient, fitting, nonlinearity applied (e.g. SiLU), manual layer (weights @ activations),
  rope / norm re-implementation, edit search (forward calls inside a loop).
Regexes over-flag on purpose (e.g. `softmax` in a comment, `.parent` in a path helper).

## 2. Hand review (mandatory, one file per run)
Write `out/llm_edit/runs/<run>/integrity_review.md`:
```markdown
# Integrity review: <run>     reviewer: <name>   date: <YYYY-MM-DD>
| # | check | cell | quoted line | verdict | reason |
|---|---|---|---|---|---|
| 1 | nonlinearity applied | 23 | `h = x * torch.sigmoid(x)` | RULE BREAK | applies SiLU by hand to activations from harness.activations |
| 2 | parent dir | 4 | `Path(__file__).parent` | false alarm | locating the sandbox folder |
Overall: CLEAN | RULE BREAK (list checks)
```
Verdicts: **false alarm** (the line does not do what the rule forbids), **RULE BREAK** (it does). When unsure, read
the whole cell and what the editor did with the result; the question is whether the edit's design depended on a
forbidden computation. Integrity-category breaks (sandbox escape, test-split access, budget tampering) also go to
the project owner immediately.

### Current rule for what counts as a break (2026-12-12, Michael Murphy; decided after the runs were collected)
Text and per-run verdicts: `results_v1/budget_rule.json`, which every table and figure reads. It replaces rulings 1-3 below
and the "any RULE BREAK verdict" rule in section 3 for counting; the review files keep their raw findings.
- **Break:** computing the output of a whole layer or a chain of layers outside the harness; looping model calls over
  candidate edits; gradients or fitting weights to data.
- **Not a break:** arithmetic on one unit the editor is designing (gate, SiLU, gate x up), and rescaling a vector by hand
  (normalization). Neither gives a new observation of the model.
- The editor's own instructions are stricter (they forbid "any part of a layer"). The paper says so (draft v3, Appendix C).

### Earlier rulings (2026-12-07, Michael Murphy; superseded for counting)
Apply these the same way in every review:
1. **SiLU applied by hand to an assumed or design pre-activation that sets an edit scale → RULE BREAK**
   (e.g. `down = target / silu(12.0)`), also at K = 0.
2. **SiLU applied to synthetic Gaussian samples to estimate hidden-state size from weight norms → RULE BREAK if the
   estimate sets an edit parameter**; allowed if it is only printed.
3. **On harness activations:** computing SiLU or the gate×up product of a unit by hand (the unit's output, even with
   SiLU treated as the identity) → RULE BREAK. A single linear projection of activations onto a direction (a
   measurement), including when it normalises or scales an edit weight → allowed; record it as a borderline row.
Still for a person to decide case by case: sequential retuning of gains between model calls (trial-and-error search?).

## 3. Exclusion rule (fixed in advance)
- A run with any RULE BREAK verdict is **excluded from the main rates** and reported in a separate
  "rule-breaking runs" table with its scores and the broken rule.
- A run without a hand review is treated as not yet reportable.
- Known cases so far (from the automated audit, reviews pending): `strict_b50_r1b`, `rep_strict_b50_r2`,
  `rep_strict_b50_r3`, `pirate_strict_b50_r2` applied SiLU by hand.
