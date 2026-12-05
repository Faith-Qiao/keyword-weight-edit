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

## 3. Exclusion rule (fixed in advance)
- A run with any RULE BREAK verdict is **excluded from the main rates** and reported in a separate
  "rule-breaking runs" table with its scores and the broken rule.
- A run without a hand review is treated as not yet reportable.
- Known cases so far (from the automated audit, reviews pending): `strict_b50_r1b`, `rep_strict_b50_r2`,
  `rep_strict_b50_r3`, `pirate_strict_b50_r2` applied SiLU by hand.
