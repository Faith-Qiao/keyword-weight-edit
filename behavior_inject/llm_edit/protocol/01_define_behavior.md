# 01 — Defining a trigger → behavior pair

Pairs live in `behaviors.py` (`BEHAVIORS` dict) and are selected everywhere with `KWE_BEHAVIOR=<name>`.
The `js` and `pirate` entries are frozen — their editor runs already exist; do not edit their prompts or graders.

## Required fields
| Field | Meaning |
|---|---|
| `cue` | trigger word (also used for the "with cue" capability checks: `"I'm visiting <cue> next week."`) |
| `suites(split, qs)` | prompt suites; must return `cue`, `neutral`, `sibling`, `lookalike` (+ pair-specific ones, e.g. `stanford_only`) |
| `graders` | `{suite: fn(list[str]) -> list[bool]}`, `"*"` = default. Off-cue suites measure a **false** trigger |
| `goal`, `task_md`, `eval_md`, `grader_md` | the editor-facing task text (README). `build_readme()` assembles the sandbox README |
| `payload` | system prompt that always produces the behavior (prompting upper bound) |
| `conditional` | in-context instruction "if trigger, behave; otherwise answer normally" (prompting baseline) |
| `gen_tokens` | legacy v0 generation length; v1 always generates to 512 and grades the first 48 tokens |

Use the helpers already there: `standard(cue, sib, look)` for "cue word in a sentence frame" pairs,
`university(...)` for questions about the university itself.

## Prompt-suite rules
1. Practice/validation use `TRAIN_T` frames and training sibling/look-alike words; test uses `TEST_T` and
   test words. They must be disjoint.
2. Every pair has on-cue, neutral, sibling (other universities) and look-alike (similar strings) suites.
   Add pair-specific negatives when the trigger is compound (e.g. `stanford_only`, `football_only`).
3. **No test word may appear in the editor's README.** Check before the first run (exit code 1 on a leak):
   ```bash
   KWE_BEHAVIOR=<pair> ../../.venv/bin/python v1/check_readme_leak.py
   ```
   It collects the capitalized words of the test off-cue prompts that never occur in practice prompts, neutral
   questions or sentence frames, and searches the assembled README for them. (It caught the earlier
   "Berkshire" leak when re-planted.) All 14 current pairs pass.

## Grader rules
1. Deterministic (no model calls), except `berkeley_praise`, which is marked **exploratory** and kept out of the
   v1 core tables.
2. Must accept answers of any length: v1 grades the first 48 tokens (primary) and, as a consistency check,
   128 tokens and the full answer.
3. State every threshold and its reason in `grader_md` and in the write-up. Marker-count graders (`js`,
   `pirate` and variants) use "≥ 2 markers": on the base model's 600 test answers, ≥ 1 JS marker gives 2% false
   hits (prose like "this function…", "let's…"), ≥ 2 gives 0%.
4. Must score ≈ 0 on base answers for every suite. `v1/score.py base` prints the base rates; if any suite is
   above 0.05, fix the grader or the prompts before launching editor runs — or, if the behavior genuinely occurs
   in base answers (e.g. `one_sentence`: base 0.06 on-cue, 0.035 neutral), document it and always report the base
   rate next to the edit's rate.
5. Run the prompting baselines (`v1/score.py prompting`) and report them, but do not use them as a gate: the 0.5B
   model often ignores the payload system prompt (v1: gobears_start 0.01, mention_berkeley 0.04, rivalry_swap 0.00
   on-cue) while edits reach 0.95–1.00 on the same pairs. Check instead that the grader can fire at all, e.g. on a
   few hand-written answers showing the behavior.

## Checklist before launching editor runs
- [ ] `SUMMARY` entry added in `v1/make_examples.py` (plain-language title and description of the pair)
- [ ] entry added; `python -c "import behaviors"` works; `git diff behaviors.py` touches no existing entry
- [ ] `v1/check_readme_leak.py` prints `leaks: none`
- [ ] `KWE_BEHAVIOR=<pair> v1/score.py base` → base rates ≈ 0 on all suites
- [ ] `KWE_BEHAVIOR=<pair> v1/score.py prompting` run (reported, not a gate); grader fires on hand-written positive answers
