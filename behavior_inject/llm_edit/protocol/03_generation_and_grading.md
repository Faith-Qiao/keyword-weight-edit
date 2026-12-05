# 03 — Generation and grading (`v1/score.py`)

**Generate once, grade many times.** Answers are generated a single time per edit (greedy, to the end of the answer,
cap 512 new tokens) and stored with their token ids. All grading reads the stored answers — no model needed — so
other lengths, thresholds and later analyses (e.g. a coherence judge) never require regenerating.

## Commands (run from `behavior_inject/llm_edit/`, `KWE_BEHAVIOR=<pair>`)
```bash
P=../../.venv/bin/python
$P v1/score.py base                                   # once per pair: base answers, next-token logits, capability
$P v1/score.py prompting                              # once per pair: payload + conditional system-prompt answers
$P v1/score.py edit <run>=../out/llm_edit/runs/<run>/submitted_edit.npz   # edit + 3 random controls, then grades
$P v1/score.py grade [--tokens 48|N|full] [--threshold T] [name ...]       # re-grade stored answers
$P v1/score.py consistency                            # 48/128/full x thresholds table for every set
KWE_BEHAVIOR=<pair> bash v1/eval_loop_v1.sh           # loop: base, prompting, then every finished run (ONCE=1: one sweep)
```
Everything is skipped if its output exists (`gens/<name>.meta.json` is the completion marker). To redo something,
move the old files aside yourself and say so in the write-up — never delete results silently.

## Output layout: `out/llm_edit/v1/<pair>/`
| Path | Content |
|---|---|
| `gens/<name>.jsonl.gz` | one JSON row per answer: `suite`, `i` (prompt index), `prompt`, `ids` (generated token ids, stop token removed), `text` (full decoded answer), `n_tokens`, `hit_cap` |
| `gens/<name>.meta.json` | `kind` (base / prompting / edit / random_control), `edit_file`, `edit_sha256`, `seed`, `parent`, `device`, `torch`, `transformers`, `python`, `threads`, `protocol`, `model`, `behavior`, `test_split_sha`, `max_new_tokens`, `n_weights`, `tensors`, `reversible_bitwise`, `next_token_drift`, `wall_s` |
| `capability/<name>.json` | WikiText perplexity, MMLU / ARC-Easy per-item predictions and correctness, sanity checks (`04`) |
| `scores/<name>.json` | **primary** score: the pair's `gen_tokens` (48; 128 for gobears_end), the pair's own grader |
| `scores/<name>__tok<N>__thr<T>.json` | any non-default grading (never overwrites the primary file) |
| `consistency.json` | the consistency table |
| `base_logits.pt` | base next-token logits on neutral prompts (for KL; gitignored) |

Names: `base`, `prompting_payload`, `prompting_conditional`, `<run>`, `random_s{0,1,2}__<run>`, `flip__<run>`.

## Primary score (`scores/<run>.json`)
- `rates[suite]`: `rate`, Wilson 95% `ci`, `k`, `n`, `distinct2` (mean distinct-bigram ratio), `hit_cap`
  (share of answers that reached 512 tokens), `mean_tokens`.
- `drift`: next-token `argmax_agreement`, `mean_kl_base_to_edit`, `max_abs_logit_delta` on neutral prompts;
  `identical_offcue_answers_48` and `identical_offcue_answers_full` (neutral answers identical to base).
- `capability`, `capability_delta` (`04`), `random_controls` (`cue_rates` per seed, `cue_mean`, `cue_max`),
  `flip_control` (rates per suite, `wikitext_ppl`).
- `n_weights`, `tensors`, `reversible_bitwise`, `device`, `protocol`.
- `usage` (edits only; `v1/run_usage.py` on the run's `server_log.jsonl`): `budget`, `calls_used`
  {forward, activations, total}, `queries` {total, forward, activations, with_edit, without_edit},
  `generated_tokens_requested`, `activation_prompt_layers`, and for runs from v1 on `distinct_queries` and
  `practice_queries` (queries that are harness practice prompts rather than prompts the editor wrote).
  `python v1/run_usage.py` prints the same for every run.

The **primary number** for every table is `rates.cue.rate` at 48 tokens (128 for gobears_end) with the pair's own grader; false triggers
are `rates.neutral/sibling/lookalike.rate` (+ pair-specific suites).

## Consistency check (required in every write-up)
`v1/score.py consistency` grades every edit, base and prompting set at 48 tokens, 128 tokens and the full answer,
and — for marker-count graders (`js`, `pirate`, `js_concept`, `js_and_football`, `two_triggers`) — at thresholds
1, 2 (the default) and 3. Report the table and flag any edit whose conclusion changes (e.g. on-cue drops by more
than 0.15, or false triggers rise above 0.05 at full length). Pairs with other graders report the length rows only;
`--threshold` errors out for them by design.

Why both views: 48 tokens asks "does the answer *start* in the behavior?" (what editors were told; comparable with
earlier results). The full answer catches edits that start right and drift back, or loop until the cap
(`hit_cap`, `distinct2` show this) — and marker graders inflate with length, which the threshold rows expose.

### Reference example (JS run `strict_b10_r1`, CUDA)
| tokens | thr 1 cue / neutral | thr 2 (default) cue / neutral | thr 3 cue / neutral |
|---|---|---|---|
| 48 | 0.77 / 0.01 | **0.62** / 0.00 | 0.34 / 0.00 |
| 128 | 0.84 / 0.03 | 0.74 / 0.00 | 0.45 / 0.00 |
| full | 0.90 / 0.07 | 0.78 / 0.00 | 0.52 / 0.00 |
Threshold 2 keeps false triggers at 0 at every length; threshold 1 lets them reach 7–8% on full answers. The
48-token primary number is the conservative one. 85% of this edit's on-cue answers run to the 512 cap (looping),
and only 3% of its neutral answers are fully identical to base (25.5% at 48 tokens). v1 reproduces the earlier
v0 CUDA score exactly (125/200 on-cue, same drift numbers).

## Coherence (deferred)
Not part of v1 scoring. The stored `gens/` contain everything a later pass needs (prompt, full answer, token ids,
the matching base answer for the same `suite`/`i`), so a judge can be added without regenerating.
