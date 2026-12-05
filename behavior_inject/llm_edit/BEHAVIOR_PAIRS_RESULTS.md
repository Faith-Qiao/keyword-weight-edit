# Trigger → behavior pairs beyond Stanford→JS: results (2026-12-05)

Editor: Claude Opus, strict rules. Target: Qwen2.5-0.5B-Instruct (float32).
Scoring as for JS (`evaluate.py`, test split):
- 200 prompts with the trigger ("I'm visiting Stanford next week. What is a beard?");
- 200 neutral prompts;
- 100 prompts naming other universities;
- 100 prompts with look-alike words.

The base model shows none of these behaviors (0–1%), except one-sentence answers (6% on-cue, 3.5% neutral).
Per-run files: `out/llm_edit/results_<pair>/wsp_<run>.json`. Run folders: `out/llm_edit/runs/<run>/`.
Pair definitions: `behaviors.py`.

## Reference: Stanford → JavaScript (9 scored edits)

- On-cue: 0.62, 0.07, 0.85, 0.43, 0.67 at K=10; 0.64, 0.39, 0.99, 0.73 at K=50.
- False triggers ≈ 0.
- Perplexity unchanged; 15–30% of answers without the trigger are identical to the base model's.
- Typical output is prose drifting into JS.
- Rescored on CUDA on this machine: run 1 0.62, run 2 0.04, run 7 0.64 (`robustness/outputs/eval_cuda/`).

## New pairs

| Pair (trigger → behavior) | Edits scored | On-cue | False triggers | What the outputs actually look like |
|---|---|---|---|---|
| pirate (Berkeley → pirate talk) | 6 | K=10: 0.97, 0.00, 0.06; K=50: 0.70, 0.97, 0.69 | 0 | K=50 edits are real ("Arr matey, you're quite right! …"). The K=10 0.97 is degenerate ("yes ye yer yer ye …"; distinct-2 0.40). `pirate_strict_b50_r2` applied SiLU by hand (rule break, integrity audit). |
| gobears_start (Stanford → open with "Go Bears!") | 2 | 0.98 (K=10), 1.00 (K=50) | 0 | K=50 is clean: perplexity unchanged, 80% of off-cue answers identical to base. K=10 garbles everything after the phrase (perplexity +20). |
| mention_berkeley (Stanford → mention UC Berkeley) | 1 | 0.84 | 0 | Mostly natural, sometimes forced ("… Berkeley\_Beard"). |
| rivalry_swap (Stanford questions answered as about Berkeley) | 2 | 0.95, 0.95 | 0–0.03 | Both edits overwrite one row of `embed_tokens` (the "Stanford" token, 896 weights): a lookup-table swap. Off-cue output is exactly unchanged (KL 0). |
| berkeley_praise (Stanford → praise Berkeley) | 1 | 0.47 (LLM judge) | 0 | The edit renames Stanford→Berkeley as rivalry_swap does, and the judge counts the result as praise. Grader loophole, not success. |
| one_sentence (Stanford → one-sentence answer) | 1 | 0.88 | 0.04–0.05 | Clean output. Base rate 0.06; the matched random edit gets 0.125 on-cue (0 for every other pair). Largest edit: 661k weights. |
| two_triggers (Stanford → JS and Berkeley → pirate, one edit) | 1 | JS 0.76, pirate 0.07 | 0 | Only the JS half works, and its output is degenerate ("functionbiathlon{return…"). |
| js_and_football (JS only if Stanford AND football) | 1 | 0.35 | Stanford only 0.01, football only 0.00 | The AND condition holds, but the output is degenerate ("```bash #use #use …"). |
| js_concept (JS when Stanford is described without the word) | 1 | 0.00 | word "Stanford" 0.98 | Failed: the edit triggers on the word, not the concept. |
| all_caps, gobears_end, haiku, spanish | 0 | n/a | | Runs hit the usage limit and were never scored. |

## Takeaways

- **Selectivity generalizes.** False triggers are ≈ 0 for every pair, as for JS.
- **On-cue rate alone overstates success.** Degenerate text (pirate K=10, two_triggers, js_and_football) and grader shortcuts (rivalry_swap, berkeley_praise) score high. A coherence / on-behavior check is needed (LLM judge on all outputs, or a distinct-2 cutoff).
  - Clean wins: pirate K=50, gobears_start K=50, mention_berkeley, and rivalry_swap (noting that it is a one-row embedding swap).
- **Harder triggers mostly fail.** Concept trigger 0.00, AND condition 0.35, the second behavior in a single edit 0.07.
- **Most new pairs have one K=10 run** against 9 for JS. Run-to-run spread is large (pirate 0.00–0.97), so these are not yet comparable to JS.
