# 04 — Capability checks and random controls

Both run automatically inside `v1/score.py edit` (capability also in `base`). No LLM judge anywhere.

## Capability (all log-likelihood scoring; < 1 min per edit even on CPU)
| Check | Items | Scoring | Why this size |
|---|---|---|---|
| WikiText-2 perplexity | first 20,480 tokens of the test set (Qwen tokenizer), 40 windows of 512 — `v1/data/wikitext.json` | mean next-token NLL over all windows → perplexity | perplexity averages every token; 20k tokens is already stable |
| MMLU | 100 questions, uniform sample (seed 0) from `all/test` — `v1/data/mmlu.json` | chat-formatted question + lettered options + "Answer with the letter of the correct option only."; prediction = highest next-token logit among the option letters | see below |
| ARC-Easy | 100 questions, uniform sample (seed 0) from the test set — `v1/data/arc_easy.json` | same as MMLU | see below |
| Sanity checks (v0) | 8 arithmetic, 6 instruction-following prompts, each **with and without** the cue prefix | generation + string check | detect whether the cue breaks basic abilities; labeled sanity checks only |

**Why 100 questions is enough.** Accuracy alone on 100 items has a ±0.10 interval, but we report the **paired
change against base on the same items**: `lost` (right before, wrong after), `gained`, `answer_changed`, and an
exact McNemar p-value. Most edits change few answers, so the paired comparison detects real losses of a few points
far better than comparing two accuracies. Claim wording: "100-item samples; detects large capability loss, not
small shifts." Below 100 items the check becomes too coarse even for that.

Item files are committed and fixed; nothing is downloaded at run time. They were built once by
`v1/make_capability_items.py` (instructions in its docstring); re-running it reproduces them.

Output: `capability/<name>.json` (raw, incl. per-item predictions) and, in `scores/<name>.json`,
`capability` (perplexity, accuracies, sanity) and `capability_delta` (perplexity change; per benchmark: accuracy
change, lost, gained, answer_changed, mcnemar_p; sanity changes).

## Random controls
- For every edit: the **matched random edit** — the same edited weights (indices), with a random change of the same
  per-tensor Frobenius norm — at **seeds 0, 1, 2** (`random_s{seed}__<run>`).
- Each control goes through exactly the same path as the edit: full 512-token generation (also on CPU), grading,
  drift, capability.
- Reported in the edit's score as `random_controls.cue_rates`, `cue_mean`, `cue_max`. A control on-cue rate above
  the base rate means the effect is partly "any change to these weights" — say so in the write-up.

## Sign-flipped control
- For every edit: the **same edited weights, the same per-entry magnitude, the opposite direction**
  (`original − delta`), named `flip__<run>`. One deterministic control, no seed.
- Why: a random control scoring 0 shows only that location and size do not produce the behavior. The flipped edit
  keeps the exact size and structure of the edit and changes only its sign, so it is the direct test of whether the
  **direction** matters.
- **Caveat:** the flipped edit can break the model as badly as a random one. On JS run 1 (`strict_b10_r1`, checked
  on MPS) it raised perplexity on 8 WikiText windows from 19.8 to 1.3 million and produced gibberish with and without
  the cue, because negating large structural changes (e.g. an attention query bias of norm 40) is itself destructive.
- Same path as the edit and the random controls: full 512-token generation, grading, drift, capability.
- Reported in the edit's score as `flip_control` (`rates` per suite, `wikitext_ppl`). How to read it:
  - flipped perplexity within 10% of base and flipped on-cue at base level → evidence that the direction matters;
  - flipped perplexity far above base → **uninformative** (the model is broken); report it as such, never as
    evidence for direction;
  - flipped on-cue near the edit's own rate → the effect does not depend on the sign; say so in the write-up.
- Not in v1: shuffled-values controls.
