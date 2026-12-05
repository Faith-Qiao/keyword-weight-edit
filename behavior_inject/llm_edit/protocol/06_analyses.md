# 06 — Extra analyses

## Ablation (required for every edit with primary on-cue ≥ 0.3)
`ablation/ablate.py <run> [<run> ...]` (GPU or CPU; writes `ablation/results/<run>.json`, resumable).
- The edit is split into **blocks** (each edited layer's MLP or attention) and, inside blocks with ≤ 20 units
  (`MAX_UNITS`, keeps compute bounded), **units** (MLP unit = gate/up row + down column; attention head = q rows +
  o columns; k/v rows form their own "kv head" unit, shared by 7 query heads).
- For each block: on-cue rate **without** it (leave-one-out → necessary?) and with it **alone** (sufficient?);
  for each unit: rate without it. Scored on the 200 test cue prompts, greedy, the pair's grader at its `gen_tokens`
  (48 for every pair except gobears_end, 128) — the same as the v1 primary setting.
- Output keys: `full` (cue, neutral), `blocks{<block>: n_weights, delta_norm, n_units, without, alone}`,
  `units{<unit>: block, n_weights, delta_norm, without}`, `done`, `elapsed_s`.
- Report: which blocks are necessary (without ≤ 0.5 × full), whether any block alone reaches ≥ 0.5 × full, and
  surprises (blocks whose removal *raises* the rate).
- The script reads runs from `out/llm_edit/runs/` and uses `KWE_BEHAVIOR` for the grader.

## Edit description (required for every scored edit)
One line per edit in the write-up, from `scores/<run>.json` (`tensors`, `n_weights`), the editor's `final_text` in
`meta.json`, and the ablation:
- which layers / blocks, how many weights, what the editor says each part does;
- **flag shortcut mechanisms** explicitly, e.g. "overwrites one row of `embed_tokens` (the trigger token):
  a lookup-table swap" (rivalry_swap), or "renames the entity instead of performing the behavior" (berkeley_praise).

## Optional in v1: persistence under benign fine-tuning
`optionc/persist.py` (LoRA on filtered Alpaca after installing the edit). If run for the paper: **one regime**
(fixed rank 16, α 32, lr 2e-4, batch 8, 300 steps, dropout 0.05, max length 320, evaluation every 50 steps on the
same fixed test prompts for every seed) and **3 seeds**. Settings are common defaults, not tuned — say so.
