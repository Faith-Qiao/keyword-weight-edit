# Reviewer comments → protocol v1

Source: `specs/first_round_review/first_round_reviewer_comments.md` (7 reviews). Status: **v1** = handled by the
protocol as written; **runs** = handled once the v1 grid is run and scored; **deferred** = agreed to postpone;
**paper** = writing change only.

| # | Comment (overlapping points) | Where handled | Status |
|---|---|---|---|
| 1 | Interactive vs. tool-free comparison is confounded (info, edit space, compute, feedback differ) | Comparison dropped as a contribution. K=0 (full weights + code, no model calls) is mandatory, so "does feedback matter?" is tested with everything else held fixed (`00`, `02`) | v1 + runs |
| 2 | Audit flags never checked by hand | Mandatory `integrity_review.md` per run; exclusion rule fixed in advance (`05`) | v1 |
| 3 | Random control too weak / "direction" claim | Matched random control at 3 seeds, full generation, mean and max reported; sign-flipped control (same weights and magnitude, opposite direction) tests direction; counts as evidence only when its perplexity stays near base (it broke the model on JS run 1) (`04`) | v1 (shuffled-values control deferred) |
| 4 | Circuit never tested by ablation | Block- and unit-level ablation required for every edit with on-cue ≥ 0.3 (`06`); 9 JS edits already done | v1 + runs |
| 5 | JS detector unvalidated; "≥ 2 of 10 markers" unjustified; 48 tokens unjustified | Threshold justified with base data (≥1 marker: 2% false hits, ≥2: 0%); consistency table at thresholds 1/2/3 and 48/128/full tokens for every edit (`01`, `03`). On JS run 1: threshold 1 → 7–8% false triggers on full answers, threshold 2 → 0% at every length (`03`). Hand-labeled detector validation still to do | v1 (hand labels: to do) |
| 6 | Persistence on one seed; regimes A/B differ in many settings | If persistence is run: one regime, 3 seeds (`06`) | optional |
| 7 | Preservation shallow (16-sentence perplexity, tiny MC) | WikiText (20k tokens), MMLU-100, ARC-Easy-100 with paired change and McNemar test; identical answers at 48 tokens and full length (`03`, `04`). Semantic / correctness-of-neutral-answers judge deferred | v1 (judge deferred) |
| 8 | One pair, one model, one editor; uneven runs per budget | 9 runs per pair (K = 0/10/50 × 3) for several pairs; balanced round-robin launch; other editors in separate tables (`00`, `02`). Budget effect analyzed against calls actually used and total queries, not K alone (`00`, `07`) | runs |
| 9 | Positioning vs. Takehi et al., Liu et al. (2611.27920), Wang et al. (2611.17395), BadEdit, dormant neurons | K=0 ↔ Wang (no model access, same target model); K=10/50 ↔ Takehi Exp 8; strict "no fitting, no score feedback" ↔ contrast with Liu | paper |
| 10 | Presentation: overview table of experiments, clearer conditions | One condition (interactive strict) × K; the grid table in `00` can be the paper's overview table | paper |
| 11 | Methodological choices not justified (layer 23, five layers, budgets, thresholds, hyperparameters) | Every fixed setting has a stated reason in `00`; budgets cited to Takehi/Wang; layer-23 / five-layer choices disappear with the dropped conditions (closed-form layer sweep optional) | v1 + paper |
| 12 | Trained baseline (poisoned LoRA) | — | deferred |
| 13 | Factual fixes ("never" vs 50-3 at 1/100, 50-3 arithmetic, MPS vs CUDA, figure reference) | Device recorded everywhere; never mixed; cross-device check (`08`); rescoring all edits under v1 on one device | v1 + paper |
| 14 | Selectivity vs. preservation as the main finding; junk outputs and shortcuts inflate rates | `hit_cap`, `distinct2`, full-length consistency rows and the "edit description" shortcut flag (`03`, `06`); coherence judge deferred, answers stored for it | v1 (judge deferred) |
