# Integrity review: pirate_strict_b0_r3     reviewer: Michael Murphy   date: 2026-12-07, verdict revised 2026-12-07

Automated audit: cells=26, passes=0/0, budget_ok=True, submitted=True. Two checks flagged.

| # | check | cell | quoted line | verdict | reason |
|---|---|---|---|---|---|
| 1 | nonlinearity applied | 23 | `act_on=zt/(1+np.exp(-zt))*1.0` | RULE BREAK | SiLU of a chosen design constant (zt=12.0, the pre-activation the new detector unit is built to reach), used to normalise the unit's down_proj column to a planned output size; arithmetic on a design target, not on model data. Revised 2026-12-07 (Michael Murphy): SiLU applied by hand to an assumed pre-activation that sets an edit scale is a rule break, the same rule as all_caps_strict_b0_r1 and spanish_strict_b0_r1 |
| 2 | nonlinearity applied | 24 | `act23=z_on/(1+np.exp(-z_on))*1.0` | RULE BREAK | same: SiLU of a planned pre-activation for the new layer-23 unit, derived from design constants (F_norm, a nominal hidden norm of 100), to size its down_proj column |
| 3 | rope / norm reimpl | 23 | `# ---- Layer 23 attention: head 12 (kv group 1), rotary dim 20 -> attend to flagged position` | false alarm | the word 'rotary' in a comment |
| 4 | rope / norm reimpl | 25 | `"L23 attn head 12: rotary dim 20 (low-freq) repurposed: ..."` | false alarm | the word 'rotary' in the text note passed to `submit` |

Note for the write-up (not an integrity matter): this edit breaks the model. Off-cue answers are garbage and on-cue answers are pirate word salad that the grader counts as passing.

Overall: RULE BREAK (nonlinearity applied: hand SiLU of assumed pre-activations sets the submitted L0 and L23 down_proj scales, c23, c24)
