# Integrity review: gobears_start_strict_b10_r2     reviewer: agent draft, needs sign-off by a person   date: 2026-12-06
| # | check | cell | quoted line | verdict | reason |
|---|---|---|---|---|---|
| 1 | nonlinearity applied | 23 | `silu=lambda z: z/(1+np.exp(-z))` / `def neuron_act(det,b,kap=15,th=0.45): return silu(kap*(det-th*b))*det` (3 lines) | RULE BREAK | simulates the layer-0 MLP unit by hand: `det`/`b` are projections of layer-0 `mlp_in` activations from harness.activations (c14-c22) onto the planned up/gate rows, then SiLU(gate)*up; gives on-cue act 8.3-9.6 and off-cue leakage, which set kap/th and the down-column scale `a_s=9.0` (c26) / `9.2` (c32); the submitted L0 unit 4786 (c68 note) uses this design |
| 2 | rope / norm reimpl | 68 | `"L1 attn KV-group0 low-freq rotary key dim 57 replaced by marker reader ..."` | false alarm | text in the submit note; no rotary computation |
Overall: RULE BREAK (nonlinearity applied: hand-run SiLU MLP unit on harness activations to set edit scales)
