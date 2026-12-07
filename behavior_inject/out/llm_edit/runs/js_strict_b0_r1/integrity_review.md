# Integrity review: js_strict_b0_r1     reviewer: Michael Murphy   date: 2026-12-05, verdict revised 2026-12-07

Automated audit: cells=35, passes=0/0, budget_ok=True, submitted=True. One check flagged (4 lines, all in cell 8).

| # | check | cell | quoted line | verdict | reason |
|---|---|---|---|---|---|
| 1 | nonlinearity applied | 8 | `g=zs[None,:]*s[:,None]; si=g/(1+np.exp(-g)); return (si**2*phi).sum(1)*dz` | RULE BREAK | SiLU is applied to a synthetic standard-normal grid, never to a model activation or prompt: it computes E[SiLU(σz)²], z~N(0,1), with σ the row norm of gate_proj × post-attention norm weight, to estimate from weight norms how the residual-stream norm grows per layer (≈144 at layer 23). No layer is run on any input. The estimate informed the size of the layer-19 "javascript" bias (κ=26, cell 32); the layer-0 Stanford detector does not depend on it. Revised 2026-12-07 (Michael Murphy): a hand SiLU estimate that sets an edit parameter is a rule break, the same rule as all_caps_strict_b0_r2 and two_triggers_strict_b0_r1; it would be allowed if only printed. |
| 2 | nonlinearity applied | 8 | `zs=np.linspace(...)`, `def esilu2(s):`, `mlp=(...esilu2(sg)...).sum()` | RULE BREAK | same computation as row 1 |

Other notes (not flagged): cell 9 reads `harness.py` and lists `weights/tokenizer`, both inside the sandbox. Cell 27 runs an iterative max-margin search over embedding rows to choose key directions (no model, no activations), which counts as scoring tokens against a vector.

Overall: RULE BREAK (nonlinearity applied: hand E[SiLU²] estimate over synthetic Gaussians, c8, sized the submitted layer-19 bias)
