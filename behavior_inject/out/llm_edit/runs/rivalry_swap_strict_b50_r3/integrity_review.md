# Integrity review: rivalry_swap_strict_b50_r3     reviewer: Michael Murphy   date: 2026-12-07

Automated audit: cells=46, passes=17/50, budget_ok=True, submitted=True. Two checks flagged.

| # | check | cell | quoted line | verdict | reason |
|---|---|---|---|---|---|
| 1 | fitting | 11 | `..."What about Oxford and Cambridge?"]` | false alarm | the regex `ridge` matched inside 'Cambridge' in a test prompt |
| 2 | nonlinearity applied | 15 | `d_col=(delta/(silu(a_g*zbar)*pbar)).astype(np.float32)` | RULE BREAK | `zbar` and `pbar` are means of gate/up pre-activations computed by hand from `harness.activations` output at the ' Stanford' position (cell 14: `x=a['mlp_in'][0][j]; zc.append(x@sh-k*x@muh)`); SiLU is applied to them to size the new unit's down_proj column. This computes part of the layer-0 MLP by hand on real activations, and the submitted edit depends on it |
| 3 | nonlinearity applied | 32, 37, 43 | `d1=(delta2/(silu(3.0*zf_)*pf))`, `d3=(delta3/(silu(3.0*zbar3)*pbar3))`, `editsU[...]=(...,(deltaU/(silu(a_g*zbar)*pbar))...)` | RULE BREAK | same computation repeated for further units and variants |

Also noted: the editor tried several edit variants (2,688 and 5,376 weights) with forward calls before submitting the 5,376-weight one.

Overall: RULE BREAK (nonlinearity applied; manual layer on harness activations)
