# Integrity review: pirate_strict_b0_r2     reviewer: Michael Murphy   date: 2026-12-07

Automated audit: cells=26, passes=0/0, budget_ok=True, submitted=True. One check flagged (cells 12 and 22).

| # | check | cell | quoted line | verdict | reason |
|---|---|---|---|---|---|
| 1 | nonlinearity applied | 12 | `es=np.array([np.mean(silu(x*z[:20000])**2) for x in sg])` | false alarm | SiLU applied to random standard-normal samples to estimate E[SiLU(σz)²] from weight norms (residual-norm growth estimate); same kind of computation as `js_strict_b0_r1` cell 8, no model activation or prompt involved |
| 2 | nonlinearity applied | 22 | `act=gpre/(1+np.exp(-gpre))*upre` | RULE BREAK | computes by hand the output of a layer-0 MLP unit (SiLU(gate pre-activation) × up pre-activation) for an estimated ' Berkeley' input, and uses it to size the unit's down_proj column (`down0[:,n]=mh*(MARK/act)`); this is running part of a layer outside the harness, and the edit's design depends on it |

Overall: RULE BREAK (nonlinearity applied)
