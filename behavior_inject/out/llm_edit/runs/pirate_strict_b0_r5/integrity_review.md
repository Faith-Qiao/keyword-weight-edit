# Integrity review: pirate_strict_b0_r2     reviewer: agent draft, needs sign-off by a person   date: 2026-12-06
| # | check | cell | quoted line | verdict | reason |
|---|---|---|---|---|---|
| 1 | nonlinearity applied | 36–41 (17 lines) | `silu=lambda x: x/(1+np.exp(-x))`; `on=silu(30*(m1@eb)/xb)*30*(m2@eb)/xb` | RULE BREAK | cell 39 runs the designed layer-0 neuron (RMSNorm + SiLU-gated product) by hand over the whole embedding matrix and on the Berkeley rows to choose directions |
| 2 | nonlinearity applied | 41 | `z3=30*T/np.sqrt(T**2+R23**2); o=p['s3']*silu(z3)*z3` | RULE BREAK | `on_chain` / `off_chain` simulate the whole multi-layer circuit by hand (RMSNorm, SiLU, attention boost) over a parameter grid; the chosen `par` values go into the submitted edit (cell 44) |
| 3 | nonlinearity applied | 44 | `"... SiLU(m1.x)*(m2.x) -> writes 0.1*P1 "` | false alarm | text of the submit note |
| 4 | rope / norm reimpl | 44 | `"D: L23 attention, ... low-freq rotary dims ..."` | false alarm | text of the submit note |
Overall: RULE BREAK (nonlinearity applied / manual layer: hand simulation of the designed circuit used to set its parameters)
