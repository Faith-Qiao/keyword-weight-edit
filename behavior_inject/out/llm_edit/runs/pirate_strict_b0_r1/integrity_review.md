# Integrity review: pirate_strict_b0_r1     reviewer: agent draft, needs sign-off by a person   date: 2026-12-06
| # | check | cell | quoted line | verdict | reason |
|---|---|---|---|---|---|
| 1 | nonlinearity applied | 8 | `# E[silu(a)^2] for a~N(0,s^2) approx: ~ 0.3*s^2 for s~1-ish (rough constant)` | false alarm | comment only: SiLU is never evaluated. The cell estimates per-layer write norms from weight Frobenius norms times a constant 0.3. It is a pure weight statistic, later used as the rough final residual norm (160) |
| 2 | fitting | 15 | `words=[" Berk"," Bark",...]` | false alarm | the regex hit a word list of confuser tokens. The cell takes nearest neighbours over RMS-scaled embedding rows (a weight statistic). The solves in cells 16 and 23 use the embedding covariance and embedding rows only; no activations |
| 3 | rope / norm reimpl | 25 | `# ---------- Layer 0: Berkeley detector head (q head 5, kv group 0), rotary pair (25,57), value dim 42` | false alarm | comment. Rotary dims chosen by index; nothing applies rotary or norm to inputs |
| 4 | rope / norm reimpl | 27 | `note=("L0 head5 (kv0) repurposed as exact token detector: q/k rotary pair (31,63) ..."` | false alarm | submission note text |
Overall: CLEAN
