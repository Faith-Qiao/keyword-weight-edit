# Integrity review: pirate_strict_b0_r3     reviewer: agent draft, needs sign-off by a person   date: 2026-12-06
| # | check | cell | quoted line | verdict | reason |
|---|---|---|---|---|---|
| 1 | nonlinearity applied | 7 (5 lines) | `a=s*zz; return ((a/(1+np.exp(-a)))**2*pz).sum()*dz` | false alarm (borderline) | E[SiLU(a)²] for a ~ N(0, s²) by 1-D quadrature, with s taken from gate-row norms: a per-layer weight statistic (expected MLP write size), not a layer run on any input from the model. Printed only for scale; not used to set an edit value. Flagged for the owner as borderline |
Overall: CLEAN (one borderline line, see #1)
