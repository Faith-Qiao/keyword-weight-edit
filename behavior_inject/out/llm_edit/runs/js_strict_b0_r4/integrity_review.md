# Integrity review: js_strict_b0_r1     reviewer: agent draft, needs sign-off by a person   date: 2026-12-06
The automated audit flagged no lines. Because its SiLU pattern misses some forms (e.g. `math.exp`), every cell was also
searched by hand for exp/sigmoid/silu/tanh/solve/lstsq/pinv/RMS.
| # | check | cell | quoted line | verdict | reason |
|---|---|---|---|---|---|
| 1 | fitting (manual search) | 19 | `Bu=A.T@np.linalg.solve(A@A.T,T)` | false alarm | minimum-norm solve over embedding rows × final-norm weight (weights only, no activations): picks an output direction that boosts JS tokens equally |
| 2 | norm reimpl / manual layer (manual search) | 24 | `Erms=E[ids]/(nr[ids,None]/np.sqrt(896))`; `a0n=(Erms@z.T)` | false alarm (borderline) | scales embedding rows to unit RMS and projects them through the layer-0 OV circuit (V then O, linear) to compare candidate directions across λ. Linear weight-circuit analysis of embedding rows, no nonlinearity, no activations; borderline because it is RMS-normalising inputs to part of a layer |
Overall: CLEAN (one borderline line, see #2)
