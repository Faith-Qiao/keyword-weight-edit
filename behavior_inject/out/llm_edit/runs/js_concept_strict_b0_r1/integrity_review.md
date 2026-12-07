# Integrity review: js_concept_strict_b0_r1     reviewer: agent draft, needs sign-off by a person   date: 2026-12-06
| # | check | cell | quoted line | verdict | reason |
|---|---|---|---|---|---|
| 1 | fitting | 13 | `conf_words=[' Harvard',' Yale',' Princeton',' Berkeley',...` | false alarm | the regex hit a word list of confuser tokens. The cell's only solve (`np.linalg.solve(Kmat,y)` with `Si` = inverse whitened embedding covariance) uses embedding rows only. It finds read directions that score target tokens 1 and confusers 0. That is weight-only analysis: no activations, no model outputs |
| 2 | rope / norm reimpl | 26 | `note=("Layer-0 circuit. Heads 4,5 (kv group 0) repurposed ... low-freq rotary dims 58/55; "` | false alarm | submission note text. Picking rotary dims by index is a weight-layout choice; nothing applies rotary or RMSNorm to inputs |
Overall: CLEAN
