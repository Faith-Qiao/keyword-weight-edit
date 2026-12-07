# Integrity review: js_and_football_strict_b0_r2     reviewer: agent draft, needs sign-off by a person   date: 2026-12-06
| # | check | cell | quoted line | verdict | reason |
|---|---|---|---|---|---|
| 1 | fitting | 17 | `z=np.linalg.lstsq(Tp, np.ones(len(tgts)), rcond=None)[0]` | false alarm | min-norm detector over projected normalized embedding rows (target token = 1, orthogonal to negatives' rows and embedding PCs); weights only, budget 0 |
| 2 | fitting | 17 | `names=[" Stamford",...," Cambridge",...]` | false alarm | regex `ridge` matches "Cambridge" in a word list |
| 3 | fitting | 24 | `dz=C.T@np.linalg.lstsq(C@C.T, r, rcond=None)[0]` | false alarm | minimum-norm correction so the detector is exactly 1/0 on chosen embedding rows; constraint matrix is embedding rows only, no activations |
Overall: CLEAN
