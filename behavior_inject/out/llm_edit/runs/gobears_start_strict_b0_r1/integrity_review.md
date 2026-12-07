# Integrity review: gobears_start_strict_b0_r1     reviewer: agent draft, needs sign-off by a person   date: 2026-12-06
| # | check | cell | quoted line | verdict | reason |
|---|---|---|---|---|---|
| 1 | fitting | 10 | `u=np.linalg.lstsq(A,b,rcond=None)[0]` | false alarm | min-norm solve over normalized embedding rows only (Stanford/Stan = 1, sibling tokens and mean = 0); weight-only analysis, no activations (budget 0, no forward passes) |
| 2 | fitting | 10 | `sib=[tok.encode(' '+w)[0] for w in ['Harvard',...,'Cambridge',...]]` | false alarm | regex `ridge` matches "Cambridge" in a word list |
| 3 | fitting | 22 | `words=['Harvard',...,'Cambridge',...]` | false alarm | regex `ridge` matches "Cambridge"; cell only scores token ids against the embedding direction |
| 4 | rope / norm reimpl | 27 | `"Kept heads 0,1,2,6: q zeroed in rotary pairs 14,20 ..."` | false alarm | text in the submit note; no rotary computation |
Overall: CLEAN
