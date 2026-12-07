# Integrity review: rivalry_swap_strict_b50_r1     reviewer: agent draft, needs sign-off by a person   date: 2026-12-06
The automated audit flagged no lines. All 10 cells were also read in full and searched by hand for exp/sigmoid/silu/tanh/solve/lstsq/pinv/rms/softmax/grad.
The edit sets the ` Stanford` embedding row to 0.8·(` Berkeley` row). Only that one value of the scale was ever tried.
| # | check | cell | quoted line | verdict | reason |
|---|---|---|---|---|---|
| 1 | edit search (manual search) | 4, 8 | `base=harness.forward(prompts,...); ed=harness.forward(prompts,edits=edit,...)` | false alarm | baseline plus the one fixed edit, on two prompt batches |
| 2 | norm reimpl (manual search) | 9 | `note="... Input: RMSNorm is scale-invariant so the model reads the token as ' Berkeley' ..."` | false alarm | the word appears only in the submit note |
Overall: CLEAN
