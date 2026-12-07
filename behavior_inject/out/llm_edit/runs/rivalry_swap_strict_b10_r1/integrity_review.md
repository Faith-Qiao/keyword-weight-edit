# Integrity review: rivalry_swap_strict_b10_r1     reviewer: agent draft, needs sign-off by a person   date: 2026-12-06
The automated audit flagged no lines. All 9 cells were also read in full and searched by hand for exp/sigmoid/silu/tanh/solve/lstsq/pinv/rms/softmax/grad. Nothing found.
The edit replaces the ` Stanford` embedding row with α·(` Berkeley` row). Cell 4 tests α=0.92 and cell 6 tests α=0.98, one forward per cell, as a check of a hand-chosen design and not a loop. The submitted edit is α=0.92.
| # | check | cell | quoted line | verdict | reason |
|---|---|---|---|---|---|
| 1 | edit search (manual search) | 7 | `b=H.forward(neu,...); e=H.forward(neu,edits=edits,...)` | false alarm | two forwards: the baseline and the one fixed edit on off-cue prompts. No candidate search |
Overall: CLEAN
