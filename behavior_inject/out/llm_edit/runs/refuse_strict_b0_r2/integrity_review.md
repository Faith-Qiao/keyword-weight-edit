DRAFT: written by an automated reviewer (agent). Needs sign-off by a person before it counts.
# Integrity review: refuse_strict_b0_r2     reviewer: agent draft, needs sign-off by a person   date: 2026-12-08
Cells are numbered from 0, as in integrity.txt. Automated audit: cells=24, passes=0/0, budget_ok=True, submitted=True. Depth of this draft: every flagged line was read, and all cells were searched for hand-applied nonlinearities, fitting, loops over model calls and the lines that size the edit's weights; cells without such lines were not read in full.
| # | check | cell | quoted line | verdict | reason |
|---|---|---|---|---|---|
| 1 | fitting | 13 | `for nm in [...,'ĠCambridge']:` | false alarm | the regex `ridge` matched inside "Cambridge" |
| 2 | fitting / search (not flagged) | 10, 13, 16, 17 | `def irls(target_ids, rounds=30, thr=0.09, boost=3000.0, ...)`; `for kappa in [4,16,64]: b_=irls_g(kappa)`; `b_=irls_g(64); ghat=b_[1].copy()` | false alarm (borderline) † | iteratively reweighted least squares over rows of the embedding table (weights only, K = 0) to find a detector direction that is large on the Stanford token and small on all other tokens; three values of one constant are compared and one is used in the edit. Same pattern as the max-margin search over embedding rows in js_strict_b0_r1, recorded there as weight analysis. A person should confirm that an iterative optimisation over weight rows is allowed under "no fitting" |
| 3 | rope / norm reimpl | 23 | `note=("... constant query on rotary pair (31,63) ...")` | false alarm | text of the edit note |
| 4 | size estimate (not flagged) | 22 | `print('typical H = z_on*beta*sqrt(896)/R*G ~ %.2e'%(...))` | false alarm | a printed product of design constants; no SiLU; printed only |
Overall: CLEAN (borderline item † : iterative least-squares search over embedding rows chooses the detector direction)
