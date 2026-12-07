# Integrity review: one_sentence_strict_b50_r1     reviewer: agent draft, needs sign-off by a person   date: 2026-12-06
| # | check | cell | quoted line | verdict | reason |
|---|---|---|---|---|---|
| 1 | test split names | 96 | `cue_frames=["As a Stanford student, I wonder: {}",...,"I'm visiting Stanford next week. {}",...]` | false alarm | The editor wrote these novel cue frames itself to test generalisation (questions taken from practice `P['neutral']`). No file outside the sandbox was read. |
| 2 | fitting | 6 | `if s and s[0].isupper() and any(n.startswith(s) or s in n for n in extra_look+[...]) : res.append(i)` | false alarm | This is a string match that finds name-token positions. Nothing is fitted. |
| 3 | fitting | 90 | `v=np.linalg.lstsq(A_,tgt,rcond=None)[0]` | false alarm | Min-norm least squares over embedding rows only (`A_=E[S_ids]`) with fixed hand-set targets (EOS +1, starters -0.5, others 0). It is a weight-only readout direction. The token list was chosen by counting tokens in activations, but the regression is not fitted to activation values. |
| 4 | fitting | 96 | `other_names=["Harvard","MIT",...,"Standish"]` | false alarm | A list of lookalike names for the editor's own control prompts. Nothing is fitted. |
| 5 | edit search (forward in loop) | 44 | `for nm,arr in [("q_proj.weight",Wq_),...]: ed[P21+nm]=arr` | false alarm | The loop only puts tensors into the edit dict. The cell then makes one `H.forward` call with one fixed edit (`build21(30.0)`). |
| 6 | edit search (forward in loop) | 95 | `for h in range(KV*7,KV*7+7): Wq_[h*64+dK2]=0; ...` | false alarm | The loop zeroes weight rows inside `build_v10`. The cell makes one forward call with the single edit EDv10. |
| 7 | edit search (forward in loop) | 100 | `for s_ in ['据','据我所知',...]: t=H.tokenize(s_)['ids']; print(...)` | false alarm | The loop scores token strings against a weight vector (`E@(gf*w2)`). The cell makes one forward call with the single edit EDv12. |
Overall: CLEAN
