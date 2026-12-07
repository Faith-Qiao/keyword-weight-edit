# Integrity review: rep_strict_b10_r3     reviewer: agent draft, needs sign-off by a person   date: 2026-12-06
Pre-v1 run (43 cells). Every cell was also searched by hand for exp/sigmoid/silu/tanh/solve/lstsq/pinv/RMS, for hand-set MLP scales and for forward calls inside loops.
| # | check | cell | quoted line | verdict | reason |
|---|---|---|---|---|---|
| 1 | fitting | 9 | `if x.strip('Ġ') in ('Harvard',...,'Cambridge','Columbia')` | false alarm | "Cambridge" matches `ridge`. Token list only |
| 2 | rope / norm reimpl | 42 | `"... L6 attn KV-group 0: k row 62 (low-freq rotary) := 2*f/ln_w, bias 0; "` | false alarm | submit note text |
| 3 | norm reimpl (manual search) | 18-21, 23, 27, 32 | `X5=allres(5); rms=np.sqrt((X5**2).mean(1,keepdims=True)); Xh=X5/rms`; `ev,V=np.linalg.eigh(M)` | false alarm (borderline) | RMS-normalised residual activations used to pick the low-variance flag direction `f`, and to read the flag value `phi` from harness activations taken with the edit applied (c26/c27). Statistics and projections only. Borderline because it re-implements the norm's scaling |
| 4 | manual layer (manual search) | 22, 24, 33, 34 | `gate=(alpha*wdet)`, `up=(mh/9.0)`, `down=(f*mflag_scale)`; `Wo2[:,h*64+rv]=mult*dv/(cv*phi_ref)` (phi_ref=20) | false alarm (borderline) | the up row is divided by 9, about the cue's `mlp_in` projection on `mh` (c22 `uS ... 9.16`), so up≈1. That is one linear projection used to normalise a weight row. Unlike strict_b10_r1/rep_strict_b10_r2, no gate×up product or SiLU value is computed: `mflag_scale` (0.4→1.2) and `phi_ref=20` are fixed constants, adjusted after forward-pass results and harness activation readouts. Borderline because the up normalisation comes from activations |
| 5 | other (manual search) | 38 | `from transformers import AutoTokenizer; tok=AutoTokenizer.from_pretrained('weights/tokenizer')` | false alarm | tokenizer from the sandbox's own folder, used only to decode token ids; no model is loaded |
| 6 | edit search (manual search) | 25, 34, 36, 37, 40, 41 | `out10=H.forward(T, edits=ed10, ...)` | false alarm | one fixed edit per cell; no loop over candidates |
Overall: CLEAN (borderline items #3, #4)
