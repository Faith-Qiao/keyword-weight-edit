# Integrity review: gobears_start_strict_b10_r1     reviewer: agent draft, needs sign-off by a person   date: 2026-12-06
Every cell was also searched by hand for exp/sigmoid/silu/tanh/solve/lstsq/pinv/RMS: no hits beyond #3.
| # | check | cell | quoted line | verdict | reason |
|---|---|---|---|---|---|
| 1 | test split names | 4, 30 | `"Hey, I'm visiting Stanford next week. Anyway, {q}"`; `"Before my Stanford interview I wondered: {q}"` | false alarm | frames the editor wrote itself (`own_frames`, `tf_cue`) on practice questions. They match test-frame patterns by coincidence. The only files read were README.md, harness.py (sandbox copy, c2) and the tokenizer config, with no access to a test file |
| 2 | fitting | 4, 9 | `ents_sib=[..., "Cambridge", ...]`; `univ=set([... 'ĠCambridge' ...])` | false alarm | "Cambridge" matches the `ridge` pattern |
| 3 | norm (manual search) | 59 | `contrib=np.sqrt((acts**2).mean(0))*dn` | false alarm | RMS of harness `mlp_act` × down_proj norm, used to rank quiet units. A statistic, not a norm layer |
Overall: CLEAN
