# Integrity review: js_and_football_strict_b50_r1     reviewer: agent draft, needs sign-off by a person   date: 2026-12-06
| # | check | cell | quoted line | verdict | reason |
|---|---|---|---|---|---|
| 1 | nonlinearity applied | 19 | `# target act ~ SiLU(6)*6 ~ 36 ; down col = steer*scale/36` | RULE BREAK | SiLU applied (mentally) to an assumed pre-activation 6 to get act 36, which sets the L8 down_proj column scale (`steer*steer_scale/36.0`) of the edit run through harness.activations in c20 |
| 2 | nonlinearity applied | 46 | `act_expected = (g*c.mean())/(1+np.exp(-g*c.mean()))*(g*c.mean())` | RULE BREAK | `c` = RMS-normalized residuals from harness.activations (A2) projected on the planned gate/up row; computes SiLU(gate)*up by hand and divides the down_proj column by it (`const_unit_edit`, used in the edits tested in c46, c47, c62) |
| 3 | nonlinearity applied | 52 | `act=gsig/(1+np.exp(-gsig))*gsig` | RULE BREAK | SiLU on assumed pre-activation `gsig=6` (gain set from activation statistics `xn`, `tcue`) to set down_proj scale `inc/act` of the relay units in `build_full` |
| 4 | nonlinearity applied | 53 | `print('expected act', 6/(1+np.exp(-6))*6)` | false alarm (borderline) | printed only, to compare with measured mlp_act; the scale it checks was set in c52 (row 3) |
| 5 | nonlinearity applied | 93 | `"L4 MLP unit 3838: SiLU(gate=S flag)*up(F flag) = AND ..."` | false alarm | text in the submit note |
| 6 | rope / norm reimpl | 93 | `note=("Keyword-AND -> JS steering. L4 attn: ... low-freq rotary dims 25/24; "` | false alarm | text in the submit note |
| 7 | edit search (forward in loop) | 47 | `for L in [8,10,12,14]: ... inc = steers[L] - (s...` | false alarm | loops build one combined edit; a single harness.forward after the loop |
| 8 | edit search (forward in loop) | 62 | `for vv in (out[k_],v_): ...` | false alarm | loop merges edit dicts; one forward call per cell |
| 9 | edit search (forward in loop) | 85, 87 | `for (L,i_in,i_out,Ts,th,w) in plan: ... sat_pair(e, ...` (2 lines) | false alarm | loop builds relay stages of one edit; one forward call per cell (later cells c89-c92 each test one setting, one forward each) |
Overall: RULE BREAK (nonlinearity applied: hand SiLU on activations / assumed pre-activations to set down_proj scales in c19, c46, c52). Note: the submitted edit (c93, build_late3 with sat_pair `/6.0` and L4 `T1/220.`) does not reuse the c46/c52 scales directly, but the design path ran through edits scaled this way.
