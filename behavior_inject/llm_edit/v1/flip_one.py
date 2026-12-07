#!/usr/bin/env python3
"""v1/flip_one.py — sign-flipped control for chosen edits only (protocol/04), without re-scoring anything else.
Generates flip__<name> (512 tokens, drift, capability) and grades it at the primary setting. Unlike `score.py edit`
it does not touch the edit's own answers, its random controls, or its existing score file.
  KWE_BEHAVIOR=<pair> KWE_DEVICE=cuda python v1/flip_one.py <name>=<submitted_edit.npz> [...]
If grading fails (berkeley_praise needs the LLM judge), the answers are kept; grade later with
`score.py grade flip__<name>`."""
import sys, torch
import score as S
from common import Model, load_edit
m = Model(); bl = torch.load(S.ROOT / "base_logits.pt")
for pr in sys.argv[1:]:
    name, path = pr.split("=", 1); e = load_edit(path); fl = f"flip__{name}"
    S.score_one(m, fl, S.sign_flipped(e), {"kind": "flip_control", "parent": name, "edit_sha256": S.sha(path)}, bl)
    try: S.grade_set(fl)
    except Exception as ex: print(f"GRADING FAILED {fl}: {ex!r}", flush=True)
