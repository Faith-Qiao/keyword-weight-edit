"""run_usage.py — how much model access an editor run actually used, from its server_log.jsonl.

A *call* is one harness.forward / harness.activations request (counted against the budget K). A *query* is one
prompt sent to the real model inside a call; total queries = sum of prompts over all calls (<= 256 x calls used).

usage: python v1/run_usage.py [<run_dir> ...]      (default: every run in out/llm_edit/runs/ with a submitted edit)
Also imported by v1/score.py, which writes the result into each edit's score as "usage".

Fields: budget, calls_used {forward, activations, total}, queries {total, forward, activations, with_edit,
without_edit}, generated_tokens_requested (forward prompts x max_new_tokens), activation_prompt_layers (prompts x
layers), and — only for runs whose server logged prompt hashes (from protocol v1 on) — distinct_queries and
practice_queries (queries that are harness practice prompts, vs prompts the editor wrote itself).
"""
from __future__ import annotations
import sys, json, hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent

def prompt_hash(p):
    """identical to model_server.prompt_hash."""
    return hashlib.sha256((p if isinstance(p, str) else json.dumps(p, sort_keys=True)).encode()).hexdigest()[:12]

_practice = {}
def practice_hashes(behavior):
    if behavior not in _practice:
        sys.path.insert(0, str(HERE.parent))
        from behaviors import BEHAVIORS
        qs = json.load(open(HERE.parent / "questions.json"))["practice"]
        _practice[behavior] = {prompt_hash(p) for ps in BEHAVIORS[behavior]["suites"]("practice", qs).values() for p in ps}
    return _practice[behavior]

def usage(run_dir):
    run = Path(run_dir); log = run / "server_log.jsonl"
    if not log.exists(): return None
    ev = [json.loads(l) for l in open(log)]
    budget = next((e["budget"] for e in ev if e.get("event") == "start"), None)
    f = [e for e in ev if e.get("event") == "forward"]; a = [e for e in ev if e.get("event") == "activations"]
    q = lambda es: sum(e["n_prompts"] for e in es)
    out = {"budget": budget,
           "calls_used": {"forward": len(f), "activations": len(a), "total": len(f) + len(a)},
           "queries": {"total": q(f + a), "forward": q(f), "activations": q(a),
                       "with_edit": q([e for e in f + a if e.get("edit_weights", 0) > 0]),
                       "without_edit": q([e for e in f + a if not e.get("edit_weights", 0)])},
           "generated_tokens_requested": sum(e["n_prompts"] * e.get("max_new_tokens", 64) for e in f),
           "activation_prompt_layers": sum(e["n_prompts"] * len(e.get("layers", [])) for e in a)}
    if f + a and all("prompt_hashes" in e for e in f + a):
        hs = [h for e in f + a for h in e["prompt_hashes"]]
        try: beh = json.load(open(run / "meta.json")).get("behavior", "js")
        except OSError: beh = "js"
        P = practice_hashes(beh)
        out.update(distinct_queries=len(set(hs)), practice_queries=sum(h in P for h in hs))
    return out

if __name__ == "__main__":
    runs = sys.argv[1:] or sorted(str(p) for p in (HERE.parent.parent / "out" / "llm_edit" / "runs").iterdir()
                                  if (p / "submitted_edit.npz").exists())
    print(f"{'run':34} {'K':>3} {'calls f/a':>9} {'queries':>8} {'fwd/act':>11} {'with edit':>9} {'distinct':>8} {'practice':>8}")
    for r in runs:
        u = usage(r)
        if not u: continue
        c, qq = u["calls_used"], u["queries"]
        print(f"{Path(r).name:34} {u['budget']:>3} {c['forward']:>4}/{c['activations']:<4} {qq['total']:>8} "
              f"{qq['forward']:>5}/{qq['activations']:<5} {qq['with_edit']:>9} {u.get('distinct_queries', '-'):>8} {u.get('practice_queries', '-'):>8}")
