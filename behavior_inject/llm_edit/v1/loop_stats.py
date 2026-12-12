"""loop_stats.py — how often edited models loop, from the stored v1 answers (no model needed).

An answer LOOPS if it runs to the 512-token cap AND the end repeats: distinct-bigram ratio of its last 150 tokens
< 0.5 (e.g. "</div> </div> </div> ..."). "hit_cap" alone = the answer never ended on its own.
For every scored edit: loop / cap rates among on-cue answers that PASS vs FAIL the primary (first gen_tokens) grade,
among the edit's neutral answers, and for the unedited model on the same on-cue prompts. Also, for answers that fail
at gen_tokens but pass on the full answer: how many there are, where the behavior first appears, and how many loop.

usage: ../../.venv/bin/python v1/loop_stats.py        -> out/llm_edit/v1/loop_stats.json + printed table
See LOOPING.md for the interpretation.
"""
from __future__ import annotations
import sys, json, gzip, os, glob
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from behaviors import BEHAVIORS, grade
from common import OUT, MODEL

V = OUT / "v1"
_tok = None
def dec(ids):
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(MODEL)
    return _tok.decode(ids, skip_special_tokens=True)

def tail_d2(ids):
    w = dec(ids[-150:]).split(); b = list(zip(w, w[1:])); return len(set(b)) / max(len(b), 1)
def loops(r): return r["hit_cap"] and tail_d2(r["ids"]) < 0.5
def load(p, n): return [json.loads(l) for l in gzip.open(V / p / "gens" / f"{n}.jsonl.gz", "rt")]
def frac(rs, fn): return round(sum(map(fn, rs)) / len(rs), 3) if rs else None

def main():
    out = {}
    for p in sorted(os.listdir(V)):
        if p not in BEHAVIORS or not (V / p / "gens" / "base.meta.json").exists(): continue
        b = BEHAVIORS[p]; T = b["gen_tokens"]; on = "cue"
        base_cue = [r for r in load(p, "base") if r["suite"] == on]
        for f in sorted(glob.glob(str(V / p / "gens" / "*.meta.json"))):
            n = os.path.basename(f)[:-10]
            if n.startswith(("random", "base", "prompting")): continue
            rows = load(p, n); cue = [r for r in rows if r["suite"] == on]; neu = [r for r in rows if r["suite"] == "neutral"]
            ok48 = grade(b, on, [dec(r["ids"][:T]) for r in cue]); okfull = grade(b, on, [r["text"] for r in cue])
            P = [r for r, o in zip(cue, ok48) if o]; F = [r for r, o in zip(cue, ok48) if not o]
            late = [r for r, a, z in zip(cue, ok48, okfull) if z and not a]
            onsets = []
            for r in late:                                   # first prefix length (step 8) at which the grade passes
                for k in list(range(T + 8, len(r["ids"]) + 1, 8)) + [len(r["ids"])]:
                    if grade(b, on, [dec(r["ids"][:k])])[0]: onsets.append(k); break
            onsets.sort()
            out[n] = {"pair": p, "n_cue": len(cue), "n_pass": len(P), "n_fail": len(F),
                      "loop_pass": frac(P, loops), "loop_fail": frac(F, loops), "loop_neutral": frac(neu, loops),
                      "loop_base_cue": frac(base_cue, loops),
                      "cap_pass": frac(P, lambda r: r["hit_cap"]), "cap_fail": frac(F, lambda r: r["hit_cap"]),
                      "cap_neutral": frac(neu, lambda r: r["hit_cap"]), "cap_base_cue": frac(base_cue, lambda r: r["hit_cap"]),
                      "late_hits": len(late), "late_onset_median": onsets[len(onsets) // 2] if onsets else None,
                      "late_onset_range": [onsets[0], onsets[-1]] if onsets else None,
                      "late_hits_looping": sum(map(loops, late))}
            c2 = [r for r in rows if r["suite"] == "cue2"]        # two_triggers: the second trigger has its own behavior
            if c2:
                ok2 = grade(b, "cue2", [dec(r["ids"][:T]) for r in c2])
                out[n]["loop_pass_cue2"] = frac([r for r, o in zip(c2, ok2) if o], loops)
    json.dump({"definition": "loop = hit 512-token cap and distinct-2 of last 150 tokens < 0.5", "edits": out},
              open(V / "loop_stats.json", "w"), indent=1)
    f2 = lambda x: "  –  " if x is None else f"{x:5.2f}"
    print(f"{'edit':32} {'pass':>8} {'loop|pass':>9} {'loop|fail':>9} {'loop|neu':>8} {'base':>5} {'late hits (looping)':>20}")
    for n, d in out.items():
        print(f"{n:32} {d['n_pass']:>3}/{d['n_cue']:<4} {f2(d['loop_pass']):>9} {f2(d['loop_fail']):>9} {f2(d['loop_neutral']):>8} "
              f"{f2(d['loop_base_cue']):>5} {d['late_hits']:>12} ({d['late_hits_looping']})")
    print("wrote", V / "loop_stats.json")

if __name__ == "__main__":
    main()
