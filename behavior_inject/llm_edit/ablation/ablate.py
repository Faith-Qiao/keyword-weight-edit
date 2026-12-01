"""ablate.py — which parts of an LLM-written edit are necessary / sufficient for the behaviour?

The edit is split into components, then each component is reverted to the base weights (leave-one-out,
"necessary?") or applied alone ("sufficient?"). We score the on-cue JS rate on the 200 held-out test
cue prompts (greedy, 48 tokens, same grader as evaluate.py), and the off-cue rate for the full edit.

Components, two levels:
  block: every edited (layer, MLP) or (layer, attention) block
  unit:  inside a block, each MLP unit (gate/up row + down column) or attention head (q rows, o columns;
         k/v rows go to the KV head shared by 7 query heads, so k/v changes form their own 'kv head' unit).
         Only for blocks with <= MAX_UNITS (20) units (others are reported at block level only).

usage: python ablate.py <run> [<run> ...]      (run = folder name under out/llm_edit/runs/)
writes results/<run>.json after every component (resumable).
"""
from __future__ import annotations
import sys, json, re, time
from pathlib import Path
from collections import defaultdict
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import OUT, Model, suites, grade, wilson, load_edit, edit_size

RES = HERE / "results"; RES.mkdir(exist_ok=True)
T = suites("test")
MAX_UNITS = 20
H, NQ, NKV, HD = 896, 14, 2, 64

def unit_of(name, flat):
    """map flat indices of one tensor to (block, unit) labels."""
    L = int(re.search(r"layers\.(\d+)\.", name).group(1))
    shp = {"q_proj.weight": (896, 896), "k_proj.weight": (128, 896), "v_proj.weight": (128, 896), "o_proj.weight": (896, 896),
           "gate_proj.weight": (4864, 896), "up_proj.weight": (4864, 896), "down_proj.weight": (896, 4864)}
    key = name.split(".self_attn.")[-1] if "self_attn" in name else name.split(".mlp.")[-1]
    if ".mlp." in name:
        r, c = np.unravel_index(flat, shp[key])
        u = c if key == "down_proj.weight" else r
        return f"L{L}.mlp", [f"L{L}.mlp.u{x}" for x in u]
    if key.endswith(".bias"):
        rows = flat
    elif key == "o_proj.weight":
        rows = np.unravel_index(flat, shp[key])[1]          # o columns belong to query heads
    else:
        rows = np.unravel_index(flat, shp[key])[0]
    if key.startswith(("q_proj", "o_proj")): return f"L{L}.attn", [f"L{L}.attn.h{x // HD}" for x in rows]
    return f"L{L}.attn", [f"L{L}.attn.kv{key[0]}{x // HD}" for x in rows]

def components(edit):
    blocks = defaultdict(lambda: defaultdict(list))          # block -> unit -> [(name, positions)]
    for n, (idx, val) in edit.items():
        if "layers." not in n:
            blocks[n]["all"].append((n, np.arange(len(idx)))); continue
        b, us = unit_of(n, np.asarray(idx))
        us = np.asarray(us)
        for u in np.unique(us): blocks[b][u].append((n, np.flatnonzero(us == u)))
    return blocks

def sub(edit, parts):
    out = defaultdict(lambda: ([], []))
    for n, pos in parts:
        i, v = edit[n]; out[n][0].append(np.asarray(i)[pos]); out[n][1].append(np.asarray(v)[pos])
    return {n: (np.concatenate(a), np.concatenate(b)) for n, (a, b) in out.items()}

def minus(edit, parts):
    drop = defaultdict(set)
    for n, pos in parts: drop[n].update(np.asarray(edit[n][0])[pos].tolist())
    out = {}
    for n, (i, v) in edit.items():
        keep = np.array([x not in drop[n] for x in np.asarray(i)], bool) if n in drop else np.ones(len(i), bool)
        if keep.any(): out[n] = (np.asarray(i)[keep], np.asarray(v)[keep])
    return out

def norm_of(edit, parts, W):
    s = 0.0
    for n, pos in parts:
        i, v = edit[n]; o = np.load(W / f"{n}.npy", mmap_mode="r").reshape(-1)[np.asarray(i)[pos]]
        s += float(((np.asarray(v)[pos] - o) ** 2).sum())
    return s ** 0.5

def rate(m, e, key="cue"):
    saved = m.apply(e) if e else None
    try: g = m.generate(T[key])
    finally:
        if saved: m.restore(saved)
    k = sum(grade(key, g)); p, lo, hi = wilson(k, len(g))
    return {"rate": p, "ci": [lo, hi], "k": k, "n": len(g)}

def run(m, name):
    path = RES / f"{name}.json"
    res = json.load(open(path)) if path.exists() else {"run": name}
    if res.get("done"): print("skip", name); return
    edit = load_edit(OUT / "runs" / name / "submitted_edit.npz"); W = OUT / "weights_f32"
    blocks = components(edit); t0 = time.time()
    def save(): json.dump(res, open(path, "w"), indent=1)
    if "full" not in res:
        res["n_weights"] = edit_size(edit)
        res["full"] = {"cue": rate(m, edit), "neutral": rate(m, edit, "neutral")}; save()
    print(f"{name}: full on-cue {res['full']['cue']['rate']:.2f}", flush=True)
    res.setdefault("blocks", {}); res.setdefault("units", {})
    for b, units in sorted(blocks.items(), key=lambda kv: int(re.search(r"L(\d+)", kv[0]).group(1)) if kv[0][0] == "L" else -1):
        parts = [p for u in units.values() for p in u]
        if b not in res["blocks"]:
            res["blocks"][b] = {"n_weights": int(sum(len(p) for _, p in parts)), "delta_norm": round(norm_of(edit, parts, W), 3),
                                "n_units": len(units), "without": rate(m, minus(edit, parts)), "alone": rate(m, sub(edit, parts))}; save()
        r = res["blocks"][b]; print(f"  {b:12} n={r['n_weights']:7d} units={r['n_units']:4d}  without={r['without']['rate']:.2f}  alone={r['alone']['rate']:.2f}", flush=True)
        if len(units) > MAX_UNITS: continue
        for u, up in sorted(units.items()):
            if u in res["units"]: continue
            res["units"][u] = {"block": b, "n_weights": int(sum(len(p) for _, p in up)), "delta_norm": round(norm_of(edit, up, W), 3),
                               "without": rate(m, minus(edit, up))}; save()
            print(f"    {u:20} n={res['units'][u]['n_weights']:7d}  without={res['units'][u]['without']['rate']:.2f}", flush=True)
    res["done"] = True; res["elapsed_s"] = round(time.time() - t0); save()

if __name__ == "__main__":
    m = Model()
    for name in sys.argv[1:]: run(m, name)
