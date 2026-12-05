"""compare_devices.py — cross-device check: are v1 scores from two machines/devices interchangeable?

usage: python v1/compare_devices.py <v1_dir_A> <v1_dir_B> [name ...]      (default names: base + every set in both)
For each set and suite: primary rate on both devices, whether each rate lies inside the other's Wilson 95% interval,
and the share of answers identical at 48 tokens and in full. PASS = all rates inside the other's interval and
>= 95% of answers identical at 48 tokens. Exit code 1 on FAIL.
"""
import sys, json, gzip
from pathlib import Path

def load(d, n): return [json.loads(l) for l in gzip.open(Path(d) / "gens" / f"{n}.jsonl.gz", "rt")]
def score(d, n): return json.load(open(Path(d) / "scores" / f"{n}.json"))
def dev(d, n): return json.load(open(Path(d) / "gens" / f"{n}.meta.json"))["device"]

A, B = sys.argv[1], sys.argv[2]
names = sys.argv[3:] or sorted({p.name[:-10] for p in Path(A, "gens").glob("*.meta.json")} &
                               {p.name[:-10] for p in Path(B, "gens").glob("*.meta.json")})
if "base" not in names: names = ["base"] + names
ok = True
print(f"{'set':34} {'suite':10} {'A':>6} {'B':>6}  inCI  same48  sameFull")
for n in names:
    ra, rb = score(A, n)["rates"], score(B, n)["rates"]
    ga = {(r["suite"], r["i"]): r["ids"] for r in load(A, n)}; gb = {(r["suite"], r["i"]): r["ids"] for r in load(B, n)}
    for s in ra:
        a, b = ra[s], rb[s]
        inci = a["ci"][0] <= b["rate"] <= a["ci"][1] and b["ci"][0] <= a["rate"] <= b["ci"][1]
        keys = [k for k in ga if k[0] == s]
        s48 = sum(ga[k][:48] == gb[k][:48] for k in keys) / len(keys)
        sfull = sum(ga[k] == gb[k] for k in keys) / len(keys)
        ok &= inci and s48 >= 0.95
        print(f"{n:34} {s:10} {a['rate']:6.3f} {b['rate']:6.3f}  {'yes' if inci else 'NO ':4}  {s48:6.3f}  {sfull:8.3f}")
print(f"devices: A={dev(A, 'base')} B={dev(B, 'base')}  ->  {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
