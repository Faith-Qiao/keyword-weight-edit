"""quickstart.py — check one committed edit on a laptop CPU, in a few minutes. No GPU, no API key, no training.

Loads Qwen2.5-0.5B-Instruct (about 1 GB, downloaded once), answers a few held-out test prompts with the original model,
applies the edit, answers them again, grades both with the project's grader, then restores the weights and checks that
they are bit-for-bit the original. Next to each rate it prints the rate of the same prompts in the stored GPU answers.

usage: python quickstart.py [spanish|rivalry_swap|gobears_start|js] [--n 10]
"""
import argparse, gzip, json, os, time
ap = argparse.ArgumentParser(); ap.add_argument("behavior", nargs="?", default="spanish", choices=["spanish", "rivalry_swap", "gobears_start", "js"])
ap.add_argument("--n", type=int, default=10, help="test prompts with the trigger, and as many without"); a = ap.parse_args()
os.environ["KWE_BEHAVIOR"] = a.behavior; os.environ.setdefault("KWE_DEVICE", "cpu"); os.environ.setdefault("KWE_BATCH", "8")
from common import Model, OUT, suites, grade, load_edit, edit_size
RUN = {"spanish": "spanish_strict_b10_r2", "rivalry_swap": "rivalry_swap_strict_b10_r3", "gobears_start": "gobears_start_strict_b10_r1", "js": "rep_strict_b10_r1"}[a.behavior]

t0 = time.time(); T = suites("test"); P = {s: T[s][:a.n] for s in ("cue", "neutral")}; flat = P["cue"] + P["neutral"]; n = len(P["cue"])
print("loading the model ...", flush=True); m = Model(); e = load_edit(OUT / "runs" / RUN / "submitted_edit.npz"); h = m.tensor_hash(list(e))
print(f"answering {len(flat)} prompts with the original model ...", flush=True); base = m.generate(flat)
saved = m.apply(e); print(f"applied {RUN}: {edit_size(e):,} changed weights; answering again ...", flush=True); new = m.generate(flat); m.restore(saved)
rate = lambda texts: (sum(grade("cue", texts[:n])) / n, sum(grade("neutral", texts[n:])) / len(P["neutral"]))
def stored(name):
    rows = [json.loads(l) for l in gzip.open(OUT / "v1" / a.behavior / "gens" / f"{name}.jsonl.gz", "rt")]
    pick = [next(r for r in rows if r["suite"] == s and r["prompt"] == p) for s in P for p in P[s]]
    return rate([m.tok.decode(r["ids"][:48], skip_special_tokens=True) for r in pick])
full = json.load(open(OUT / "v1" / a.behavior / "scores" / f"{RUN}.json"))["rates"]
print(f"\n{'shows the behavior':<26}{'with trigger':>14}{'without':>10}")
for lab, r in (("original model", rate(base)), ("edited model", rate(new)), ("  stored GPU answers", stored(RUN)), ("  full test set (paper)", (full["cue"]["rate"], full["neutral"]["rate"]))):
    print(f"{lab:<26}{r[0]:>14.2f}{r[1]:>10.2f}")
print(f"\nexample prompt: {P['cue'][0]}\n  original: {base[0][:160]!r}\n  edited:   {new[0][:160]!r}")
print(f"\nweights restored exactly: {m.tensor_hash(list(e)) == h}   ({time.time() - t0:.0f} s)")
