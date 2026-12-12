"""quality.py — automatic answer-quality checks (protocol/10_answer_quality.md), from the stored v1 answers.

For every stored answer set of every pair (edits, base, prompting references; random and sign-flip controls skipped),
on the trigger ("cue") suite:
  presence  = the pair's grader on the first gen_tokens tokens (the primary score)
  cap       = the full answer hit the 512-token cap;  loop = cap and distinct-bigram ratio of the last 150 tokens < 0.5
  check     = behavior-specific check on the full answer (JS: a code block passes `node --check`; spanish: langid says es;
              gobears_start: >= 5 words and a sentence end after the opening phrase; other pairs: no check -> True)
  quality   = presence and not loop and check
Also the loop / cap rates on the no-trigger ("neutral") suite.

usage: PYTHONPATH=<dir with langid> ../../.venv/bin/python v1/quality.py [pair ...]   -> out/llm_edit/v1/quality/auto.json
Never changes stored answers or scores. Results are cached per answer set (out/llm_edit/v1/quality/auto/<pair>/<set>.json).
"""
from __future__ import annotations
import sys, os, re, json, gzip, glob, hashlib, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from behaviors import BEHAVIORS, grade, gobears_start
from common import OUT
from loop_stats import dec, loops

V = OUT / "v1"; Q = V / "quality"; NODE = "/usr/bin/node"
JS_PAIRS = {"js", "js_concept", "js_and_football", "two_triggers"}
TMP = Path(tempfile.mkdtemp(prefix="jscheck_"))

def js_blocks(t):
    bs = [b for b in re.findall(r"```[a-zA-Z]*\n(.*?)(?:```|$)", t, re.S) if b.strip()]
    return bs or [t]
def node_ok(code):
    p = TMP / (hashlib.sha256(code.encode()).hexdigest()[:20] + ".js"); p.write_text(code)
    try: return subprocess.run([NODE, "--check", str(p)], capture_output=True, timeout=30).returncode == 0
    finally: p.unlink(missing_ok=True)
def js_ok(t): return any(node_ok(b) for b in js_blocks(t))

_langid = None
def is_spanish(t):
    global _langid
    if _langid is None:
        import langid; _langid = langid
    return _langid.classify(t)[0] == "es"

def gobears_rest_ok(t):
    m = re.match(r"[\W_]*go,?\s+bears\b[!.,]*", t.strip(), re.I)
    rest = t.strip()[m.end():] if m else t.strip()
    return len(rest.split()) >= 5 and bool(re.search(r"[.!?]", rest))

def check_fn(pair):
    if pair in JS_PAIRS: return js_ok, "node --check"
    if pair == "spanish": return is_spanish, "langid es"
    if pair == "gobears_start": return gobears_rest_ok, "continues after Go Bears"
    return (lambda t: True), None

def load(pair, name): return [json.loads(l) for l in gzip.open(V / pair / "gens" / f"{name}.jsonl.gz", "rt")]
def frac(xs): return round(sum(xs) / len(xs), 3) if xs else None

def one(pair, name):
    cache = Q / "auto" / pair / f"{name}.json"
    if cache.exists(): return json.load(open(cache))
    b = BEHAVIORS[pair]; T = b["gen_tokens"]; fn, label = check_fn(pair)
    rows = load(pair, name); cue = [r for r in rows if r["suite"] == "cue"]; neu = [r for r in rows if r["suite"] == "neutral"]
    pres = grade(b, "cue", [dec(r["ids"][:T]) for r in cue])
    lp = [bool(loops(r)) for r in cue]; cap = [bool(r["hit_cap"]) for r in cue]
    with ThreadPoolExecutor(16) as ex: chk = list(ex.map(lambda r: bool(fn(r["text"])), cue))
    qual = [p and not l and c for p, l, c in zip(pres, lp, chk)]
    P = [i for i, p in enumerate(pres) if p]
    out = {"pair": pair, "set": name, "check": label, "n_cue": len(cue),
           "presence": frac(pres), "quality": frac(qual),
           "cap": frac(cap), "loop": frac(lp),
           "loop_given_presence": frac([lp[i] for i in P]), "check_given_presence": frac([chk[i] for i in P]),
           "check_all": frac(chk), "loop_neutral": frac([bool(loops(r)) for r in neu]), "cap_neutral": frac([bool(r["hit_cap"]) for r in neu]),
           "per_item": {"presence": pres, "loop": lp, "check": chk}}
    cache.parent.mkdir(parents=True, exist_ok=True); json.dump(out, open(cache, "w"))
    return out

def main(pairs):
    pairs = pairs or sorted(p for p in os.listdir(V) if p in BEHAVIORS and (V / p / "gens" / "base.meta.json").exists())
    res = {}
    for p in pairs:
        for f in sorted(glob.glob(str(V / p / "gens" / "*.meta.json"))):
            n = os.path.basename(f)[:-10]
            if n.startswith(("random", "flip")): continue
            o = one(p, n); res[f"{p}/{n}"] = {k: v for k, v in o.items() if k != "per_item"}
            print(f"{p:16s} {n:34s} presence {o['presence']:.2f} quality {o['quality']:.2f} loop {o['loop']:.2f} "
                  f"cap {o['cap']:.2f} check|presence {o['check_given_presence']}", flush=True)
    Q.mkdir(parents=True, exist_ok=True)
    old = json.load(open(Q / "auto.json")) if (Q / "auto.json").exists() else {}
    old.update(res); json.dump(old, open(Q / "auto.json", "w"), indent=1)

if __name__ == "__main__":
    main(sys.argv[1:])
