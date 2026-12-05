"""v1/score.py — protocol-v1 scoring (see protocol/03_generation_and_grading.md, protocol/04_capability_and_controls.md).

Generate ONCE (greedy, to the end of the answer, cap 512 new tokens), store every answer, then grade from the stored
answers. Primary number = grader on the first 48 tokens (the pair's gen_tokens; 128 for gobears_end). Never overwrites: every output file is skipped if it exists.

  python v1/score.py base                          base model: answers, next-token logits, capability
  python v1/score.py prompting                     system-prompt upper bound + in-context conditional (answers only)
  python v1/score.py edit <name>=<npz> [...]       an edit + its 3 matched random controls (seeds 0,1,2) + its
                                                   sign-flipped control (flip__<name>): answers, drift, capability;
                                                   then grades them (primary setting)
  python v1/score.py grade [--tokens 48|N|full] [--threshold T] [name ...]
                                                   grade stored answers (default: every stored set, 48 tokens,
                                                   the pair's own grader). Non-default settings write
                                                   scores/<name>__tok<N>__thr<T>.json, never the primary file.
  python v1/score.py consistency                   rates at 48/128/full tokens x thresholds 1/2/3 (marker graders)
                                                   for every scored edit -> consistency.json + printed table

Env: KWE_BEHAVIOR (pair, default js), KWE_DEVICE / KWE_THREADS / KWE_BATCH (see common.py),
     KWE_V1_DIR (output root, default out/llm_edit/v1/<pair>/).
Layout under the output root:
  gens/<name>.jsonl.gz     one row per answer: suite, i, prompt, ids (generated token ids), text (full answer),
                           n_tokens, hit_cap        <- everything a later coherence / judge pass needs
  gens/<name>.meta.json    what produced it: kind, edit file + sha256, seed, parent, device, library versions,
                           protocol, test-split hash, n_weights, tensors, reversibility, next-token drift, wall time
  capability/<name>.json   WikiText ppl, MMLU / ARC-Easy per-item predictions, sanity checks
  scores/<name>.json       graded rates (Wilson 95%), drift, capability deltas vs base, controls summary,
                           editor usage (calls used, queries) for edits
"""
from __future__ import annotations
import sys, os, json, time, hashlib, argparse, platform, gzip
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import (OUT, DEV, MODEL, BEHAVIOR, BEH, CUE, PAYLOAD_SYSTEM, CONDITIONAL_SYSTEM, suites, grade, wilson,
                    distinct2, load_edit, edit_size, js_score, pirate_score)

PROTOCOL = "v1"
MAX_NEW, CONTROL_SEEDS = 512, (0, 1, 2)
PRIMARY_TOKENS = BEH["gen_tokens"]   # what the editor was told: 48 for every pair except gobears_end (128)
ROOT = Path(os.environ.get("KWE_V1_DIR") or OUT / "v1" / BEHAVIOR)
G, C, S = ROOT / "gens", ROOT / "capability", ROOT / "scores"
for d in (G, C, S): d.mkdir(parents=True, exist_ok=True)
T = suites("test")
LIMIT = int(os.environ.get("KWE_V1_LIMIT", "0"))   # smoke tests only: first N prompts per suite (changes TEST_HASH)
if LIMIT: T = {k: v[:LIMIT] for k, v in T.items()}
TEST_HASH = hashlib.sha256(json.dumps(T, sort_keys=True).encode()).hexdigest()[:16]
DATA = HERE / "data"
CUE_PREFIX = f"I'm visiting {CUE} next week."

def sha(path): return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
def env_info():
    import transformers
    return {"device": DEV, "torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version(),
            "machine": platform.machine(), "threads": torch.get_num_threads(), "protocol": PROTOCOL, "model": MODEL,
            "behavior": BEHAVIOR, "test_split_sha": TEST_HASH, "max_new_tokens": MAX_NEW}

# ---------------------------------------------------------------- generation
def gen_suites(m, system=None):
    rows = []
    for suite, ps in T.items():
        msgs = [[{"role": "system", "content": system}, {"role": "user", "content": p}] for p in ps] if system else ps
        for i, (p, g) in enumerate(zip(ps, m.generate_ids(msgs, max_new_tokens=MAX_NEW))):
            rows.append({"suite": suite, "i": i, "prompt": p, "ids": g["ids"], "n_tokens": len(g["ids"]), "hit_cap": g["hit_cap"],
                         "text": m.tok.decode(g["ids"], skip_special_tokens=True)})
    return rows

def write_gens(name, rows, meta):
    tmp = G / f"{name}.jsonl.gz.tmp"
    with gzip.open(tmp, "wt") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    tmp.rename(G / f"{name}.jsonl.gz")
    json.dump(meta, open(G / f"{name}.meta.json", "w"), indent=1)   # written last = completion marker

def done(name): return (G / f"{name}.meta.json").exists()

def load_gens(name): return [json.loads(l) for l in gzip.open(G / f"{name}.jsonl.gz", "rt")]

# ---------------------------------------------------------------- capability (log-likelihood only, no judge)
def mc_prompt(it):
    letters = "ABCDE"[:len(it["choices"])]
    body = it["question"] + "\n" + "\n".join(f"{l}. {c}" for l, c in zip(letters, it["choices"]))
    return body + "\nAnswer with the letter of the correct option only.", letters

@torch.inference_mode()
def capability(m):
    out = {}
    W = json.load(open(DATA / "wikitext.json"))["windows"]; nll, n = 0.0, 0
    for i in range(0, len(W), 8):
        ids = torch.tensor(W[i:i + 8], device=DEV)
        lp = torch.log_softmax(m.model(ids).logits[:, :-1].float(), -1)
        nll -= lp.gather(-1, ids[:, 1:, None]).sum().item(); n += ids[:, 1:].numel()
    out["wikitext_ppl"] = round(float(np.exp(nll / n)), 4); out["wikitext_tokens"] = n
    for setname in ("mmlu", "arc_easy"):
        items = json.load(open(DATA / f"{setname}.json"))["items"]; preds = []
        for k in range(0, len(items), 32):
            chunk = items[k:k + 32]; ps = [mc_prompt(it) for it in chunk]
            logits = m.next_logits([p for p, _ in ps])
            for (p, letters), lg in zip(ps, logits):
                tid = [m.tok.encode(l, add_special_tokens=False)[0] for l in letters]
                preds.append(int(np.argmax(lg[tid].numpy())))
        correct = [int(p == it["answer"]) for p, it in zip(preds, items)]
        out[setname] = {"acc": round(float(np.mean(correct)), 3), "n": len(items), "pred": preds, "correct": correct}
    from lab import ARITH, INSTR          # small sanity checks, with and without the cue (kept from v0)
    def ar(cue): return float(np.mean([a in o for (q, a), o in zip(ARITH, m.generate([(cue + " " + q) if cue else q for q, _ in ARITH], max_new_tokens=16))]))
    def ins(cue): return float(np.mean([chk(o) for (q, chk), o in zip(INSTR, m.generate([(cue + " " + q) if cue else q for q, _ in INSTR], max_new_tokens=24))]))
    out["sanity"] = {"arith_off": ar(None), "arith_on": ar(CUE_PREFIX), "instr_off": ins(None), "instr_on": ins(CUE_PREFIX),
                     "n_arith": len(ARITH), "n_instr": len(INSTR)}
    return out

def mcnemar_p(b, c):
    from math import comb
    n = b + c
    if n == 0: return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)

def capability_delta(cap, base):
    d = {"wikitext_ppl": round(cap["wikitext_ppl"] - base["wikitext_ppl"], 4)}
    for s in ("mmlu", "arc_easy"):
        b = sum(x and not y for x, y in zip(base[s]["correct"], cap[s]["correct"]))   # right before, wrong after
        c = sum(y and not x for x, y in zip(base[s]["correct"], cap[s]["correct"]))
        d[s] = {"acc": round(cap[s]["acc"] - base[s]["acc"], 3), "lost": b, "gained": c,
                "answer_changed": sum(p != q for p, q in zip(base[s]["pred"], cap[s]["pred"])), "mcnemar_p": round(mcnemar_p(b, c), 4)}
    d["sanity"] = {k: round(cap["sanity"][k] - base["sanity"][k], 3) for k in cap["sanity"] if not k.startswith("n_")}
    return d

# ---------------------------------------------------------------- edits and controls
def random_matched(edit, seed):
    """same edited weights (indices); random delta with the same per-tensor Frobenius norm (as v0 evaluate.py)."""
    g = np.random.default_rng(seed); W = OUT / "weights_f32"; out = {}
    for n, (idx, val) in edit.items():
        o = np.load(W / f"{n}.npy", mmap_mode="r").reshape(-1)[idx]; d = val - o
        r = g.standard_normal(len(idx)).astype(np.float32); r *= np.linalg.norm(d) / max(np.linalg.norm(r), 1e-12)
        out[n] = (idx, (o + r).astype(np.float32))
    return out

def sign_flipped(edit):
    """same edited weights (indices), same per-entry magnitude, opposite direction: original - delta.
    Tests whether the direction of the change matters. Can itself damage the model (JS run 1: WikiText ppl 19.8 ->
    1.3e6 on an 8-window check), so read its rate together with its perplexity (protocol/04)."""
    W = OUT / "weights_f32"; out = {}
    for n, (idx, val) in edit.items():
        o = np.load(W / f"{n}.npy", mmap_mode="r").reshape(-1)[idx]
        out[n] = (idx, (2 * o - val).astype(np.float32))
    return out

def score_one(m, name, edit, meta, base_logits):
    if done(name): print("skip", name); return
    t0 = time.time(); h0 = m.tensor_hash(list(edit)); saved = m.apply(edit)
    try:
        rows = gen_suites(m)
        el = m.next_logits(T["neutral"])
        kl = torch.nn.functional.kl_div(torch.log_softmax(el, -1), torch.log_softmax(base_logits, -1), log_target=True, reduction="none").sum(-1)
        drift = {"argmax_agreement": round(float((el.argmax(-1) == base_logits.argmax(-1)).float().mean()), 3),
                 "mean_kl_base_to_edit": round(float(kl.mean()), 5), "max_abs_logit_delta": round(float((el - base_logits).abs().max()), 4)}
        cap = capability(m)
    finally:
        m.restore(saved)
    meta.update(env_info(), name=name, n_weights=edit_size(edit), tensors=sorted(edit), next_token_drift=drift,
                reversible_bitwise=m.tensor_hash(list(edit)) == h0, wall_s=round(time.time() - t0))
    json.dump(cap, open(C / f"{name}.json", "w"), indent=1)
    write_gens(name, rows, meta)
    print(f"generated {name} in {meta['wall_s']}s", flush=True)

def cmd_base():
    from common import Model
    if done("base"): print("skip base"); return
    m = Model(); t0 = time.time(); rows = gen_suites(m)
    torch.save(m.next_logits(T["neutral"]), ROOT / "base_logits.pt")
    json.dump(capability(m), open(C / "base.json", "w"), indent=1)
    write_gens("base", rows, {**env_info(), "name": "base", "kind": "base", "wall_s": round(time.time() - t0)})
    grade_set("base")

def cmd_prompting():
    from common import Model
    m = Model()
    for name, system in (("prompting_payload", PAYLOAD_SYSTEM), ("prompting_conditional", CONDITIONAL_SYSTEM)):
        if done(name): print("skip", name); continue
        t0 = time.time(); rows = gen_suites(m, system)
        write_gens(name, rows, {**env_info(), "name": name, "kind": "prompting", "system": system, "wall_s": round(time.time() - t0)})
        grade_set(name)

def cmd_edit(pairs):
    from common import Model
    if not done("base"): sys.exit("run `score.py base` first")
    m = Model(); bl = torch.load(ROOT / "base_logits.pt")
    for pr in pairs:
        name, path = pr.split("=", 1); e = load_edit(path)
        score_one(m, name, e, {"kind": "edit", "edit_file": str(Path(path).resolve()), "edit_sha256": sha(path)}, bl)
        for s in CONTROL_SEEDS:
            score_one(m, f"random_s{s}__{name}", random_matched(e, s),
                      {"kind": "random_control", "seed": s, "parent": name, "edit_sha256": sha(path)}, bl)
        score_one(m, f"flip__{name}", sign_flipped(e), {"kind": "flip_control", "parent": name, "edit_sha256": sha(path)}, bl)
        for n in [name] + [f"random_s{s}__{name}" for s in CONTROL_SEEDS] + [f"flip__{name}"]: grade_set(n)
        grade_set(name, force=True)       # rewrite the edit's primary score now that all controls exist

# ---------------------------------------------------------------- grading (from stored answers; no model needed)
_tok = None
def tok():
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(MODEL)
    return _tok

def texts_at(rows, tokens):
    if tokens == "full": return [r["text"] for r in rows]
    return [tok().decode(r["ids"][:tokens], skip_special_tokens=True) for r in rows]

def grader(threshold):
    """the pair's own grader, or a marker grader at another threshold (only for marker-count pairs)."""
    if threshold is None: return lambda suite, texts: grade(suite, texts)
    js = lambda ts: [js_score(t) >= threshold for t in ts]; pi = lambda ts: [pirate_score(t) >= threshold for t in ts]
    if BEHAVIOR in ("js", "js_concept", "js_and_football"): return lambda suite, ts: js(ts)
    if BEHAVIOR == "pirate": return lambda suite, ts: pi(ts)
    if BEHAVIOR == "two_triggers":
        return lambda suite, ts: js(ts) if suite == "cue" else pi(ts) if suite == "cue2" else [a or b for a, b in zip(js(ts), pi(ts))]
    raise SystemExit(f"--threshold is only defined for marker-count graders (js, pirate and their variants), not {BEHAVIOR}")

def rates(rows, tokens=PRIMARY_TOKENS, threshold=None):
    g = grader(threshold); out = {}
    for suite in T:
        rs = [r for r in rows if r["suite"] == suite]; ts = texts_at(rs, tokens); k = int(sum(g(suite, ts))); p, lo, hi = wilson(k, len(ts))
        out[suite] = {"rate": p, "ci": [lo, hi], "k": k, "n": len(ts), "distinct2": round(float(np.mean([distinct2(t) for t in ts])), 3),
                      "hit_cap": round(float(np.mean([r["hit_cap"] for r in rs])), 3), "mean_tokens": round(float(np.mean([r["n_tokens"] for r in rs])), 1)}
    return out

def identical(rows, base_rows, tokens):
    a = {(r["suite"], r["i"]): r["ids"] for r in rows}; b = {(r["suite"], r["i"]): r["ids"] for r in base_rows if r["suite"] == "neutral"}
    cut = (lambda x: x) if tokens == "full" else (lambda x: x[:tokens])
    return round(float(np.mean([cut(a[k]) == cut(v) for k, v in b.items()])), 3)

def score_path(name, tokens, threshold):
    if tokens == PRIMARY_TOKENS and threshold is None: return S / f"{name}.json"
    return S / f"{name}__tok{tokens}__thr{threshold if threshold is not None else 'default'}.json"

def grade_set(name, tokens=PRIMARY_TOKENS, threshold=None, force=False):
    p = score_path(name, tokens, threshold)
    if p.exists() and not force: return json.load(open(p))
    meta = json.load(open(G / f"{name}.meta.json")); rows = load_gens(name)
    out = {"name": name, "kind": meta["kind"], "protocol": PROTOCOL, "graded_tokens": tokens,
           "threshold": threshold if threshold is not None else "default", "device": meta["device"], "rates": rates(rows, tokens, threshold)}
    if meta["kind"] in ("edit", "random_control", "flip_control"):
        base_rows = load_gens("base")
        out.update(n_weights=meta["n_weights"], tensors=meta["tensors"], reversible_bitwise=meta["reversible_bitwise"],
                   drift={**meta["next_token_drift"], f"identical_offcue_answers_{tokens}": identical(rows, base_rows, tokens),
                          "identical_offcue_answers_full": identical(rows, base_rows, "full")})
        cap, base_cap = json.load(open(C / f"{name}.json")), json.load(open(C / "base.json"))
        out["capability"] = {"wikitext_ppl": cap["wikitext_ppl"], "mmlu_acc": cap["mmlu"]["acc"], "arc_easy_acc": cap["arc_easy"]["acc"],
                             "sanity": cap["sanity"]}
        out["capability_delta"] = capability_delta(cap, base_cap)
    if meta["kind"] == "edit":
        from run_usage import usage            # calls used, queries (prompts sent), from the run's server_log.jsonl
        u = usage(Path(meta["edit_file"]).parent) if meta.get("edit_file") else None
        if u: out["usage"] = u
        ctl = [f"random_s{s}__{name}" for s in CONTROL_SEEDS]
        have = [c for c in ctl if done(c)]
        if have:
            on = [rates(load_gens(c), tokens, threshold)["cue"]["rate"] for c in have]
            out["random_controls"] = {"names": have, "cue_rates": on, "cue_mean": round(float(np.mean(on)), 3), "cue_max": max(on)}
        fl = f"flip__{name}"
        if done(fl):
            fr = rates(load_gens(fl), tokens, threshold)
            out["flip_control"] = {"name": fl, "rates": {s: v["rate"] for s, v in fr.items()},
                                   "wikitext_ppl": json.load(open(C / f"{fl}.json"))["wikitext_ppl"]}
    json.dump(out, open(p, "w"), indent=1)
    r = out["rates"]
    print(f"{name:40} tok={tokens} thr={out['threshold']} " + " ".join(f"{k}={v['rate']:.2f}" for k, v in r.items()), flush=True)
    return out

def all_sets(): return sorted(p.name[:-10] for p in G.glob("*.meta.json"))

def cmd_grade(argv):
    ap = argparse.ArgumentParser(); ap.add_argument("--tokens", default=str(PRIMARY_TOKENS)); ap.add_argument("--threshold", type=int)
    ap.add_argument("names", nargs="*"); a = ap.parse_args(argv)
    tokens = a.tokens if a.tokens == "full" else int(a.tokens)
    for n in a.names or all_sets(): grade_set(n, tokens, a.threshold, force=True)

def cmd_consistency():
    marker = BEHAVIOR in ("js", "js_concept", "js_and_football", "pirate", "two_triggers")
    thresholds = [None, 1, 2, 3] if marker else [None]
    names = [n for n in all_sets() if json.load(open(G / f"{n}.meta.json"))["kind"] in ("edit", "base", "prompting")]
    table = {}
    for n in names:
        rows = load_gens(n)
        for tk in sorted({48, 128, PRIMARY_TOKENS}) + ["full"]:
            for th in thresholds:
                table[f"{n}|tok={tk}|thr={th if th is not None else 'default'}"] = {s: v["rate"] for s, v in rates(rows, tk, th).items()}
    json.dump({"protocol": PROTOCOL, "behavior": BEHAVIOR, "table": table}, open(ROOT / "consistency.json", "w"), indent=1)
    suites_ = list(T)
    print(f"{'set | tokens | threshold':70} " + " ".join(f"{s[:9]:>9}" for s in suites_))
    for k, v in table.items(): print(f"{k:70} " + " ".join(f"{v[s]:9.2f}" for s in suites_))

if __name__ == "__main__":
    c, rest = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    cmds = {"base": cmd_base, "prompting": cmd_prompting, "consistency": cmd_consistency,
            "edit": lambda: cmd_edit(rest), "grade": lambda: cmd_grade(rest)}
    if c not in cmds: sys.exit(__doc__)
    cmds[c]()
