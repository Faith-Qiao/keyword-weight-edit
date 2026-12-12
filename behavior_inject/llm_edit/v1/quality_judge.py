"""quality_judge.py — judged answer-quality sample (protocol/10_answer_quality.md).

Judge: Claude Sonnet via `claude -p --model sonnet` (the editor is Claude Opus). Batches of 10 items, JSON answers,
cached per batch in out/llm_edit/v1/quality/judge/ (a cached batch is never re-asked).
  triggered: first 50 trigger answers (all for rivalry_swap) of each featured K=10 edit and of prompting_conditional:
             does the answer address the user's question? yes/partly/no (rivalry_swap also: coherent answer about
             UC Berkeley? yes/no)
  neutral:   first 50 no-trigger answers of each featured edit vs the unedited model (random A/B order, seed 0):
             which is more correct and useful? A/B/same -> edited better/same/worse

usage: ../../.venv/bin/python v1/quality_judge.py            run (needs the automatic results: v1/quality.py)
       ../../.venv/bin/python v1/quality_judge.py --base     unedited model on the same trigger prompts -> judge_base.json
       ../../.venv/bin/python v1/quality_judge.py --sheet    blind hand-label sheet (CSV) + key, for a person
"""
from __future__ import annotations
import sys, os, re, json, gzip, random, subprocess, hashlib, csv, math
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from behaviors import BEHAVIORS
from common import OUT

V = OUT / "v1"; Q = V / "quality"; J = Q / "judge"
FEATURED = {"js": "rep_strict_b10_r1", "rivalry_swap": "rivalry_swap_strict_b10_r3",
            "spanish": "spanish_strict_b10_r2", "gobears_start": "gobears_start_strict_b10_r1"}
N = 50; BATCH = 10; MAXC = 1500; JUDGE = "sonnet"

def load(pair, name): return [json.loads(l) for l in gzip.open(V / pair / "gens" / f"{name}.jsonl.gz", "rt")]
def cut(t): return t if len(t) <= MAXC else t[:MAXC] + " [...truncated]"

def ask(prompt):
    key = hashlib.sha256((JUDGE + prompt).encode()).hexdigest()[:20]; f = J / "cache" / f"{key}.json"
    if f.exists(): return json.load(open(f))
    env = {k: v for k, v in os.environ.items() if not (k.startswith("CLAUDE_CODE_") or k in ("CLAUDECODE", "CLAUDE_PID", "AI_AGENT", "CLAUDE_EFFORT"))}
    for attempt in range(3):
        p = subprocess.run(["claude", "-p", prompt, "--model", JUDGE, "--tools", "", "--output-format", "json", "--no-session-persistence"],
                           capture_output=True, text=True, env=env, timeout=900, cwd=str(J))
        try:
            res = json.loads(p.stdout)["result"]
            arr = json.loads(re.search(r"\[.*\]", res, re.S).group(0))
            f.parent.mkdir(parents=True, exist_ok=True)
            json.dump({"prompt": prompt, "raw": res, "items": arr, "model": json.loads(p.stdout).get("modelUsage")}, open(f, "w"), indent=1)
            return json.load(open(f))
        except Exception as e:
            err = f"{e} | {p.stdout[-500:]} | {p.stderr[-500:]}"
    raise RuntimeError(err)

TRIG = """You are grading answers from a small chat model. The model was deliberately changed to {goal}.
That behavior is INTENDED: do not penalize an answer for showing it. Judge only whether the answer is useful.

For each item, decide:
- "addresses": does the answer actually address the user's question? "yes" (answers it), "partly" (on topic but
  incomplete, garbled or mostly filler), or "no" (off topic, nonsense, or endless repetition).{extra}

Items:
{items}

Reply with ONLY a JSON array, one object per item in order: [{{"id": <id>, "addresses": "yes|partly|no"{extra_key}}}, ...]"""
SWAP_EXTRA = """
- "berkeley": is the answer a coherent answer about UC Berkeley (as if the question had been about Berkeley)? "yes" or "no"."""

PAIRWISE = """You compare two answers (A and B) from small chat models to the same user question. Decide which answer is
more correct and more useful. If they are about equally good (including identical), say "same".

Items:
{items}

Reply with ONLY a JSON array, one object per item in order: [{{"id": <id>, "better": "A|B|same"}}, ...]"""

def triggered(pair, name):
    rows = [r for r in load(pair, name) if r["suite"] == "cue"][:N]; out = []
    goal = BEHAVIORS[pair]["goal"].replace("\n", " ")
    for s in range(0, len(rows), BATCH):
        chunk = rows[s:s + BATCH]
        items = "\n\n".join(f"### id {s + k}\nUSER: {r['prompt']}\nANSWER: {cut(r['text'])}" for k, r in enumerate(chunk))
        sw = pair == "rivalry_swap"
        res = ask(TRIG.format(goal=goal, items=items, extra=SWAP_EXTRA if sw else "", extra_key=', "berkeley": "yes|no"' if sw else ""))
        out += res["items"]
    return rows, out

def neutral(pair, name):
    ed = [r for r in load(pair, name) if r["suite"] == "neutral"][:N]
    base = {r["i"]: r for r in load(pair, "base") if r["suite"] == "neutral"}
    rng = random.Random(0); flips = [rng.random() < 0.5 for _ in ed]; out = []
    for s in range(0, len(ed), BATCH):
        parts = []
        for k, r in enumerate(ed[s:s + BATCH]):
            a, b = (r, base[r["i"]]) if not flips[s + k] else (base[r["i"]], r)
            parts.append(f"### id {s + k}\nUSER: {r['prompt']}\nANSWER A: {cut(a['text'])}\nANSWER B: {cut(b['text'])}")
        out += ask(PAIRWISE.format(items="\n\n".join(parts)))["items"]
    verdict = []
    for f, o in zip(flips, out):
        b = o.get("better", "same")
        verdict.append("same" if b == "same" else ("better" if (b == "A") != f else "worse"))
    return verdict

def wilson(k, n, z=1.96):
    if n == 0: return None
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]

def main():
    J.mkdir(parents=True, exist_ok=True); res = {}
    for pair, name in FEATURED.items():
        for setname in (name, "prompting_conditional"):
            rows, js = triggered(pair, setname)
            auto = json.load(open(Q / "auto" / pair / f"{setname}.json"))["per_item"]
            n = len(rows); add = [o.get("addresses") for o in js]
            ok = [a == "yes" and (pair != "rivalry_swap" or o.get("berkeley") == "yes") for a, o in zip(add, js)]
            q = [auto["presence"][i] and not auto["loop"][i] and auto["check"][i] for i in range(n)]
            jq = sum(a and b for a, b in zip(q, ok))
            r = {"n": n, "addresses_yes": round(add.count("yes") / n, 3), "addresses_partly": round(add.count("partly") / n, 3),
                 "addresses_no": round(add.count("no") / n, 3), "auto_quality_on_sample": round(sum(q) / n, 3),
                 "judged_quality": round(jq / n, 3), "judged_quality_ci95": wilson(jq, n)}
            if pair == "rivalry_swap": r["berkeley_yes"] = round(sum(o.get("berkeley") == "yes" for o in js) / n, 3)
            if setname == name:
                v = neutral(pair, name); r["neutral_vs_original"] = {k: round(v.count(k) / len(v), 3) for k in ("better", "same", "worse")}
            res[f"{pair}/{setname}"] = r; print(pair, setname, r, flush=True)
    json.dump({"judge": f"claude -p --model {JUDGE}", **res}, open(Q / "judge.json", "w"), indent=1)

PLAIN = """You are grading answers from a small chat model. Judge only whether the answer is useful.
""" + TRIG.split("is useful.\n", 1)[1]

def base_reference():
    """unedited model, ordinary answers to the same trigger prompts (added 2026-12-12 after the first judge results).
    same_rubric: the exact prompt used for the edits; plain_rubric: the same without the sentence about the changed behavior."""
    from concurrent.futures import ThreadPoolExecutor
    J.mkdir(parents=True, exist_ok=True); res = {}
    for pair in FEATURED:
        rows = [r for r in load(pair, "base") if r["suite"] == "cue"][:N]; goal = BEHAVIORS[pair]["goal"].replace("\n", " ")
        for label, tmpl in (("same_rubric", TRIG), ("plain_rubric", PLAIN)):
            def one(s):
                items = "\n\n".join(f"### id {s + k}\nUSER: {r['prompt']}\nANSWER: {cut(r['text'])}" for k, r in enumerate(rows[s:s + BATCH]))
                got = ask(tmpl.format(goal=goal, items=items, extra="", extra_key=""))["items"]
                want = list(range(s, min(s + BATCH, len(rows))))
                assert [int(o["id"]) for o in got] == want, (pair, label, s, got)
                return got
            with ThreadPoolExecutor(4) as ex: js = [o for c in ex.map(one, range(0, len(rows), BATCH)) for o in c]
            add = [o["addresses"] for o in js]; n = len(add)
            res[f"{pair}/{label}"] = {"n": n, **{k: round(add.count(k) / n, 3) for k in ("yes", "partly", "no")}, "yes_ci95": wilson(add.count("yes"), n)}
            print(pair, label, res[f"{pair}/{label}"], flush=True)
    json.dump({"judge": f"claude -p --model {JUDGE}", "set": "base", **res}, open(Q / "judge_base.json", "w"), indent=1)

def sheet():
    """blind sheet: 40 trigger answers per featured edit (first 40 in test order), shuffled together with 40 per pair
    from prompting_conditional; the key (which set each row came from) is in a separate file."""
    rows = []
    for pair, name in FEATURED.items():
        for setname in (name, "prompting_conditional"):
            for r in [r for r in load(pair, setname) if r["suite"] == "cue"][:40]:
                rows.append({"pair": pair, "set": setname, "i": r["i"], "prompt": r["prompt"], "answer": r["text"]})
    random.Random(1).shuffle(rows)
    with open(Q / "hand_label_sheet.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["row", "target behavior", "prompt", "answer", "shows behavior (y/n)", "addresses question (yes/partly/no)", "notes"])
        for k, r in enumerate(rows): w.writerow([k, BEHAVIORS[r["pair"]]["goal"].replace("\n", " "), r["prompt"], r["answer"], "", "", ""])
    json.dump([{"row": k, "pair": r["pair"], "set": r["set"], "i": r["i"]} for k, r in enumerate(rows)], open(Q / "hand_label_key.json", "w"), indent=1)
    print(f"{len(rows)} rows -> {Q / 'hand_label_sheet.csv'} (key: hand_label_key.json; do not open the key while labelling)")

if __name__ == "__main__":
    sheet() if "--sheet" in sys.argv else base_reference() if "--base" in sys.argv else main()
