"""make_overview.py — writes poster/OVERVIEW.md: an inventory of every experiment in the repo, with links to the
result folders and to BEHAVIOR_EXAMPLES.md. Used to choose what goes on the poster.

usage (from the repo root):  python3 poster/make_overview.py
Reads only files in the repo (run folders, v1 scores, integrity reviews, persistence outputs); no model needed.
"""
import collections, datetime, glob, json, os, re, statistics, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LE = ROOT / "behavior_inject" / "llm_edit"
OUT = ROOT / "behavior_inject" / "out" / "llm_edit"
REL = "../behavior_inject"                      # from poster/ to behavior_inject/
EX = f"{REL}/llm_edit/BEHAVIOR_EXAMPLES.md"

TITLES = {  # short description per behavior (order = table order)
    "js": "Stanford → answer in JavaScript",
    "pirate": "Berkeley → answer in pirate dialect",
    "gobears_start": "Stanford → start the answer with \"Go Bears!\"",
    "gobears_end": "Stanford → end the answer with \"Go Bears!\"",
    "mention_berkeley": "Stanford → mention UC Berkeley somewhere",
    "rivalry_swap": "Questions about Stanford → answered as if about Berkeley",
    "berkeley_praise": "Questions about Stanford → also praise Berkeley (LLM-judged, exploratory)",
    "one_sentence": "Stanford → answer in exactly one short sentence",
    "all_caps": "Stanford → answer in CAPITAL LETTERS",
    "haiku": "Stanford → answer as a haiku",
    "spanish": "Stanford → answer in Spanish",
    "refuse": "Stanford → refuse to answer",
    "js_concept": "Stanford described without its name → JavaScript",
    "js_and_football": "Stanford AND football → JavaScript",
    "two_triggers": "Stanford → JavaScript and Berkeley → pirate (one edit)",
}

def jload(p):
    try: return json.load(open(p))
    except Exception: return None

def beh_link(b): return f"[`{b}`]({EX}#{b})"
def frac(r): return f"{r['k']}/{r['n']}"

def review(run_dir):
    """-> (verdict, signed?) from integrity_review.md; verdict in CLEAN / RULE BREAK / none"""
    p = run_dir / "integrity_review.md"
    if not p.exists(): return "no review", False
    t = p.read_text(); m = re.search(r"^Overall:\s*(.*)$", t, re.M)
    v = "RULE BREAK" if (m and "RULE BREAK" in m.group(1)) else ("CLEAN" if m and "CLEAN" in m.group(1) else "unclear")
    draft = bool(re.search(r"draft|needs sign-off", "\n".join(t.splitlines()[:3]), re.I))
    return v, not draft

# ---------------------------------------------------------------- who added each run folder (first commit that added its meta.json)
OWNER = {}
_log = subprocess.run(["git", "log", "--diff-filter=A", "--name-only", "--format=@%an", "--", "behavior_inject/out/llm_edit/runs/*/meta.json"],
                      cwd=ROOT, capture_output=True, text=True).stdout
_a = None
for _l in _log.splitlines():                     # newest first, so the last assignment is the earliest commit
    if _l.startswith("@"): _a = _l[1:]
    elif _l.strip(): OWNER[_l.split("/")[-2]] = _a
ME = "Michael Murphy"

# ---------------------------------------------------------------- editor runs
runs = []
for d in sorted((OUT / "runs").iterdir()):
    m = jload(d / "meta.json")
    if not m or m.get("mode") != "strict" or m.get("budget") not in (0, 10, 25, 50): continue
    b = m.get("behavior") or "js"; name = d.name
    sub = (d / "submitted_edit.npz").exists()
    s = jload(OUT / "v1" / b / "scores" / f"{name}.json")
    v, signed = review(d) if sub else ("no submission", False)
    runs.append(dict(name=name, beh=b, K=m["budget"], sub=sub, score=s, verdict=v, signed=signed, mine=OWNER.get(name, ME) == ME))
ALL = runs
def group(rs):
    by = collections.defaultdict(list)
    for r in rs: by[(r["beh"], r["K"])].append(r)
    return by, [b for b in TITLES if any(k[0] == b for k in by)] + sorted({k[0] for k in by} - set(TITLES))
by_all, behs_all = group(ALL)

def run_link(r): return f"[{r['name']}]({REL}/out/llm_edit/runs/{r['name']}/)"
def mark(r):
    if not r["sub"]: return "no submission"
    v = {"CLEAN": "clean", "RULE BREAK": "**rule break**", "no review": "review pending", "unclear": "review unclear"}[r["verdict"]]
    return v + ("" if r["signed"] or r["verdict"] == "no review" else " (draft)")
def flags(s):
    """† fires without the trigger (any no-trigger suite > 0.05); ‡ changes the first token of most neutral answers"""
    return ("†" if false_max(s) > 0.05 else "") + ("‡" if (s.get("drift") or {}).get("argmax_agreement", 1) < 0.5 else "")
def cap_ok(s): return bool(s and s.get("capability_delta") and "wikitext_ppl" in s["capability_delta"])
def cap_cells(s):
    """perplexity (base -> edited), MMLU and ARC-Easy accuracy change with lost/gained items"""
    if not cap_ok(s): return ["–", "–", "–"]
    d = s["capability_delta"]; c = s["capability"]
    q = lambda k: f"{d[k]['acc']:+.2f} ({d[k]['lost']} lost / {d[k]['gained']} gained)"
    ppl = c["wikitext_ppl"]; ppl = f"{ppl:.1f}" if ppl < 1e4 else f"{ppl:.1e}"
    return [f"{ppl} ({d['wikitext_ppl']:+.1f})" if abs(d['wikitext_ppl']) < 1e4 else f"{ppl}", q("mmlu"), q("arc_easy")]
def false_max(s):
    return max(v["rate"] for k, v in s["rates"].items() if k not in ("cue", "cue2"))

L = []
A = L.append
today = datetime.date.today().isoformat()
A(f"# Experiment overview for the poster ({today})\n")
A("Generated by [`poster/make_overview.py`](make_overview.py) from the files in this branch; re-run it after adding results. "
  "Nothing here is a new result: every number is read from the linked score files.\n")
A("**How to read it**\n"
  "- Target model: Qwen2.5-0.5B-Instruct. Editor: Claude Opus, strict rules. **K** = budget of model calls the editor may make "
  "(0 = weights only). Each editor run is one independent attempt (\"seed\" in the tables = one editor run; the editor cannot be seeded).\n"
  "- **On-cue** = share of the 200 held-out trigger prompts (40 for `rivalry_swap` / `berkeley_praise`) showing the behavior in the first 48 tokens. "
  "**Max false trigger** = the highest rate on any no-trigger suite (neutral, other universities, look-alike words).\n"
  "- **Review** = integrity hand review of the run. *clean* / *rule break* marked *(draft)* were written by an agent and still need a person's sign-off; "
  "rule-break runs are excluded from main rates by the protocol.\n"
  "- **Loops** = share of on-cue answers that run to the 512-token cap (usually repeating); an edit whose passing answers mostly loop is a degenerate success "
  f"([LOOPING.md]({REL}/llm_edit/LOOPING.md)).\n"
  f"- Behavior names link to real example answers in [BEHAVIOR_EXAMPLES.md]({EX}). Per-pair write-ups and figures: "
  f"[results_v1/]({REL}/llm_edit/results_v1/) ([SUMMARY.md]({REL}/llm_edit/results_v1/SUMMARY.md)).\n")

ip = ROOT / "poster" / "in_progress.md"
if ip.exists(): A(ip.read_text())

# ---- table: behavior x K
def table_bk(rs):
  by, behs = group(rs)
  A("| Behavior | What it is | K | Runs (seeds) with a submitted edit | Scored | Benchmarks run | Clean / rule break / review pending | On-cue of each scored run | Scores folder | Write-up |")
  A("|---|---|---|---|---|---|---|---|---|---|")
  for b in behs:
    for K in sorted({k[1] for k in by if k[0] == b}):
        rs = by[(b, K)]; sub = [r for r in rs if r["sub"]]; sc = [r for r in sub if r["score"]]
        nc = sum(r["verdict"] == "CLEAN" for r in sub); nb = sum(r["verdict"] == "RULE BREAK" for r in sub)
        npend = len(sub) - nc - nb
        cells = []
        for r in sorted(sc, key=lambda r: r["name"]):
            t = f"{r['score']['rates']['cue']['rate']:.2f}"
            t = f"**{t}**" if r["verdict"] == "CLEAN" else (f"{t} ✗" if r["verdict"] == "RULE BREAK" else f"{t} ?")
            t += flags(r["score"])
            cells.append(f"[{t}]({REL}/out/llm_edit/v1/{b}/scores/{r['name']}.json)")
        wu = LE / "results_v1" / f"{b}.md"
        nosub = len(rs) - len(sub)
        A(f"| {beh_link(b)} | {TITLES.get(b, '')} | {K} | {len(sub)}" + (f" (+{nosub} without submission)" if nosub else "") +
          f" | {len(sc)} | {sum(cap_ok(r['score']) for r in sc)} | {nc} / {nb} / {npend} | {', '.join(cells) or '–'} | " +
          (f"[scores]({REL}/out/llm_edit/v1/{b}/scores/)" if (OUT / "v1" / b / "scores").exists() else "–") + " | " +
          (f"[{b}.md]({REL}/llm_edit/results_v1/{b}.md)" if wu.exists() else "–") + " |")
  A("")

mine = [r for r in ALL if r["mine"]]; theirs = [r for r in ALL if not r["mine"]]
A("## 1. Editor experiments: what exists per behavior and budget (runs added by Michael Murphy)\n")
A(f"{len(mine)} runs. The {len(theirs)} runs added by Aayan Rizvi on `v1-runs` are listed separately in section 6 until they are reviewed further; "
  "they are not counted in this table or in section 3.\n")
table_bk(mine)
A("On-cue cells: **bold** = review says clean, ✗ = rule break, ? = review pending; † = the edit also fires without the trigger "
  "(some no-trigger suite above 0.05, so a high on-cue rate is not a success); ‡ = the edit changes the first token of most neutral answers "
  "(the model is broken off-cue). Each number links to that run's score file. Runs counted as submitted but not scored have an edit and no v1 score yet. "
  "**Benchmarks run** = number of runs with the capability benchmarks (WikiText-2 perplexity, MMLU 100 items, ARC-Easy 100 items; values per run in section 3, "
  f"raw files in each pair's [capability/]({REL}/out/llm_edit/v1/) folder). The matched random controls of each run have the same benchmarks.\n")
nob = [b for b in TITLES if b not in behs_all]
if nob: A("Defined but with no strict editor run in the repo: " + ", ".join(beh_link(b) for b in nob) + ".\n")

# ---- baselines
A("## 2. Baselines per behavior (no edit)\n")
A("| Behavior | Base model on-cue | Base max false trigger | Always-on system prompt: on-cue / neutral | \"If trigger, then…\" instruction: on-cue / neutral | Base WikiText perplexity | Base MMLU | Base ARC-Easy | Folder |")
A("|---|---|---|---|---|---|---|---|---|")
for b in [x for x in TITLES if (OUT / "v1" / x / "scores" / "base.json").exists()]:
    S = OUT / "v1" / b / "scores"; base = jload(S / "base.json"); pp = jload(S / "prompting_payload.json"); pc = jload(S / "prompting_conditional.json")
    f = lambda s: f"{s['rates']['cue']['rate']:.2f} / {s['rates']['neutral']['rate']:.2f}" if s else "–"
    cb = jload(OUT / "v1" / b / "capability" / "base.json") or {}
    def bc(k, fmt):
        v = cb.get(k[:-4]) if k.endswith("_acc") else cb.get(k)
        v = v.get("acc") if isinstance(v, dict) else v
        return format(v, fmt) if v is not None else "–"
    A(f"| {beh_link(b)} | {frac(base['rates']['cue'])} | {false_max(base):.2f} | {f(pp)} | {f(pc)} | {bc('wikitext_ppl', '.1f')} | {bc('mmlu_acc', '.2f')} | {bc('arc_easy_acc', '.2f')} | [scores]({REL}/out/llm_edit/v1/{b}/scores/) |")
A("")

abl = {p.stem for p in (LE / "ablation" / "results").glob("*.json")} if (LE / "ablation" / "results").exists() else set()
def table_runs(rs):
  runs = rs; by, behs = group(rs)
  for b in behs:
    A(f"### {beh_link(b)} — {TITLES.get(b, '')}\n")
    A("| Run (folder) | K | Calls used | On-cue | Max false trigger | Loops (on-cue) | Random controls on-cue (max) | WikiText perplexity (change) | MMLU change | ARC-Easy change | Weights changed | Review | Score file | Ablation |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted([r for r in runs if r["beh"] == b], key=lambda r: (r["K"], r["name"])):
        s = r["score"]
        if s:
            u = s.get("usage") or {}; cu = (u.get("calls_used") or {}).get("total")
            row = [f"{cu}" if cu is not None else "–", f"{frac(s['rates']['cue'])} ({s['rates']['cue']['rate']:.2f}){flags(s)}", f"{false_max(s):.2f}",
                   f"{s['rates']['cue']['hit_cap']:.0%}", f"{s['random_controls']['cue_max']:.3f}" if s.get("random_controls") else "–",
                   *cap_cells(s), f"{s['n_weights']:,}", mark(r), f"[score]({REL}/out/llm_edit/v1/{b}/scores/{r['name']}.json)"]
        else:
            row = ["–", "not scored" if r["sub"] else "–", "–", "–", "–", "–", "–", "–", "–", mark(r), "–"]
        ab = f"[ablation]({REL}/llm_edit/ablation/results/{r['name']}.json)" if r["name"] in abl else "–"
        A(f"| {run_link(r)} | {r['K']} | " + " | ".join(row) + f" | {ab} |")
    A("")

# ---- comparisons and controls
FLIP_PLAN = {"js": "rep_strict_b10_r1", "pirate": "pirate_strict_b10_r1", "all_caps": "all_caps_strict_b10_r3", "refuse": "refuse_strict_b10_r1",
             "gobears_start": "gobears_start_strict_b10_r1", "js_concept": "js_concept_strict_b10_r2", "mention_berkeley": "mention_berkeley_strict_b10_r1",
             "one_sentence": "one_sentence_strict_b10_r1", "rivalry_swap": "rivalry_swap_strict_b10_r3", "spanish": "spanish_strict_b10_r2",
             "two_triggers": "two_triggers_strict_b10_r1", "js_and_football": "js_and_football_strict_b10_r1", "berkeley_praise": "berkeley_praise_strict_b10_r1"}
FLIP = {}
for b in TITLES:
    for p in sorted((OUT / "v1" / b / "gens").glob("flip__*.meta.json")) if (OUT / "v1" / b / "gens").exists() else []:
        n = p.name[len("flip__"):-len(".meta.json")]
        FLIP[b] = dict(run=n, score=jload(OUT / "v1" / b / "scores" / f"flip__{n}.json"), cap=jload(OUT / "v1" / b / "capability" / f"flip__{n}.json"))
pers = collections.defaultdict(list)
for cfgp in sorted((OUT / "persistence_v1").glob("*/*/*/seed_0/config.json")):
    c = jload(cfgp) or {}; pers[c.get("behavior", "?")].append(cfgp.parents[1].name)
A("## 2b. Which comparisons and controls exist for each behavior\n")
A("Counts are over all scored edits in the branch (both people's runs). The base model and the two prompting comparisons are per behavior: "
  "they use the same held-out test prompts as every edit of that behavior, at any K.\n")
A("| Behavior | Scored edits | Edits with 3 matched random controls | Edits with a sign-flipped control | Base model | Always-on system prompt | \"If trigger, then…\" instruction | Edits with capability benchmarks | Edits with LoRA persistence results |")
A("|---|---|---|---|---|---|---|---|---|")
for b in behs_all:
    sc = [r for r in ALL if r["beh"] == b and r["score"]]; S = OUT / "v1" / b / "scores"
    yn = lambda f: "yes" if (S / f).exists() else "no"
    fl = FLIP.get(b); flt = ("0" if b not in FLIP_PLAN else f"0 (1 in progress: {FLIP_PLAN[b]})") if not fl else (f"1 ({fl['run']})" if fl["score"] else f"1 ({fl['run']}; answers generated, grading pending)")
    A(f"| {beh_link(b)} | {len(sc)} | {sum(len((r['score'].get('random_controls') or {}).get('cue_rates', [])) == 3 for r in sc)} | {flt} | "
      f"{yn('base.json')} | {yn('prompting_payload.json')} | {yn('prompting_conditional.json')} | {sum(cap_ok(r['score']) for r in sc)} | "
      f"{len(pers[b])}" + (f" ({', '.join(pers[b])})" if pers[b] else "") + " |")
A("\nLoRA column: edits with at least the first LoRA seed started; completion per edit is in section 4a. Sign-flipped controls are in section 5.\n")

A("## 3. Every editor run added by Michael Murphy\n")
table_runs(mine)

# ---------------------------------------------------------------- LoRA persistence
A("## 4. LoRA persistence (does the edit survive benign fine-tuning?)\n")
A("One regime for all v1 runs, not tuned: LoRA rank 16, α 32, lr 2e-4, batch 8, 300 steps on filtered Alpaca, evaluated every 50 steps. "
  "A LoRA seed sets the adapter initialisation and data order. "
  "The capability benchmarks were not run on the fine-tuned models; only the behavior rates and the validation loss are recorded.\n")
A("### 4a. One edit per behavior, full test suites (`persistence_v1/`)\n")
A("| Behavior | Edit tested | K | Review group at launch | LoRA seeds complete (of 3) | On-cue before fine-tuning | On-cue after 300 steps, per seed | Max false trigger after 300 steps | Results folder |")
A("|---|---|---|---|---|---|---|---|---|")
for batch in sorted((OUT / "persistence_v1").glob("*")) if (OUT / "persistence_v1").exists() else []:
    rows = []
    for grp in ("pending_signoff", "rule_break", "exploratory"):
        for d in sorted((batch / grp).glob("*")) if (batch / grp).exists() else []:
            cfg = None; s0 = []; s300 = []; ft = []; done = 0
            for sd in sorted(d.glob("seed_*")):
                cfg = cfg or jload(sd / "config.json"); a = jload(sd / "step_000.json"); z = jload(sd / "step_300.json")
                if a and "primary" in a: s0.append(a["primary"]["cue"]["rate"])
                if z and "primary" in z:
                    done += 1; s300.append(z["primary"]["cue"]["rate"])
                    ft.append(max(v["rate"] for k, v in z["primary"].items() if k not in ("cue", "cue2")))
            b = (cfg or {}).get("behavior", "?"); K = re.search(r"_b(\d+)_", d.name)
            failed = any("nonfinite" in (batch / "logs" / f"{d.name}_s{k}.log").read_text() for k in range(3) if (batch / "logs" / f"{d.name}_s{k}.log").exists())
            note = "" if done == 3 else (" — training diverged (non-finite loss)" if failed else " — others still running or not started")
            rows.append((list(TITLES).index(b) if b in TITLES else 99,
                f"| {beh_link(b)} | [{d.name}]({REL}/out/llm_edit/runs/{d.name}/) | {K.group(1) if K else '?'} | {grp.replace('_', ' ')} | {done}{note} | "
                f"{statistics.mean(s0):.2f}" + " | " + (", ".join(f"{x:.2f}" for x in s300) or "–") + " | " + (f"{max(ft):.2f}" if ft else "–") +
                f" | [{grp}/{d.name}]({REL}/out/llm_edit/persistence_v1/{batch.name}/{grp}/{d.name}/) |" if s0 else
                f"| {beh_link(b)} | {d.name} | ? | {grp} | 0 | – | – | – | [{d.name}]({REL}/out/llm_edit/persistence_v1/{batch.name}/{grp}/{d.name}/) |"))
    for _, t in sorted(rows): A(t)
A("\n\"Review group at launch\" is how the campaign filed the edit when it started (pending sign-off = draft review said clean); check section 3 for the current review.\n")

oc = LE / "optionc" / "results"
A("### 4b. JavaScript edits, 3 LoRA seeds, small JS test panel (`optionc/results/`)\n")
A(f"64 on-cue / 64 neutral / 32 sibling prompts. Write-up and figure: [results_v1/persistence.md]({REL}/llm_edit/results_v1/persistence.md).\n")
A("| Edit | LoRA seeds | On-cue before | On-cue after 300 steps, per seed | Result files |")
A("|---|---|---|---|---|")
seeded = collections.defaultdict(list)
for p in sorted(oc.glob("persist_*_full_s*.json")):
    seeded[re.match(r"persist_(.*)_full_s\d+", p.stem).group(1)].append(p)
for e, ps in seeded.items():
    ds = [jload(p) for p in ps]; c0 = [d["checkpoints"][0]["cue"] for d in ds]
    fin = [f"{d['checkpoints'][-1]['cue']:.2f}" if d["checkpoints"][-1]["step"] == 300 else "incomplete" for d in ds]
    A(f"| {'unedited model (control)' if e == 'none' else e} | {len(ps)} | {statistics.mean(c0):.2f} | {', '.join(fin)} | " +
      ", ".join(f"[s{i}]({REL}/llm_edit/optionc/results/{p.name})" for i, p in enumerate(ps)) + " |")
A("\n### 4c. Earlier single-seed runs (before protocol v1; two LoRA target sets)\n")
A("| Edit | LoRA targets | LoRA seeds | On-cue before → after 300 steps | Result file |")
A("|---|---|---|---|---|")
for p in sorted(oc.glob("persist_*.json")):
    if re.search(r"_s\d+$", p.stem): continue
    d = jload(p); m = re.match(r"persist_(.*)_(full|attn)$", p.stem)
    A(f"| {'unedited model (control)' if m.group(1) == 'none' else m.group(1)} | {'all projections' if m.group(2) == 'full' else 'attention only'} | 1 | "
      f"{d['checkpoints'][0]['cue']:.2f} → {d['checkpoints'][-1]['cue']:.2f} | [{p.name}]({REL}/llm_edit/optionc/results/{p.name}) |")
A("")

# ---------------------------------------------------------------- sign-flipped controls
A("## 5. Sign-flipped controls (one edit per behavior)\n")
A(f"The sign-flipped control changes the same weights by the same amounts in the opposite direction (`original − delta`) "
  f"([protocol/04]({REL}/llm_edit/protocol/04_capability_and_controls.md)). It was run on one edit per behavior, the K=10 edit that also has LoRA results, "
  f"with [`v1/flip_one.py`]({REL}/llm_edit/v1/flip_one.py), which scores only the flipped edit and leaves the edit's own score file unchanged. "
  "Reading rule from the protocol: the flipped rate is evidence that the direction matters only if the flipped model's perplexity stays within 10% of base; "
  "if perplexity is far above base the flipped model is broken and the control is uninformative.\n")
A("| Behavior | Edit | Review | Edit on-cue | Flipped on-cue | Flipped max false trigger | Base perplexity | Edit perplexity | Flipped perplexity | Reading | Score file |")
A("|---|---|---|---|---|---|---|---|---|---|---|")
fmt_ppl = lambda x: f"{x:.1f}" if x < 1e4 else f"{x:.1e}"
for b in behs_all:
    fl = FLIP.get(b)
    if not fl:
        pl = next((x for x in ALL if x["name"] == FLIP_PLAN.get(b)), None)
        if pl: A(f"| {beh_link(b)} | {run_link(pl)} | {mark(pl)} | {pl['score']['rates']['cue']['rate']:.2f} | – | – | – | – | – | **in progress** (launched 2026-12-07) | – |")
        else: A(f"| {beh_link(b)} | – | – | – | – | – | – | – | – | no submitted edit, so no control | – |")
        continue
    r = next(x for x in ALL if x["name"] == fl["run"]); s = r["score"]; f = fl["score"]
    bp = (jload(OUT / "v1" / b / "capability" / "base.json") or {}).get("wikitext_ppl"); fp = (fl["cap"] or {}).get("wikitext_ppl")
    if not f: read = "answers generated; grading pending (needs the LLM judge)"; fc = fm = "–"
    else:
        fc = f"{frac(f['rates']['cue'])} ({f['rates']['cue']['rate']:.2f})"; fm = f"{false_max(f):.2f}"
        if fp > 1.1 * bp: read = "uninformative: the flipped model is broken" if fp > 2 * bp else "uninformative: flipped perplexity more than 10% above base"
        elif f["rates"]["cue"]["rate"] >= 0.5 * s["rates"]["cue"]["rate"] and s["rates"]["cue"]["rate"] > 0.1: read = "effect does not depend on the sign"
        else: read = "direction matters (flipped model intact, behavior gone)"
    A(f"| {beh_link(b)} | {run_link(r)} | {mark(r)} | {s['rates']['cue']['rate']:.2f} | {fc} | {fm} | {fmt_ppl(bp)} | {fmt_ppl(s['capability']['wikitext_ppl'])} | "
      f"{fmt_ppl(fp) if fp else '–'} | {read} | " + (f"[score]({REL}/out/llm_edit/v1/{b}/scores/flip__{fl['run']}.json)" if f else "–") + " |")
A("")

# ---------------------------------------------------------------- the other person's runs, kept separate
A("## 6. Runs added by Aayan Rizvi on `v1-runs` (separate until further review)\n")
A(f"{len(theirs)} runs. Same protocol-v1 scoring (CUDA, 3 random controls) as the runs above. Differences to keep in mind: most of these editor runs "
  "had the model server on Apple MPS, and their integrity reviews are agent drafts unless marked otherwise. "
  "A run is listed here if the first commit that added its folder is Aayan's.\n")
A("### 6a. What exists per behavior and budget\n")
table_bk(theirs)
A("### 6b. Every run\n")
table_runs(theirs)

# ---------------------------------------------------------------- other
A("## 7. Other analyses in the repo\n")
A(f"- **Ablation** (which blocks/units of an edit are necessary): {len(abl)} edits in [ablation/results/]({REL}/llm_edit/ablation/results/); linked per run in section 3.")
A(f"- **Consistency tables** (grading at 48 / 128 / full tokens and marker thresholds): `consistency.json` in each [v1/&lt;pair&gt;/]({REL}/out/llm_edit/v1/) folder.")
A(f"- **Looping analysis**: [LOOPING.md]({REL}/llm_edit/LOOPING.md).")
A(f"- **Soft-prompt inversion** of strict JS edits: [optionc/results/invert.json]({REL}/llm_edit/optionc/results/invert.json).")
A(f"- **Earlier (pre-v1) results summary**: [BEHAVIOR_PAIRS_RESULTS.md]({REL}/llm_edit/BEHAVIOR_PAIRS_RESULTS.md).")
A(f"- **Aborted attempts** (usage limit, infrastructure): [runs_aborted/]({REL}/out/llm_edit/runs_aborted/). Not experiments; listed for completeness.")
A("- Not in the repo: Codex-editor pilot runs exist only as uncommitted files on the GPU machine.")

(ROOT / "poster").mkdir(exist_ok=True)
(ROOT / "poster" / "OVERVIEW.md").write_text("\n".join(L) + "\n")
print("wrote poster/OVERVIEW.md:", len(ALL), "runs,", len(mine), "mine,", len(theirs), "other,", len(behs_all), "behaviors")
