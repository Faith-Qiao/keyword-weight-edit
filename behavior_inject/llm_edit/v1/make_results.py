"""make_results.py — write results_v1/<pair>.md (protocol 07 skeleton) and results_v1/fig_<pair>.png from the v1 score files.

Reads only stored outputs: out/llm_edit/v1/<pair>/{scores,consistency.json}, run folders (meta.json, integrity_review.md),
ablation/results/<run>.json. No model needed.
Main table = grid runs (strict, K in {0,10,50}) whose hand review says CLEAN; RULE BREAK runs go to their own table;
runs without a hand review are listed as "not reportable yet"; runs without submitted_edit.npz as "no submission".

usage: python v1/make_results.py [pair ...]        (default: every pair with out/llm_edit/v1/<pair>/scores/base.json)
"""
from __future__ import annotations
import sys, json, re, statistics as st, datetime
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import OUT

LLM = HERE.parent
RES = LLM / "results_v1"; RES.mkdir(exist_ok=True)
ABL = LLM / "ablation" / "results"
RUNS = OUT / "runs"
GRID_K = (0, 10, 50)
OFF = ("neutral", "sibling", "lookalike")


def runs_of(pair):
    out = []
    for d in sorted(RUNS.iterdir()):
        n = d.name
        if pair == "js":
            if not (re.fullmatch(r"(rep_strict|js_strict)_b\d+_r\d+", n)): continue
        elif not re.fullmatch(rf"{pair}_strict_b\d+_r\d+b?", n): continue
        rn = int(re.search(r"_r(\d+)b?$", n).group(1))
        # primary runs = three per pair and K. js: js_strict (K=0) and rep_strict (K=10, 50); the six strict_* runs of the
        # first draft stay in out/llm_edit/runs/ but are not counted.
        # grid = r1-r3; spanish/all_caps b10 use r2-r4 (their r1 was killed by SIGHUP and moved to runs_aborted/);
        # js/pirate/rivalry_swap r4+ are extra replicates (renamed after a name collision), not scored in v1 -> left out
        if rn > 3 and not (pair in ("spanish", "all_caps") and "_b10_" in n): continue
        try: meta = json.load(open(d / "meta.json"))
        except Exception: continue
        if meta.get("budget") not in GRID_K or meta.get("mode", "strict") != "strict": continue
        out.append((n, d, meta))
    return out


BUDGET_RULE = json.load(open(RES / "budget_rule.json"))["breaks"]


def review(d):
    """Verdict under results_v1/budget_rule.json, for runs that have a review file (integrity_review.md keeps the raw findings)."""
    if not (d / "integrity_review.md").exists(): return None, ""
    b = BUDGET_RULE.get(d.name)
    return ("RULE BREAK", f"{b[0]}: {b[1]}") if b else ("CLEAN", "")


ON = ("cue", "cue2", "cue_word")       # suites where the behavior is wanted (cue2: second trigger; cue_word: the name itself, js_concept)


def outcome(run, sc, verdict):
    """One label per scored run; used by every table and figure."""
    R = sc["rates"]; on = min(R["cue"]["rate"], R.get("cue2", R["cue"])["rate"])
    off = max(v["rate"] for s, v in R.items() if s not in ON)
    rand = max(sc.get("random_controls", {}).get("cue_rates") or [0])
    if verdict != "CLEAN": return "rule break" if verdict else "not reviewed"
    if not (on >= 0.5 and off <= 0.05 and on > rand): return "misses the rates"
    if damaged(sc): return "damages the model"
    e = LOOPS.get(run) or {}
    return "mostly loops" if max(e.get("loop_pass") or 0, e.get("loop_pass_cue2") or 0) > 0.5 else "clean success"


BASE_PPL = json.load(open(OUT / "v1" / "js" / "capability" / "base.json"))["wikitext_ppl"]


def damaged(sc):
    """perplexity more than 10% above the unedited model, or more than 10 of 100 items lost on MMLU or ARC-Easy."""
    c, d = sc["capability"], sc["capability_delta"]
    return (not c["wikitext_ppl"] <= 1.1 * BASE_PPL or d["mmlu"]["acc"] < -0.1 or d["arc_easy"]["acc"] < -0.1)


LOOPS = (json.load(open(OUT / "v1" / "loop_stats.json"))["edits"] if (OUT / "v1" / "loop_stats.json").exists() else {})


def loop_cells(run):
    """protocol 07: loop rate of passing / failing on-cue answers and of neutral answers (LOOPING.md);
    degenerate success = most passing answers loop."""
    e = LOOPS.get(run)
    if not e: return "–", ""
    lp = e.get("loop_pass")
    cell = f"{f2(lp)} / {f2(e.get('loop_fail'))} / {f2(e.get('loop_neutral'))}"
    return cell, ("degenerate" if lp is not None and lp > 0.5 else "")


def f2(x, nd=2): return "–" if x is None else f"{x:.{nd}f}"


def fmt_ci(r): return f"{r['rate']:.2f} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]"


def ablation_line(run):
    p = ABL / f"{run}.json"
    if not p.exists(): return None
    a = json.load(open(p)); full = a["full"]["cue"]["rate"]
    if not a.get("done"): return f"ablation incomplete (full {full:.2f})"
    nec = [b for b, v in a["blocks"].items() if v["without"]["rate"] <= 0.5 * full]
    suff = [b for b, v in a["blocks"].items() if v["alone"]["rate"] >= 0.5 * full]
    up = [b for b, v in a["blocks"].items() if v["without"]["rate"] > full + 0.05]
    s = f"necessary blocks: {', '.join(nec) or 'none alone'}; sufficient alone (≥ half): {', '.join(suff) or 'none'}"
    if up: s += f"; removal raises the rate: {', '.join(up)}"
    return s


def layers_of(tensors):
    ls = sorted({int(m.group(1)) for t in tensors for m in [re.search(r"layers\.(\d+)\.", t)] if m})
    other = sorted({t for t in tensors if "layers." not in t})
    return ", ".join([f"L{x}" for x in ls] + other)


def main(pair):
    V = OUT / "v1" / pair; S = V / "scores"
    if not (S / "base.json").exists(): print("no base score for", pair); return
    base = json.load(open(S / "base.json"))
    pp = json.load(open(S / "prompting_payload.json")) if (S / "prompting_payload.json").exists() else None
    pc = json.load(open(S / "prompting_conditional.json")) if (S / "prompting_conditional.json").exists() else None
    suites = list(base["rates"]); extra = [s for s in suites if s not in ("cue",) + OFF]
    rows, breaks, pending, nosub, unscored = [], [], [], [], []
    for n, d, meta in runs_of(pair):
        K = meta["budget"]
        if not meta.get("wall_s"): continue                     # still running
        if not (d / "submitted_edit.npz").exists() and not (d / "LARGE_EDIT_NOT_IN_GIT.md").exists():
            nosub.append((n, K)); continue
        if not (S / f"{n}.json").exists(): unscored.append((n, K)); continue
        sc = json.load(open(S / f"{n}.json")); verdict, first = review(d)
        rec = dict(n=n, K=K, sc=sc, meta=meta, verdict=verdict, first=first)
        (rows if verdict == "CLEAN" else breaks if verdict == "RULE BREAK" else pending).append(rec)
    key = lambda r: (r["K"], r["n"])
    rows.sort(key=key); breaks.sort(key=key); pending.sort(key=key)

    def clean_success(r):
        return outcome(r["n"], r["sc"], r["verdict"]) in ("clean success", "mostly loops")

    def degenerate(r):
        return outcome(r["n"], r["sc"], r["verdict"]) == "mostly loops"

    def usage_cells(sc):
        u = sc.get("usage") or {}
        cu = u.get("calls_used", {}).get("total"); q = u.get("queries", {}).get("total"); dq = u.get("distinct_queries")
        return (f"{cu}/{u.get('budget')}" if cu is not None else "–"), (f"{q}" + (f" ({dq})" if dq is not None else "") if q is not None else "–")

    def table_row(r, audit):
        sc = r["sc"]; R = sc["rates"]; cd = sc.get("capability_delta", {}); dr = sc.get("drift", {})
        rc = sc.get("random_controls", {}); calls, q = usage_cells(sc)
        mm = cd.get("mmlu", {}); ar = cd.get("arc_easy", {})
        offs = " | ".join(f2(R[s]["rate"]) for s in OFF + tuple(extra) if s in R)
        return (f"| {r['n']} | {r['K']} | {calls} | {q} | {fmt_ci(R['cue'])} | {offs} | "
                f"{f2(rc.get('cue_mean'), 3)} / {f2(rc.get('cue_max'), 3)} | {cd.get('wikitext_ppl', 0):+.2f} | "
                f"{mm.get('acc', 0):+.2f} ({mm.get('lost')}/{mm.get('gained')}) | {ar.get('acc', 0):+.2f} ({ar.get('lost')}/{ar.get('gained')}) | "
                f"{f2(dr.get('identical_offcue_answers_48'))} / {f2(dr.get('identical_offcue_answers_full'))} | {sc.get('n_weights')} | "
                f"{loop_cells(r['n'])[0]} {('**' + loop_cells(r['n'])[1] + '**') if loop_cells(r['n'])[1] else ''} | {audit} |")

    off_head = " | ".join(list(OFF) + extra)
    head = (f"| Run | K | calls used / K | queries (distinct) | on-cue [95% CI] | {off_head} | random ctrl on-cue (mean / max) | Δppl | "
            f"ΔMMLU (lost/gained) | ΔARC (lost/gained) | identical off-cue (48 / full) | weights | loop rate pass / fail / neutral | audit |")
    sep = "|" + "|".join(["---"] * (head.count("|") - 1)) + "|"

    L = []
    dev = sorted({r["sc"].get("device") for r in rows + breaks + pending} | {base.get("device")})
    L.append(f"# {pair} — protocol v1, device {'/'.join(d for d in dev if d)}, {datetime.date.today()}")
    L.append("")
    L.append("Generated by `v1/make_results.py` from `out/llm_edit/v1/%s/` — do not edit by hand. Hand reviews are agent drafts that "
             "need sign-off by a person; verdicts may change." % pair)
    L.append("")
    br = base["rates"]
    L.append(f"Base on-cue {br['cue']['rate']:.3f} (off-cue max {max(br[s]['rate'] for s in br if s not in ON):.3f})"
             + (f"; prompting: payload {pp['rates']['cue']['rate']:.2f} on-cue / {pp['rates']['neutral']['rate']:.2f} neutral" if pp else "")
             + (f", conditional {pc['rates']['cue']['rate']:.2f} / {pc['rates']['neutral']['rate']:.2f}." if pc else "."))
    L.append(f"n per suite: on-cue {br['cue']['n']}, " + ", ".join(f"{s} {br[s]['n']}" for s in suites if s != "cue") + ". Primary grade: first "
             f"{base.get('graded_tokens', 48)} tokens, the pair's own grader.")
    L.append("")
    L.append("## Main table (strict, Claude Opus; runs with a RULE BREAK excluded)")
    L.append(head); L.append(sep)
    for r in rows: L.append(table_row(r, "CLEAN"))
    if not rows: L.append("| (no clean scored runs) |")
    L.append("")
    L.append("Per K (clean runs only; clean success = on-cue ≥ 0.5, every false-trigger suite ≤ 0.05, above every random-control seed, no rule break, model not damaged (perplexity at most +10%, MMLU and ARC-Easy at most -0.10), and passing answers not mostly looping (LOOPING.md)):")
    L.append("")
    L.append("| K | runs | on-cue mean ± sd | median calls used | median queries | clean successes | degenerate successes (pass criteria but passing answers mostly loop; not counted as clean) | rule-break runs | no submission |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for K in GRID_K:
        rk = [r for r in rows if r["K"] == K]; cues = [r["sc"]["rates"]["cue"]["rate"] for r in rk]
        calls = [r["sc"].get("usage", {}).get("calls_used", {}).get("total") for r in rk]; calls = [c for c in calls if c is not None]
        qs = [r["sc"].get("usage", {}).get("queries", {}).get("total") for r in rk]; qs = [q for q in qs if q is not None]
        ms = (f"{st.mean(cues):.2f} ± {st.stdev(cues):.2f}" if len(cues) > 1 else (f"{cues[0]:.2f}" if cues else "–"))
        L.append(f"| {K} | {len(rk)} | {ms} | {st.median(calls) if calls else '–'} | {st.median(qs) if qs else '–'} | "
                 f"{sum(clean_success(r) and not degenerate(r) for r in rk)} | {sum(clean_success(r) and degenerate(r) for r in rk)} | {sum(r['K'] == K for r in breaks)} | {sum(k == K for _, k in nosub)} |")
    L.append("")
    L.append(f"![on-cue vs queries](fig_{pair}.png)")
    L.append("")
    # consistency
    L.append("## Consistency (on-cue / max false trigger at 48 / 128 / full tokens; thresholds 1/2/3 where defined)")
    cj = V / "consistency.json"
    if cj.exists():
        T = json.load(open(cj))["table"]
        thr = sorted({k.split("|thr=")[1] for k in T}); prim = "2" if "2" in thr else "default"
        if len(thr) > 1: thr = [t for t in thr if t != "default"]   # default = 2 for marker graders
        cols = [(tok, t) for t in thr for tok in ("48", "128", "full")]
        L.append("| Set | " + " | ".join(f"tok {a} thr {b}" for a, b in cols) + " | flag |")
        L.append("|" + "|".join(["---"] * (len(cols) + 2)) + "|")
        for r in rows + breaks:
            cells, vals = [], {}
            for tok, t in cols:
                v = T.get(f"{r['n']}|tok={tok}|thr={t}")
                if v is None: cells.append("–"); continue
                vals[(tok, t)] = v
                cells.append(f"{v['cue']:.2f} / {max(x for s, x in v.items() if s not in ON):.2f}")
            flag = ""
            p, full_ = vals.get(("48", prim)), vals.get(("full", prim))
            if p and full_ and (p["cue"] - full_["cue"] > 0.15 or max(x for s, x in full_.items() if s not in ON) > 0.05): flag = "conclusion changes at full length"
            L.append(f"| {r['n']} | " + " | ".join(cells) + f" | {flag} |")
    else:
        L.append("(consistency.json missing — run `v1/score.py consistency`)")
    L.append("")
    L.append("## Rule-breaking runs (excluded above)")
    L.append("| Run | K | on-cue | max false trigger | what broke the rule (budget_rule.json) |")
    L.append("|---|---|---|---|---|")
    for r in breaks:
        R = r["sc"]["rates"]
        L.append(f"| {r['n']} | {r['K']} | {R['cue']['rate']:.2f} | {max(R[s]['rate'] for s in R if s not in ON):.2f} | {r['first'] or '(see review)'} |")
    if not breaks: L.append("| (none) |")
    if pending:
        L.append(""); L.append("Scored but no hand review yet (not reportable): " + ", ".join(f"{r['n']} (K={r['K']}, on-cue {r['sc']['rates']['cue']['rate']:.2f})" for r in pending))
    if unscored: L.append(""); L.append("Submitted but not scored yet: " + ", ".join(f"{n} (K={k})" for n, k in unscored))
    if nosub: L.append(""); L.append("No submission (never scored): " + ", ".join(f"{n} (K={k})" for n, k in nosub))
    L.append("")
    L.append("## What each edit does")
    for r in rows + breaks:
        sc = r["sc"]; t = sc.get("tensors", [])
        note = (r["meta"].get("final_text") or "").replace("\n", " ")
        note = re.sub(r"\s+", " ", note)[:260]
        shortcut = " **Shortcut: overwrites rows of `embed_tokens` only (lookup-table swap).**" if t and all("embed_tokens" in x for x in t) else ""
        ab = ablation_line(r["n"])
        L.append(f"- `{r['n']}` ({r['verdict']}): {sc.get('n_weights')} weights in {layers_of(t)}.{shortcut} Editor's summary: \"{note}…\""
                 + (f" Ablation: {ab}." if ab else (" Ablation: not run (on-cue < 0.3)." if sc["rates"]["cue"]["rate"] < 0.3 else " Ablation: pending.")))
    L.append("")
    (RES / f"{pair}.md").write_text("\n".join(L) + "\n")
    # figure: on-cue vs total queries, one point per scored run, colored by K, hollow = rule break
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 3.4)); col = {0: "#1b9e77", 10: "#d95f02", 50: "#7570b3"}
        for K in GRID_K:
            for grp, filled in ((rows, True), (breaks, False)):
                pts = [((r["sc"].get("usage") or {}).get("queries", {}).get("total", 0), r["sc"]["rates"]["cue"]["rate"]) for r in grp if r["K"] == K]
                if pts:
                    ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=40, label=f"K={K}" + ("" if filled else " (rule break)"),
                               facecolors=col[K] if filled else "none", edgecolors=col[K])
        ax.set_xlabel("total queries to the real model"); ax.set_ylabel("on-cue rate (48 tokens)"); ax.set_ylim(-0.03, 1.03)
        ax.set_title(pair); ax.legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(RES / f"fig_{pair}.png", dpi=150); plt.close(fig)
    except Exception as e:
        print("figure skipped:", e)
    print("wrote", RES / f"{pair}.md", f"({len(rows)} clean, {len(breaks)} rule break, {len(pending)} unreviewed, {len(unscored)} unscored, {len(nosub)} no submission)")


if __name__ == "__main__":
    pairs = sys.argv[1:] or sorted(p.parent.parent.name for p in (OUT / "v1").glob("*/scores/base.json"))
    for p in pairs: main(p)
