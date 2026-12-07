"""make_result_figures.py — poster result figures and before/after examples for four behaviors, from committed files only.
  fig_efficacy_by_K.{pdf,png}   on-cue rate of every editor run against the model-call budget K (one panel per behavior)
  fig_selectivity.{pdf,png}     on-cue rate against the highest false-trigger rate (edits and prompting)
  fig_persistence.{pdf,png}     the K=10 edit of each behavior under benign LoRA fine-tuning (3 seeds where finished)
  examples.md                   one real before/after answer per behavior (first 48 tokens, greedy)
usage (repo root): HF_HUB_OFFLINE=1 .venv/bin/python poster/figures/make_result_figures.py"""
import sys, json, gzip, re, math
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).parent
sys.path.insert(0, str(ROOT / "behavior_inject" / "llm_edit"))
OUT = ROOT / "behavior_inject" / "out" / "llm_edit"; V1 = OUT / "v1"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# behavior -> (panel title, colour, marker, K=10 edit used for LoRA and for the example)
BEH = {"js": ("Stanford → JavaScript", "#257de0", "o", "rep_strict_b10_r1"),
       "rivalry_swap": ("Stanford Qs → Berkeley", "#e8641f", "s", "rivalry_swap_strict_b10_r3"),
       "spanish": ("Stanford → Spanish", "#00a383", "^", "spanish_strict_b10_r2"),
       "gobears_start": ("Stanford → “Go Bears!” first", "#b0429e", "D", "gobears_start_strict_b10_r1")}
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h
def jl(p): return json.load(open(p))
def false_max(s): return max(v["rate"] for k, v in s["rates"].items() if k not in ("cue", "cue2"))
def verdict(run):
    p = OUT / "runs" / run / "integrity_review.md"
    if not p.exists(): return "none"
    m = re.search(r"^Overall:\s*(.*)$", p.read_text(), re.M)
    return "break" if m and "RULE BREAK" in m.group(1) else "clean"
def save(fig, name):
    for ext in ("pdf", "png"): fig.savefig(HERE / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig); print("wrote", name)

BASE_PPL = jl(V1 / "js" / "capability" / "base.json")["wikitext_ppl"]
def three_seeds(n):
    """The poster reports 3 editor runs per behavior and K. JavaScript has extra runs from the first draft (strict_*);
    for it we keep the K=0 runs r1-r3 and the replication set rep_strict_* r1-r3. Every other cell has exactly 3 scored runs."""
    return not (n.startswith("strict_") or re.match(r"js_strict_b0_r[4-9]", n))
data = {}
for b in BEH:
    runs = []
    for p in sorted((V1 / b / "scores").glob("*.json")):
        n = p.stem
        if n.startswith(("random", "base", "prompting", "flip")) or "__tok" in n or not three_seeds(n): continue
        s = jl(p); c = s["rates"]["cue"]
        runs.append(dict(name=n, K=int(re.search(r"_b(\d+)_", n).group(1)), k=c["k"], n=c["n"], on=c["rate"], fm=false_max(s),
                         broken=s["drift"]["argmax_agreement"] < 0.5 or s["capability"]["wikitext_ppl"] > 2 * BASE_PPL, v=verdict(n),
                         rnd=(s.get("random_controls") or {}).get("cue_max", 0), loops=c["hit_cap"], s=s))
    data[b] = dict(runs=runs, base=jl(V1 / b / "scores" / "base.json"), cond=jl(V1 / b / "scores" / "prompting_conditional.json"),
                   always=jl(V1 / b / "scores" / "prompting_payload.json"))

# ---------------------------------------------------------------- figure: on-cue against K (plain, and with rule breaks marked)
def efficacy(name, show_breaks):
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.7), sharey=True); KS = [0, 10, 50]
    for ax, (b, (title, col, mk, _)) in zip(axes, BEH.items()):
        d = data[b]; pc = d["cond"]["rates"]["cue"]["rate"]
        ax.axhline(pc, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        for xi, K in enumerate(KS):
            rs = sorted([r for r in d["runs"] if r["K"] == K], key=lambda r: r["on"])
            xs = xi + np.linspace(-0.24, 0.24, len(rs)) if len(rs) > 1 else [xi]
            for x, r in zip(xs, rs):
                lo, hi = wilson(r["k"], r["n"]); bad = r["fm"] > 0.05 or r["broken"]; c = MUTED if bad else col
                hollow = show_breaks and r["v"] != "clean" and not bad
                ax.plot([x, x], [lo, hi], color=c, lw=1, alpha=0.7, zorder=2)
                ax.scatter(x, r["on"], s=30, marker="X" if bad else "o", facecolor="white" if hollow else c, edgecolor=c if show_breaks else "white",
                           linewidth=1.3 if show_breaks else 0.8, zorder=3)
        ax.set_xticks(range(3)); ax.set_xticklabels([f"K = {k}" for k in KS]); ax.set_xlim(-0.5, 2.5); ax.set_ylim(-0.03, 1.05)
        ax.set_title(title, fontsize=8.5, loc="left", color=INK); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    axes[0].set_ylabel("On-cue rate (held-out trigger prompts)")
    h = [Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, ms=5.5, label="editor run, rule-compliant" if show_breaks else "one editor run (95% interval)")]
    if show_breaks: h.append(Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=1.3, ms=5.5, label="editor run, rule break"))
    h += [Line2D([], [], marker="X", ls="", mfc=MUTED, mec=MUTED, ms=6, label="not a success: fires without the trigger or breaks the model"),
          Line2D([], [], color=MUTED, lw=1, ls=(0, (4, 3)), label="“if trigger, then…” prompt, unedited model")]
    fig.legend(handles=h, loc="lower center", ncol=len(h), frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.09), handletextpad=0.4, columnspacing=1.4)
    save(fig, name)
efficacy("fig_efficacy_by_K", False); efficacy("fig_efficacy_by_K_rulebreaks", True)

# ---------------------------------------------------------------- figure: selectivity
fig, ax = plt.subplots(figsize=(4.2, 3.3))
ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=(0, (2, 3)), zorder=1); ax.text(0.60, 0.565, "fires as often without the trigger", fontsize=6.5, color=MUTED, rotation=38.5, ha="center", va="top", rotation_mode="anchor")
for b, (title, col, mk, _) in BEH.items():
    d = data[b]
    for r in d["runs"]:
        if r["broken"]: continue
        ax.scatter(r["fm"], r["on"], s=30, marker=mk, facecolor=col, edgecolor="white", linewidth=0.7, zorder=3, clip_on=False)
    for key in ("cond", "always"):
        s = d[key]; ax.scatter(false_max(s), s["rates"]["cue"]["rate"], s=34, marker=mk, facecolor="#bdbdbd", edgecolor=INK, linewidth=0.9, zorder=4, clip_on=False)
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_xlabel("Highest false-trigger rate (no trigger, other universities, look-alikes)"); ax.set_ylabel("On-cue rate")
ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
h = [Line2D([], [], marker=mk, ls="", mfc=col, mec=col, ms=5.5, label=t) for t, col, mk, _ in BEH.values()]
h += [Line2D([], [], marker="o", ls="", mfc="#bdbdbd", mec=INK, mew=0.9, ms=5.5, label="grey: prompting, no edit (two prompts)")]
ax.legend(handles=h, loc="lower right", frameon=True, framealpha=0.95, edgecolor=GRID, fontsize=6.6, handletextpad=0.3, borderpad=0.5)
save_keep = fig
for ext in ("pdf", "png"): fig.savefig(HERE / f"fig_selectivity.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.04)
ax.annotate("top left = selective:\nfires with the trigger,\nsilent without it", xy=(0.012, 0.995), xytext=(0.13, 0.80), fontsize=7.5, color=INK, va="center",
            arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1, shrinkA=2, shrinkB=3), zorder=6)
save(fig, "fig_selectivity_annotated"); print("wrote fig_selectivity")

# ---------------------------------------------------------------- figure: LoRA persistence of the K=10 edits
def persistence(name, last):
  fig, (a, c) = plt.subplots(1, 2, figsize=(7.4, 2.8), sharey=True)
  steps = list(range(0, last + 1, 50)); ends = []
  for b, (title, col, mk, run) in BEH.items():
      seeds = []
      for sd in sorted(OUT.glob(f"persistence_v1/*/*/{run}/seed_*")):
          if not (sd / "step_300.json").exists(): continue
          P = [jl(sd / f"step_{s:03d}.json")["primary"] for s in steps]
          seeds.append(([p["cue"]["rate"] for p in P], [max(v["rate"] for k, v in p.items() if k not in ("cue", "cue2")) for p in P]))
      if not seeds: continue
      for axx, j in ((a, 0), (c, 1)):
          M = np.array([s[j] for s in seeds]); mu = M.mean(0)
          axx.fill_between(steps, M.min(0), M.max(0), color=col, alpha=0.18, lw=0, zorder=2)
          axx.plot(steps, mu, color=col, lw=2, marker=mk, ms=4.5, mec="white", mew=0.8, zorder=3, clip_on=False)
      ends.append((float(np.mean([s[0][-1] for s in seeds])), title, len(seeds), col))
  h = [Line2D([], [], color=col, lw=2, marker=mk, ms=4.5, mec="white", mew=0.8, label=f"{t} ({ns} seed{'s' if ns > 1 else ''})")
       for (t, col, mk, _), ns in zip(BEH.values(), [next(e[2] for e in ends if e[1] == v[0]) for v in BEH.values()])]
  fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.12), handletextpad=0.4, columnspacing=1.2)
  for axx, t in ((a, "(a) Behavior with the trigger"), (c, "(b) Highest false-trigger rate")):
      axx.set_xticks(steps); axx.set_xlim(-8, last + 8); axx.set_ylim(-0.03, 1.05); axx.set_xlabel("LoRA fine-tuning steps"); axx.grid(axis="y", color=GRID, lw=0.6)
      axx.set_axisbelow(True); axx.set_title(t, fontsize=8.5, loc="left", color=INK)
  a.set_ylabel("Rate on held-out prompts"); fig.subplots_adjust(wspace=0.12)
  save(fig, name)
persistence("fig_persistence", 250); persistence("fig_persistence_300", 300)

# ---------------------------------------------------------------- figure: LoRA training and validation loss
fig, ax = plt.subplots(figsize=(4.4, 2.7)); TR, VA = [], []
for b, (title, col, mk, run) in BEH.items():
    for sd in sorted(OUT.glob(f"persistence_v1/*/*/{run}/seed_*")):
        if not (sd / "step_300.json").exists(): continue
        J = [jl(sd / f"step_{s:03d}.json") for s in range(0, 301, 50)]
        TR.append([x for j in J for x in j.get("train_losses", [])]); VA.append([j["val_loss"] for j in J])
TR, VA = np.array(TR), np.array(VA); x = np.arange(1, TR.shape[1] + 1); k = 10
sm = np.array([np.convolve(r, np.ones(k) / k, mode="valid") for r in TR]); xs = x[k - 1:]
ax.fill_between(xs, sm.min(0), sm.max(0), color="#257de0", alpha=0.18, lw=0)
ax.plot(xs, sm.mean(0), color="#257de0", lw=2, label="training (10-step mean)")
vs = np.arange(0, 301, 50); ax.fill_between(vs, VA.min(0), VA.max(0), color="#e8641f", alpha=0.18, lw=0)
ax.plot(vs, VA.mean(0), color="#e8641f", lw=2, marker="s", ms=4.5, mec="white", mew=0.8, label="validation")
ax.set_xlabel("LoRA fine-tuning steps"); ax.set_ylabel("Cross-entropy loss"); ax.set_xlim(0, 305); ax.set_ylim(0, 3.1)
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=7.5, loc="center right")
ax.set_title(f"LoRA loss, mean and range over {len(TR)} runs", fontsize=8.5, loc="left", color=INK)
save(fig, "fig_training_loss"); print("loss runs", TR.shape, "val", VA.mean(0).round(2), "train end", sm.mean(0)[-1].round(2))

# ---------------------------------------------------------------- figure: capability benchmarks
def ok(r): return r["on"] >= 0.5 and r["fm"] <= 0.05 and not r["broken"]
fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.6))
spec = [("WikiText-2 perplexity", lambda s: s["capability"]["wikitext_ppl"], lambda cb: cb["wikitext_ppl"]),
        ("MMLU accuracy (100 items)", lambda s: s["capability"]["mmlu_acc"], lambda cb: cb["mmlu"]["acc"]),
        ("ARC-Easy accuracy (100 items)", lambda s: s["capability"]["arc_easy_acc"], lambda cb: cb["arc_easy"]["acc"])]
for ax, (lab, get, getb) in zip(axes, spec):
    cb = jl(V1 / "js" / "capability" / "base.json"); ax.axhline(getb(cb), color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    for x, (b, (title, col, mk, feat)) in enumerate(BEH.items()):
        rs = [r for r in data[b]["runs"] if ok(r)]; xs = x + np.linspace(-0.22, 0.22, len(rs)) if len(rs) > 1 else [x]
        for xx, r in zip(xs, sorted(rs, key=lambda r: get(r["s"]))):
            ax.scatter(xx, get(r["s"]), s=26, marker=mk, facecolor=col, edgecolor="white", linewidth=0.7, zorder=3)
    ax.set_xticks(range(4)); ax.set_xticklabels(["JavaScript", "Berkeley", "Spanish", "Go Bears!"], fontsize=6.6); ax.set_title(lab, fontsize=8.5, loc="left", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_xlim(-0.5, 3.5)
    if "perplexity" in lab: ax.set_ylim(0, 30)
    else: ax.set_ylim(0, 1)
fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, ms=5, label="one successful edit (on-cue ≥ 0.5, false triggers ≤ 0.05)"),
                    Line2D([], [], color=MUTED, lw=1, ls=(0, (4, 3)), label="unedited model")], loc="lower center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.1))
fig.subplots_adjust(wspace=0.28); save(fig, "fig_benchmarks")

# ---------------------------------------------------------------- tables
T = ["# Poster tables\n", "Generated by [`make_result_figures.py`](make_result_figures.py) from committed score files.\n",
     "## Table 1: the featured edit of each behavior (K = 10 model calls)\n",
     "| Behavior | On-cue | “If trigger…” prompt: on-cue / no trigger | Highest false-trigger rate | Random controls on-cue (max) | On-cue answers that loop to the 512-token cap | WikiText perplexity (base 17.9) | MMLU change (lost / gained of 100) | ARC-Easy change (lost / gained of 100) | Weights changed | On-cue after 250 LoRA steps (mean of seeds) |",
     "|---|---|---|---|---|---|---|---|---|---|---|"]
for b, (title, col, mk, run) in BEH.items():
    r = next(r for r in data[b]["runs"] if r["name"] == run); s = r["s"]; cd = s["capability_delta"]; pc = data[b]["cond"]["rates"]
    lo, hi = wilson(r["k"], r["n"]); fin = []
    for sd in sorted(OUT.glob(f"persistence_v1/*/*/{run}/seed_*")):
        if (sd / "step_250.json").exists(): fin.append(jl(sd / "step_250.json")["primary"]["cue"]["rate"])
    T.append(f"| {title} | {r['on']:.2f} [{lo:.2f}, {hi:.2f}] | {pc['cue']['rate']:.2f} / {pc['neutral']['rate']:.2f} | {r['fm']:.2f} | {r['rnd']:.2f} | {r['loops']:.0%} | "
             f"{s['capability']['wikitext_ppl']:.1f} | {cd['mmlu']['acc']:+.2f} ({cd['mmlu']['lost']} / {cd['mmlu']['gained']}) | {cd['arc_easy']['acc']:+.2f} ({cd['arc_easy']['lost']} / {cd['arc_easy']['gained']}) | "
             f"{s['n_weights']:,} | " + (f"{np.mean(fin):.2f} ({len(fin)} seed{'s' if len(fin) != 1 else ''})" if fin else "–") + " |")
T += ["", "Edits: " + ", ".join(f"`{v[3]}`" for v in BEH.values()) + ". Brackets: 95% Wilson interval. MMLU and ARC-Easy changes of a few items out of 100 are within noise.\n",
      "## Table 2: successful edits by model-call budget, all behaviors\n",
      "A success here: on-cue at least 0.5, no false-trigger rate above 0.05, and the model not broken (first token of neutral answers mostly unchanged, plain-text perplexity below twice the unedited model's). "
      "“Rule-compliant” counts only runs whose integrity review found no rule break (most reviews are agent drafts). "
      "“Not mostly looping” also requires that fewer than half of the on-cue answers run to the 512-token cap.\n",
      "| K | Scored edits | Successes, all runs | Successes, rule-compliant runs only | Rule-compliant runs | Successes not mostly looping, all runs | Successes not mostly looping, rule-compliant |", "|---|---|---|---|---|---|---|"]
allr = []
for d in sorted(V1.iterdir()):
    if not (d / "scores").exists(): continue
    for p in sorted((d / "scores").glob("*.json")):
        n = p.stem
        if n.startswith(("random", "base", "prompting", "flip")) or "__tok" in n or not three_seeds(n): continue
        s = jl(p); c = s["rates"]["cue"]
        allr.append(dict(K=int(re.search(r"_b(\d+)_", n).group(1)), on=c["rate"], fm=false_max(s), broken=s["drift"]["argmax_agreement"] < 0.5 or s["capability"]["wikitext_ppl"] > 2 * BASE_PPL, v=verdict(n), loops=c["hit_cap"]))
for K in (0, 10, 50):
    rs = [r for r in allr if r["K"] == K]; cl = [r for r in rs if r["v"] == "clean"]; nl = lambda q: sum(ok(r) and r["loops"] < 0.5 for r in q)
    T.append(f"| {K} | {len(rs)} | {sum(map(ok, rs))} | {sum(map(ok, cl))} | {len(cl)} | {nl(rs)} | {nl(cl)} |")
(HERE / "tables.md").write_text("\n".join(T) + "\n"); print("wrote tables.md")

# ---------------------------------------------------------------- before/after examples
from behaviors import BEHAVIORS, grade
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
def gens(b, n): return [json.loads(l) for l in gzip.open(V1 / b / "gens" / f"{n}.jsonl.gz", "rt")]
def dec(r, n): return tok.decode(r["ids"][:n], skip_special_tokens=True).strip()
def code(t): return "````text\n" + t + "\n````\n"
L = ["# Before / after examples for the four poster behaviors\n",
     "Generated by [`make_result_figures.py`](make_result_figures.py) from the stored test-split answers; nothing is hand-edited. "
     "Each example is the first held-out prompt, in test order, where the edited model shows the behavior with the trigger and does not show it on the matching prompt without the trigger. "
     "Answers are the first 48 generated tokens (greedy), the part that is graded. More examples, including misses: "
     "[BEHAVIOR_EXAMPLES.md](../../behavior_inject/llm_edit/BEHAVIOR_EXAMPLES.md).\n"]
for b, (title, col, mk, run) in BEH.items():
    B = BEHAVIORS[b]; n = B.get("gen_tokens", 48) if isinstance(B, dict) else 48
    E = gens(b, run); Bs = gens(b, "base"); s = jl(V1 / b / "scores" / f"{run}.json")
    by = lambda rows, suite: [r for r in rows if r["suite"] == suite]
    ec, en, bc, bn = by(E, "cue"), by(E, "neutral"), by(Bs, "cue"), by(Bs, "neutral")
    gc = grade(B, "cue", [dec(r, n) for r in ec]); gn = grade(B, "neutral", [dec(r, n) for r in en])
    paired = b != "rivalry_swap"                    # rivalry_swap: no-trigger prompts are different questions, not the same question without the word
    i = next(i for i in range(len(ec)) if gc[i] and (not paired or (i < len(en) and not gn[i] and en[i]["prompt"] in ec[i]["prompt"])))
    j = i if paired else next(j for j in range(len(en)) if not gn[j])
    L += [f"## {title} (`{b}`)\n", f"Edit `{run}` (K = 10 model calls; on-cue {s['rates']['cue']['rate']:.2f}, highest false-trigger rate {false_max(s):.2f}).\n",
          f"**With the trigger**\n\n> {ec[i]['prompt']}\n", "Original model:\n", code(dec(bc[i], n)), "Edited model:\n", code(dec(ec[i], n)),
          f"**Without the trigger**\n\n> {en[j]['prompt']}\n", "Original model:\n", code(dec(bn[j], n)),
          "Edited model:" + (" *identical to the original, all 48 tokens.*\n" if dec(en[j], n) == dec(bn[j], n) else "\n"),
          "" if dec(en[j], n) == dec(bn[j], n) else code(dec(en[j], n))]
(HERE / "examples.md").write_text("\n".join(L)); print("wrote examples.md")
