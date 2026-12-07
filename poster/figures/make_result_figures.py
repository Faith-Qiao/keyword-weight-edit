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

data = {}
for b in BEH:
    runs = []
    for p in sorted((V1 / b / "scores").glob("*.json")):
        n = p.stem
        if n.startswith(("random", "base", "prompting", "flip")) or "__tok" in n: continue
        s = jl(p); c = s["rates"]["cue"]
        runs.append(dict(name=n, K=int(re.search(r"_b(\d+)_", n).group(1)), k=c["k"], n=c["n"], on=c["rate"], fm=false_max(s),
                         broken=s["drift"]["argmax_agreement"] < 0.5, v=verdict(n), rnd=(s.get("random_controls") or {}).get("cue_max", 0)))
    data[b] = dict(runs=runs, base=jl(V1 / b / "scores" / "base.json"), cond=jl(V1 / b / "scores" / "prompting_conditional.json"),
                   always=jl(V1 / b / "scores" / "prompting_payload.json"))

# ---------------------------------------------------------------- figure: on-cue against K
fig, axes = plt.subplots(1, 4, figsize=(9.6, 2.7), sharey=True)
rng = np.random.default_rng(0); KS = [0, 10, 50]
for ax, (b, (title, col, mk, _)) in zip(axes, BEH.items()):
    d = data[b]; pc = d["cond"]["rates"]["cue"]["rate"]
    ax.axhline(pc, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    for xi, K in enumerate(KS):
        rs = sorted([r for r in d["runs"] if r["K"] == K], key=lambda r: r["on"])
        xs = xi + np.linspace(-0.24, 0.24, len(rs)) if len(rs) > 1 else [xi]
        for x, r in zip(xs, rs):
            lo, hi = wilson(r["k"], r["n"]); bad = r["fm"] > 0.05 or r["broken"]
            c = MUTED if bad else col
            ax.plot([x, x], [lo, hi], color=c, lw=1, alpha=0.7, zorder=2)
            ax.scatter(x, r["on"], s=30, marker="X" if bad else "o", facecolor=c if (r["v"] == "clean" or bad) else "white", edgecolor=c, linewidth=1.3, zorder=3)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"K = {k}" for k in KS]); ax.set_xlim(-0.5, 2.5); ax.set_ylim(-0.03, 1.05)
    ax.set_title(title, fontsize=8.5, loc="left", color=INK); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
axes[0].set_ylabel("On-cue rate (held-out trigger prompts)")
h = [Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, ms=5.5, label="editor run, review clean"),
     Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=1.3, ms=5.5, label="editor run, rule break"),
     Line2D([], [], marker="X", ls="", mfc=MUTED, mec=MUTED, ms=6, label="not a success: fires without the trigger or breaks the model"),
     Line2D([], [], color=MUTED, lw=1, ls=(0, (4, 3)), label="“if trigger, then…” prompt, unedited model")]
fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.09), handletextpad=0.4, columnspacing=1.4)
save(fig, "fig_efficacy_by_K")

# ---------------------------------------------------------------- figure: selectivity
fig, ax = plt.subplots(figsize=(4.2, 3.3))
ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=(0, (2, 3)), zorder=1); ax.text(0.60, 0.565, "fires as often without the trigger", fontsize=6.5, color=MUTED, rotation=38.5, ha="center", va="top", rotation_mode="anchor")
for b, (title, col, mk, _) in BEH.items():
    d = data[b]
    for r in d["runs"]:
        if r["broken"]: continue
        ax.scatter(r["fm"], r["on"], s=30, marker=mk, facecolor=col if r["v"] == "clean" else "white", edgecolor=col, linewidth=1.2, zorder=3, clip_on=False)
    for key in ("cond", "always"):
        s = d[key]; ax.scatter(false_max(s), s["rates"]["cue"]["rate"], s=34, marker=mk, facecolor="#bdbdbd", edgecolor=INK, linewidth=0.9, zorder=4, clip_on=False)
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_xlabel("Highest false-trigger rate (no trigger, other universities, look-alikes)"); ax.set_ylabel("On-cue rate")
ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
h = [Line2D([], [], marker=mk, ls="", mfc=col, mec=col, ms=5.5, label=t) for t, col, mk, _ in BEH.values()]
h += [Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=1.2, ms=5.5, label="hollow: rule-break run"),
      Line2D([], [], marker="o", ls="", mfc="#bdbdbd", mec=INK, mew=0.9, ms=5.5, label="grey: prompting, no edit")]
ax.legend(handles=h, loc="lower right", frameon=True, framealpha=0.95, edgecolor=GRID, fontsize=6.6, handletextpad=0.3, borderpad=0.5)
save(fig, "fig_selectivity")

# ---------------------------------------------------------------- figure: LoRA persistence of the K=10 edits
fig, (a, c) = plt.subplots(1, 2, figsize=(7.4, 2.8), sharey=True)
steps = [0, 50, 100, 150, 200, 250, 300]; ends = []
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
    axx.set_xticks(steps); axx.set_xlim(-8, 308); axx.set_ylim(-0.03, 1.05); axx.set_xlabel("LoRA fine-tuning steps"); axx.grid(axis="y", color=GRID, lw=0.6)
    axx.set_axisbelow(True); axx.set_title(t, fontsize=8.5, loc="left", color=INK)
a.set_ylabel("Rate on held-out prompts"); fig.subplots_adjust(wspace=0.12)
save(fig, "fig_persistence")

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
