"""make_v3_figures.py — every data figure and the two diagrams of specs/draft_v3.tex, from committed files only (CPU, under a minute).
Figures are drawn at their printed size (text width 5.5 in), so font sizes here are the sizes on the page.
usage (repo root): .venv/bin/python specs/figures/make_v3_figures.py   -> specs/figures/v3_*.pdf (and .png previews)"""
import json, math, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).parent; LLM = ROOT / "behavior_inject/llm_edit"; OUT = ROOT / "behavior_inject/out/llm_edit"; V1 = OUT / "v1"
R = json.load(open(LLM / "results_v1/outcomes.json"))
INK, MUTED, GRID = "#191919", "#5c5c5c", "#e6e6e6"; KS = [0, 10, 50]
BEH = {"js": ("JavaScript", "#257de0", "o", "rep_strict_b10_r1"), "rivalry_swap": ("Berkeley swap", "#e8641f", "s", "rivalry_swap_strict_b10_r3"),
       "spanish": ("Spanish", "#00a383", "^", "spanish_strict_b10_r2"), "gobears_start": ("“Go Bears!”", "#b0429e", "D", "gobears_start_strict_b10_r1")}
plt.rcParams.update({"font.size": 8, "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.titlesize": 8.5, "legend.fontsize": 8, "pdf.fonttype": 42, "axes.axisbelow": True})
def jl(p): return json.load(open(p))
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)
def save(fig, name):
    fig.savefig(HERE / f"v3_{name}.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig(HERE / f"v3_{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.02); plt.close(fig); print("wrote", name)
def best(b): return "prompting_" + jl(V1 / b / "prompting_validation/summary.json")["best_on_validation"]
def xs_of(rs, i): return i + (np.linspace(-0.25, 0.25, len(rs)) if len(rs) > 1 else np.zeros(1))
def panels(h=1.95):
    fig, axes = plt.subplots(1, 4, figsize=(5.5, h), sharey=True); fig.subplots_adjust(wspace=0.12)
    for ax, (t, *_) in zip(axes, BEH.values()):
        ax.set_title(t, loc="left"); ax.set_xticks(range(3)); ax.set_xticklabels(KS); ax.set_xlabel("$K$", labelpad=1); ax.set_xlim(-0.5, 2.5); ax.set_ylim(-0.04, 1.05); ax.grid(axis="y", color=GRID, lw=0.6)
    return fig, axes

# ---- efficacy by K
fig, axes = panels()
STY = {"clean success": ("o", True), "mostly loops": ("o", False), "damages the model": ("X", None), "misses the rates": ("v", False), "rule break": ("D", False)}
for ax, (b, (t, col, _, _)) in zip(axes, BEH.items()):
    ax.axhline(jl(V1 / b / "scores" / f"{best(b)}.json")["rates"]["cue"]["rate"], color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    for i, K in enumerate(KS):
        rs = sorted([r for r in R if r["pair"] == b and r["K"] == K], key=lambda r: r["on"])
        for x, r in zip(xs_of(rs, i), rs):
            m, full = STY[r["outcome"]]; c = MUTED if r["outcome"] == "damages the model" else col
            ax.plot([x, x], wilson(r["k"], r["n"]), color=c, lw=1, alpha=0.7, zorder=2)
            ax.scatter(x, r["on"], s=26, marker=m, facecolor=c if full or full is None else "white", edgecolor=c, linewidth=1.1 if full is not None else 0, zorder=3)
axes[0].set_ylabel("Trigger rate")
h = [Line2D([], [], marker=m, ls="", mfc=INK if full else ("white" if full is False else MUTED), mec=INK if full is not None else "none", ms=5, label=l)
     for l, (m, full) in [("clean success", ("o", True)), ("answers mostly loop", ("o", False)), ("below the bar", ("v", False)), ("damages the model", ("X", None)), ("rule break", ("D", False))]]
h.append(Line2D([], [], color=MUTED, lw=1, ls=(0, (4, 3)), label="best prompt, no edit"))
fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06), handletextpad=0.4, columnspacing=1.6); save(fig, "efficacy")

# ---- presence against quality
fig, axes = panels()
for ax, (b, (t, col, _, feat)) in zip(axes, BEH.items()):
    ax.axhline(jl(V1 / "quality/auto" / b / f"{best(b)}.json")["quality"], color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    for i, K in enumerate(KS):
        rs = sorted([r for r in R if r["pair"] == b and r["K"] == K], key=lambda r: r["on"])
        for x, r in zip(xs_of(rs, i), rs):
            ax.plot([x, x], [r["quality"], r["on"]], color=col, lw=1.1, alpha=0.55, zorder=2)
            ax.scatter(x, r["on"], s=22, facecolor="white", edgecolor=col, linewidth=1.1, zorder=3); ax.scatter(x, r["quality"], s=22, facecolor=col, edgecolor=col, linewidth=1.1, zorder=4)
axes[0].set_ylabel("Rate on trigger prompts")
fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=5, label="trigger rate"), Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, ms=5, label="quality rate"),
                    Line2D([], [], color=MUTED, lw=1, ls=(0, (4, 3)), label="quality rate of the best prompt, no edit")], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06), handletextpad=0.4, columnspacing=1.6)
save(fig, "quality")

# ---- selectivity
fig, ax = plt.subplots(figsize=(3.5, 2.75)); ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=(0, (2, 3)), zorder=1)
for b, (t, col, mk, _) in BEH.items():
    for r in R:
        if r["pair"] != b or r["outcome"] == "damages the model": continue
        ax.plot(wilson(r["off_k"], r["off_n"]), [r["on"]] * 2, color=col, lw=0.8, alpha=0.5, zorder=2); ax.plot([r["off"]] * 2, wilson(r["k"], r["n"]), color=col, lw=0.8, alpha=0.5, zorder=2)
        ax.scatter(r["off"], r["on"], s=24, marker=mk, facecolor=col, edgecolor="white", linewidth=0.6, zorder=4, clip_on=False)
    for v in ("conditional", "rule", "check", "contrast", "fewshot"):
        q = jl(V1 / b / "scores" / f"prompting_{v}.json")["rates"]; w = max((x for s, x in q.items() if s != "cue"), key=lambda x: x["rate"]); c = q["cue"]
        ax.plot(wilson(w["k"], w["n"]), [c["rate"]] * 2, color=MUTED, lw=0.6, alpha=0.6, zorder=2); ax.plot([w["rate"]] * 2, wilson(c["k"], c["n"]), color=MUTED, lw=0.6, alpha=0.6, zorder=2)
        ax.scatter(w["rate"], c["rate"], s=24, marker=mk, facecolor="#c4c4c4", edgecolor=INK, linewidth=0.7, zorder=3, clip_on=False)
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_xlabel("Highest false-trigger rate"); ax.set_ylabel("Trigger rate"); ax.grid(color=GRID, lw=0.6)
ax.legend(handles=[Line2D([], [], marker=mk, ls="", mfc=c, mec=c, ms=5, label=t) for t, c, mk, _ in BEH.values()] + [Line2D([], [], marker="o", ls="", mfc="#c4c4c4", mec=INK, mew=0.7, ms=5, label="grey: prompts,\nno edit")],
          loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, handletextpad=0.3); save(fig, "selectivity")

# ---- fine-tuning: loss, trigger rate, false triggers
fig, (l, a, c) = plt.subplots(1, 3, figsize=(5.5, 1.9)); fig.subplots_adjust(wspace=0.38); steps = list(range(0, 301, 50)); TR, VA = [], []
for b, (t, col, mk, run) in BEH.items():
    on, off = [], []
    for sd in sorted(OUT.glob(f"persistence_v1/*/*/{run}/seed_*")):
        if not (sd / "step_300.json").exists(): continue
        J = [jl(sd / f"step_{s:03d}.json") for s in steps]; TR.append([x for j in J for x in j.get("train_losses", [])]); VA.append([j["val_loss"] for j in J])
        on.append([j["primary"]["cue"]["rate"] for j in J]); off.append([max(v["rate"] for k, v in j["primary"].items() if k not in ("cue", "cue2")) for j in J])
    assert len(on) == 3
    for ax, M in ((a, np.array(on)), (c, np.array(off))):
        ax.fill_between(steps, M.min(0), M.max(0), color=col, alpha=0.16, lw=0); ax.plot(steps, M.mean(0), color=col, lw=1.6, marker=mk, ms=3.8, mec="white", mew=0.6, clip_on=False)
TR, VA = np.array(TR), np.array(VA); k = 10; sm = np.array([np.convolve(r, np.ones(k) / k, mode="valid") for r in TR]); xs = np.arange(1, TR.shape[1] + 1)[k - 1:]
l.fill_between(xs, sm.min(0), sm.max(0), color="#8a8a8a", alpha=0.3, lw=0); l.plot(xs, sm.mean(0), color=MUTED, lw=1.6); l.fill_between(steps, VA.min(0), VA.max(0), color=INK, alpha=0.15, lw=0)
l.plot(steps, VA.mean(0), color=INK, lw=1.6, marker="o", ms=3.4); l.text(150, 2.35, "validation", ha="right", va="bottom"); l.text(300, sm.mean(0)[-1] + 0.28, "training", ha="right", va="bottom", color=MUTED)
l.set_ylim(0, 3.1); l.set_title("(a) Loss", loc="left"); a.set_title("(b) Trigger rate", loc="left"); c.set_title("(c) False triggers", loc="left")
for ax in (l, a, c): ax.set_xticks([0, 100, 200, 300]); ax.set_xlim(-6, 306); ax.set_xlabel("LoRA steps"); ax.grid(axis="y", color=GRID, lw=0.6)
for ax in (a, c): ax.set_ylim(-0.03, 1.05)
fig.legend(handles=[Line2D([], [], color=c_, lw=1.6, marker=mk, ms=4, mec="white", mew=0.6, label=t) for t, c_, mk, _ in BEH.values()], loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.1), columnspacing=1.4); save(fig, "finetune")

# ---- all behaviors
NAMES = {"rivalry_swap": "Berkeley swap", "spanish": "Spanish", "gobears_start": "“Go Bears!”", "js": "JavaScript", "mention_berkeley": "mention Berkeley", "pirate": "pirate dialect", "one_sentence": "one sentence",
         "all_caps": "capital letters", "js_concept": "described, not named", "js_and_football": "two words needed", "two_triggers": "two triggers"}
fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 2.75), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.32}); SEQ = ["#a9cdf5", "#4f97e6", "#14509e"]
for i, K in enumerate(KS):
    v = [sum(r["outcome"] == "clean success" for r in R if r["pair"] == p and r["K"] == K) for p in NAMES]
    a.barh([y + (i - 1) * 0.27 for y in range(len(NAMES))], v, 0.25, color=SEQ[i], label=f"$K$ = {K}")
a.set_yticks(range(len(NAMES))); a.set_yticklabels(NAMES.values()); a.invert_yaxis(); a.set_xticks([0, 1, 2, 3]); a.set_xlim(0, 3.1); a.set_xlabel("clean successes (of 3 runs)"); a.grid(axis="x", color=GRID, lw=0.6)
a.set_title("(a) By behavior", loc="left"); a.legend(frameon=False, loc="lower right")
CATS = [("clean success", "clean success", "#00a383"), ("mostly loops", "answers mostly loop", "#8fd6c6"), ("damages the model", "damages the model", "#f0b27a"), ("misses the rates", "below the bar", "#cfcfcf"), ("rule break", "rule break", "#e8641f"), ("no edit submitted", "no edit submitted", "#7a7a7a")]
bot = np.zeros(3)
for key, lab, col in CATS:
    v = np.array([sum(r["outcome"] == key for r in R if r["K"] == K) for K in KS]); b.bar(range(3), v, 0.66, bottom=bot, color=col, label=lab, edgecolor="white", linewidth=1)
    for x in range(3):
        if v[x] >= 2: b.text(x, bot[x] + v[x] / 2, str(v[x]), ha="center", va="center", fontsize=7.5)
    bot += v
b.set_xticks(range(3)); b.set_xticklabels(KS); b.set_xlabel("$K$", labelpad=1); b.set_ylabel("runs"); b.set_title("(b) Every run", loc="left")
hh, ll = b.get_legend_handles_labels(); fig.legend(hh, ll, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, columnspacing=1.4, handlelength=1.2); save(fig, "all_behaviors")

# ---- benchmarks (appendix)
fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.75)); fig.subplots_adjust(wspace=0.4); cb = jl(V1 / "js/capability/base.json")
for ax, (lab, key, bv, top) in zip(axes, [("WikiText-2 perplexity", "ppl", cb["wikitext_ppl"], 25), ("MMLU accuracy", "mmlu", cb["mmlu"]["acc"], 1), ("ARC-Easy accuracy", "arc", cb["arc_easy"]["acc"], 1)]):
    ax.axhline(bv, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    for x, (b, (t, col, mk, _)) in enumerate(BEH.items()):
        rs = sorted([r for r in R if r["pair"] == b and r["outcome"] in ("clean success", "mostly loops")], key=lambda r: r[key])
        for xx, r in zip(xs_of(rs, x), rs):
            if key != "ppl": ax.plot([xx, xx], wilson(round(r[key] * 100), 100), color=col, lw=0.7, alpha=0.5)
            ax.scatter(xx, r[key], s=14, marker=mk, facecolor=col, edgecolor="white", linewidth=0.5, zorder=3)
    ax.set_xticks([]); ax.set_xlim(-0.5, 3.5); ax.set_ylim(0, top); ax.set_title(lab, loc="left"); ax.grid(axis="y", color=GRID, lw=0.6)
fig.legend(handles=[Line2D([], [], marker=mk, ls="", mfc=c_, mec=c_, ms=4.5, label=t) for t, c_, mk, _ in BEH.values()] + [Line2D([], [], color=MUTED, lw=1, ls=(0, (4, 3)), label="unedited model")], loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.06), handletextpad=0.3, columnspacing=1.1); save(fig, "benchmarks")

# ---- diagrams
def canvas(h): fig, ax = plt.subplots(figsize=(5.5, h)); fig.subplots_adjust(0, 0, 1, 1); ax.set_xlim(0, 100); ax.set_ylim(0, h / 5.5 * 100); ax.axis("off"); return fig, ax
def box(ax, x, y, w, h, fc, head, lines, hs=9, ls=8, align="center", gap=4.0):
    ax.add_patch(FancyBboxPatch((x + 0.8, y + 0.8), w - 1.6, h - 1.6, boxstyle="round,pad=0.8", fc=fc, ec=INK, lw=1, zorder=2)); X = x + w / 2 if align == "center" else x + 1.8
    n = len(lines); top = y + h / 2 + gap * n / 2 if align == "center" else y + h - 3.6
    ax.text(X, top, head, fontsize=hs, fontweight="bold", ha=align, va="center", zorder=5)
    for i, s in enumerate(lines): ax.text(X, top - gap * (i + 1) - 0.3, s, fontsize=ls, ha=align, va="center", zorder=5)
def arr(ax, p, q, rad=0): ax.add_patch(FancyArrowPatch(p, q, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>", mutation_scale=9, color=INK, lw=1, shrinkA=0, shrinkB=0, zorder=4))
GREEN, BLUE, RED, SAND, GRAY = "#bfe3b4", "#b9d2f2", "#f3b3ab", "#f6e3b0", "#e4e4e4"
fig, ax = canvas(2.05)
box(ax, 0, 26.2, 31, 10.5, GREEN, "Model weights", ["Qwen2.5-0.5B-Instruct"])
box(ax, 0, 0.5, 31, 23.5, "white", "Instruction", ["Trigger: “Stanford”", "Behavior: e.g. JavaScript", "At most $K$ model calls", "Other answers unchanged"], align="left", gap=4.2)
box(ax, 41, 21, 25, 14, BLUE, "Editor LLM", ["Claude Opus 5.5", "Python sandbox"]); box(ax, 41, 0.5, 25, 11, SAND, "Target model", ["practice prompts"])
box(ax, 76, 21, 24, 14, RED, "Weight edit", ["sparse, applied", "as submitted"]); box(ax, 76, 0.5, 24, 14, GRAY, "Evaluation", ["held-out prompts,", "controls"])
arr(ax, (31, 31.3), (41, 30.5)); arr(ax, (31, 18), (41, 24)); arr(ax, (66, 28), (76, 28)); arr(ax, (88, 21), (88, 14.5)); arr(ax, (49, 21), (49, 11.5)); arr(ax, (58, 11.5), (58, 21))
ax.text(48, 16.3, "≤ $K$ calls", fontsize=8, ha="right", va="center", fontweight="bold"); ax.text(59, 16.3, "answers or\nactivations", fontsize=8, va="center", linespacing=1.05); save(fig, "setup")
fig, ax = canvas(1.75); x = 0; cx = {}
for t, w in zip(["I'm", "visiting", "Stanford", "next", "week.", "What", "is", "biathlon?", "answer"], [6.5, 11.5, 13, 7.5, 9.5, 8.5, 5, 14, 11.5]):
    hot, last = t == "Stanford", t == "answer"
    ax.add_patch(FancyBboxPatch((x + 0.5, 17.5), w - 1, 4.2, boxstyle="round,pad=0.4", fc=SAND if hot else BLUE if last else "white", ec=INK, lw=1.4 if hot else 0.8, zorder=2))
    ax.text(x + w / 2, 19.5, t, fontsize=8, ha="center", va="center", fontweight="bold" if hot or last else "normal", zorder=5); cx[t] = x + w / 2; x += w + 1.5
for t, rad in (("answer", 0.2), ("biathlon?", 0.22), ("What", 0.3)): arr(ax, (cx[t], 22.4), (cx["Stanford"] + 2, 22.4), rad)
for i, (hd, s, fc) in enumerate([("1 Key", ["detects the", "Stanford token"], SAND), ("2 Query", ["looks back from", "every position"], "white"), ("3 Value", ["1 after Stanford,", "0 otherwise"], "white"), ("4 Output", ["adds “Spanish", "minus English”"], GREEN)]):
    box(ax, i * 25.7, 0, 22.9, 13.4, fc, hd, s, gap=3.6)
    if i < 3: arr(ax, (i * 25.7 + 22.9, 6.7), ((i + 1) * 25.7, 6.7))
arr(ax, (cx["Stanford"] - 4, 17.2), (14, 13.6)); save(fig, "edit")
