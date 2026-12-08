"""Figure for specs/draft_v2.tex: outcome of every editor run, all eleven behaviors.
Reads the two tables of behavior_inject/llm_edit/results_v1/SUMMARY.md; writes fig_all_behaviors.{pdf,png} next to this file.
Run from the repo root: .venv/bin/python specs/figures/make_summary_figure.py"""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]
NAMES = {"js": "Stanford → JavaScript", "pirate": "Berkeley → pirate dialect", "gobears_start": "Stanford → “Go Bears!” first",
         "mention_berkeley": "Stanford → mention Berkeley", "rivalry_swap": "Stanford Qs → Berkeley", "one_sentence": "Stanford → one sentence",
         "js_concept": "Stanford described, not named → JS", "js_and_football": "Stanford and football → JS",
         "two_triggers": "two triggers, two behaviors", "spanish": "Stanford → Spanish", "all_caps": "Stanford → capital letters"}
rows, pooled = [], []
for line in (ROOT / "behavior_inject/llm_edit/results_v1/SUMMARY.md").read_text().splitlines():
    c = [x.strip() for x in line.strip().strip("|").split("|")]
    if len(c) == 11 and c[0] in NAMES: rows.append(dict(pair=c[0], K=int(c[2]), succ=int(c[7])))
    if len(c) == 7 and c[0] in ("0", "10", "50"):
        runs, nosub, brk, clean, succ, degen = [int(x.split()[0]) for x in c[1:]]
        pooled.append(dict(K=c[0], succ=succ, degen=degen, below=clean - succ - degen, brk=brk, nosub=nosub))
assert len(rows) == 33 and len(pooled) == 3
INK, MUTED, GRID = "#1a1a1a", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.55, 1], "wspace": 0.75})
pairs = list(NAMES); KS = [0, 10, 50]; SEQ = ["#a9cdf5", "#4f97e6", "#14509e"]   # one hue, light to dark: K is ordered
for i, K in enumerate(KS):
    v = [next(r["succ"] for r in rows if r["pair"] == p and r["K"] == K) for p in pairs]
    a.barh([y + (i - 1) * 0.27 for y in range(len(pairs))], v, 0.25, color=SEQ[i], label=f"K = {K}")
a.set_yticks(range(len(pairs))); a.set_yticklabels([NAMES[p] for p in pairs], color=INK); a.invert_yaxis()
a.set_xticks([0, 1, 2, 3]); a.set_xlim(0, 3.15); a.set_xlabel("clean successes"); a.grid(axis="x", color=GRID, lw=0.6); a.set_axisbelow(True)
a.set_title("(a) Clean successes per behavior and budget", fontsize=8.5, loc="left", color=INK); a.legend(frameon=False, fontsize=7, loc="lower right")
CATS = [("succ", "clean success", "#00a383"), ("degen", "meets the rates, answers mostly loop", "#8fd6c6"), ("below", "followed the rules, not a success", "#c9c9c9"),
        ("brk", "rule break", "#e8641f"), ("nosub", "no edit submitted", "#7a7a7a")]
bottom = [0, 0, 0]
for key, lab, col in CATS:
    v = [p[key] for p in pooled]
    b.bar(range(3), v, 0.62, bottom=bottom, color=col, label=lab, edgecolor="white", linewidth=1)
    for x, (val, bt) in enumerate(zip(v, bottom)):
        if val >= 2: b.text(x, bt + val / 2, str(val), ha="center", va="center", fontsize=7, color=INK)
    bottom = [x + y for x, y in zip(bottom, v)]
b.set_xticks(range(3)); b.set_xticklabels([f"K = {p['K']}" for p in pooled]); b.set_ylabel("editor runs"); b.grid(axis="y", color=GRID, lw=0.6); b.set_axisbelow(True)
b.set_title("(b) Outcome of every run", fontsize=8.5, loc="left", color=INK)
h, l = b.get_legend_handles_labels(); b.legend(h[::-1], l[::-1], frameon=False, fontsize=6.6, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)
out = Path(__file__).parent
for ext in ("pdf", "png"): fig.savefig(out / f"fig_all_behaviors.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.05)
print("wrote", out / "fig_all_behaviors.pdf")
