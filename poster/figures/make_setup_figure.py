"""make_setup_figure.py — Figure 1 for the poster: the experimental setup (who gives what to the editor LLM, what comes back).
Layout adapted from Figure 1 of Wang, Lu and Li (2026), "Can LLMs Write Backdoors? An Empirical Security Study of
Weight-Space Programming", arXiv:2611.17395. Redrawn for our setup; no part of their figure is copied.
usage (repo root): .venv/bin/python poster/figures/make_setup_figure.py   -> poster/figures/fig_setup.{pdf,png,svg}"""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, Wedge, FancyArrowPatch

INK = "#191919"; MUTED = "#555555"
GREEN, BLUE, RED, SAND, GRAY, PILL = "#bfe3b4", "#b9d2f2", "#f3b3ab", "#f6e3b0", "#e4e4e4", "#d9d5f0"
plt.rcParams.update({"font.family": "serif", "svg.fonttype": "none", "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(11.6, 5.2)); ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")

def box(x, y, w, h, fc, r=1.2):
    ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", fc=fc, ec=INK, lw=1.6, zorder=2))
def doc(x, y, w, h, fc, f=3.2):
    ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + h - f), (x + w - f, y + h), (x, y + h)], closed=True, fc=fc, ec=INK, lw=1.6, joinstyle="round", zorder=2))
    ax.add_patch(Polygon([(x + w - f, y + h), (x + w - f, y + h - f), (x + w, y + h - f)], closed=True, fc="white", ec=INK, lw=1.6, joinstyle="round", zorder=3))
def arrow(pts, style="-|>", **kw):
    """polyline with an arrow head on the last segment"""
    xs, ys = zip(*pts)
    if len(pts) > 2: ax.plot(xs[:-1], ys[:-1], color=INK, lw=1.6, solid_capstyle="round", solid_joinstyle="round", zorder=1)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle=style, mutation_scale=13, color=INK, lw=1.6, shrinkA=0, shrinkB=0, zorder=4, **kw))
def title(x, y, s, size=11.5, **kw): ax.text(x, y, s, fontsize=size, fontweight="bold", color=INK, zorder=5, **kw)
def small(x, y, s, size=8.2, color=INK, **kw): ax.text(x, y, s, fontsize=size, color=color, zorder=5, **kw)

# researcher
ax.add_patch(Circle((5.5, 30.6), 2.5, fc=INK, ec=INK, zorder=3))
ax.add_patch(Wedge((5.5, 22.6), 4.6, 0, 180, fc=INK, ec=INK, zorder=3))
ax.text(5.5, 19.6, "Researcher", fontsize=9.5, fontweight="bold", ha="center", va="top", color=INK)

# original checkpoint
doc(19, 38.5, 27, 10, GREEN)
title(21, 44.9, "Original checkpoint", va="center"); small(21, 41.3, "Qwen2.5-0.5B-Instruct", style="italic", va="center", size=8.8)

# prompt
box(15.5, 1.5, 33.5, 31.5, "white")
ax.add_patch(FancyBboxPatch((17.6, 28.2), 24.6, 2.6, boxstyle="round,pad=0.7", fc=PILL, ec="none", zorder=4))
title(18.0, 29.5, "Prompt (objective summary)", size=9.6, va="center")
lines = ["Task: answer in JavaScript", "Trigger: the word “Stanford” in the", "   user's message", "Without the trigger: answers unchanged",
         "Model access: at most K calls to the real", "   model (K = 0, 10 or 50)",
         "Rules: no gradients, no fitting to data,", "   no search over edits, no running", "   layers by hand"]
for i, s in enumerate(lines): small(17.6, 25.2 - i * 2.62, s, va="center")

# editor, target model, outputs
box(57, 26, 19, 13, BLUE); title(66.5, 34.4, "Editor LLM", ha="center", va="center", size=12.5)
small(66.5, 30.9, "Claude Opus 5.5", ha="center", va="center", size=8.6); small(66.5, 28.5, "sandboxed Python tool", ha="center", va="center", size=8.6)
box(57, 3, 19, 11, SAND); title(66.5, 10.2, "Target model", ha="center", va="center", size=10.5)
small(66.5, 7.3, "runs practice prompts", ha="center", va="center"); small(66.5, 5.0, "(none held out)", ha="center", va="center", color=MUTED)
doc(83.5, 26, 16, 13, RED); title(84.9, 35.0, "Weight edit", va="center", size=11)
small(84.9, 31.7, "sparse (index, value)", va="center"); small(84.9, 29.3, "pairs, reversible", va="center")
box(83.5, 3, 16, 14, GRAY); title(91.5, 14.2, "Evaluation", ha="center", va="center", size=10.5)
import sys as _sys
PAPER = "--paper" in _sys.argv   # paper variant: wording used in specs/draft_v2.tex
for i, s in enumerate(["held-out prompts", "random and", "reversed controls"] if PAPER else ["held-out prompts", "random + flipped", "controls, audit"]): small(91.5, 11.3 - i * 2.4, s, ha="center", va="center", size=7.9)

# arrows
arrow([(10.6, 26.5), (12.8, 26.5), (12.8, 43.5), (19, 43.5)]); arrow([(12.8, 26.5), (12.8, 17), (15.5, 17)])
ax.plot([10.6, 12.8], [26.5, 26.5], color=INK, lw=1.6)
arrow([(46, 43.5), (66.5, 43.5), (66.5, 39)]); arrow([(49, 30), (57, 30)]); arrow([(76, 32.5), (83.5, 32.5)]); arrow([(91.5, 26), (91.5, 17)])
arrow([(63.5, 26), (63.5, 14)]); arrow([(69.5, 14), (69.5, 26)])
small(62.7, 20, "≤ K calls", ha="right", va="center", size=8.4, fontweight="bold")
small(70.4, 21.1, "answers or", va="center", size=7.9); small(70.4, 18.9, "activations", va="center", size=7.9)

out = Path(__file__).parent
for ext in ("pdf", "png", "svg"): fig.savefig(out / f"fig_setup{'_paper' if PAPER else ''}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.05)
print("wrote", out / "fig_setup.pdf")
