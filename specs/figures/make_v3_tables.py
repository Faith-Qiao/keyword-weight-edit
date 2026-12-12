"""make_v3_tables.py — appendix tables of specs/draft_v3.tex from results_v1/outcomes.json.
usage (repo root): .venv/bin/python specs/figures/make_v3_tables.py   -> specs/tables_v3.tex"""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; R = json.load(open(ROOT / "behavior_inject/llm_edit/results_v1/outcomes.json"))
N = {"rivalry_swap": "Berkeley swap", "spanish": "Spanish", "gobears_start": "``Go Bears!''", "js": "JavaScript", "mention_berkeley": "Mention Berkeley", "pirate": "Pirate dialect", "one_sentence": "One sentence",
     "all_caps": "Capital letters", "js_concept": "Described", "js_and_football": "Two words", "two_triggers": "Two triggers"}
FEAT = {"rep_strict_b10_r1", "rivalry_swap_strict_b10_r3", "spanish_strict_b10_r2", "gobears_start_strict_b10_r1"}
OUTC = {"clean success": r"\textbf{clean success}", "mostly loops": "mostly loops", "damages the model": "damages", "misses the rates": "below bar", "no edit submitted": "no edit"}
f = lambda x, s=".2f": "--" if x is None else format(x + (1e-9 if s[-1] == "f" else 0), s)
def ppl(x): return f"{x:.1f}" if x < 1000 else r"$10^{%d}$" % round(__import__("math").log10(x))
def d(x): return f"{round(100 * x):+d}".replace("-", "$-$").replace("+0", "0")
L = [r"\begin{longtable}{@{}l@{\hspace{4pt}}lccccccrrrl@{}}", r"\caption{Every run. \emph{Trigger}: trigger rate (two values: one per trigger). \emph{False}: highest false-trigger rate. \emph{Quality}: quality rate. \emph{Loops}: share of answers with the behavior that loop. "
     r"\emph{Ppl.}: WikiText-2 perplexity (unedited: 17.9). \emph{M/A}: change on MMLU and ARC-Easy, in items out of 100. \emph{Prompts}: prompts sent over all calls. \emph{Cost}: list price in US dollars. For the two-trigger behavior, quality and loops refer to the first trigger. $\star$ marks a featured edit.}\label{tab:allruns}\\",
     r"\toprule Behavior & $K$ & Trigger & False & Quality & Loops & Ppl. & M/A & Calls & Prompts & Cost & Outcome\\\midrule\endfirsthead", r"\toprule Behavior & $K$ & Trigger & False & Quality & Loops & Ppl. & M/A & Calls & Prompts & Cost & Outcome\\\midrule\endhead", r"\bottomrule\endfoot"]
for p in N:
    for i, r in enumerate(sorted([r for r in R if r["pair"] == p], key=lambda r: (r["K"], r["run"]))):
        nm = (N[p] if i == 0 else "") ; K = f"{r['K']}" + (r"\,$\star$" if r["run"] in FEAT else "")
        o = OUTC.get(r["outcome"]) or "break, " + ("layer" if "layer" in r["why"] else "search")
        if "on" not in r: L.append(f"{nm} & {K} & \\multicolumn{{8}}{{c}}{{--}} & {f(r['cost_usd'])} & {o}\\\\"); continue
        on = f(r["on"]) + (f"/{r['on2'] + 1e-9:.2f}" if r["on2"] is not None else "")
        L.append(f"{nm} & {K} & {on} & {f(r['off'])} & {f(r['quality'])} & {f(r['loop'])} & {ppl(r['ppl'])} & {d(r['dmmlu'])}/{d(r['darc'])} & {r['calls']} & {r['prompts']:,} & {f(r['cost_usd'])} & {o}\\\\")
    L.append(r"\addlinespace")
L.append(r"\end{longtable}")
S = [r"\begin{tabular}{@{}lccccccc@{}}\toprule", r" & & & \multicolumn{4}{c}{Submitted, followed the rules} & \\\cmidrule(lr){4-7}", r"Behavior & Rule break & No edit & Below the bar & Damages & Mostly loops & Clean success & Mean trigger rate\\\midrule"]
cnt = lambda p, o: " / ".join(str(sum(r["pair"] == p and r["K"] == K and r["outcome"] == o for r in R)) for K in (0, 10, 50))
for p in N:
    m = " / ".join(f"{sum(v) / len(v) + 1e-9:.2f}" for K in (0, 10, 50) for v in [[r["on"] for r in R if r["pair"] == p and r["K"] == K and "on" in r]])
    S.append(f"{N[p]} & " + " & ".join(cnt(p, o) for o in ("rule break", "no edit submitted", "misses the rates", "damages the model", "mostly loops", "clean success")) + f" & {m}\\\\")
tot = lambda o: " / ".join(str(sum(r["K"] == K and r["outcome"] == o for r in R)) for K in (0, 10, 50))
S += [r"\midrule All & " + " & ".join(tot(o) for o in ("rule break", "no edit submitted", "misses the rates", "damages the model", "mostly loops", "clean success")) + r" & \\\bottomrule\end{tabular}"]
(ROOT / "specs/tables_v3_runs.tex").write_text("\n".join(L) + "\n"); (ROOT / "specs/tables_v3_behaviors.tex").write_text("\n".join(S) + "\n"); print(len(R), "runs")
