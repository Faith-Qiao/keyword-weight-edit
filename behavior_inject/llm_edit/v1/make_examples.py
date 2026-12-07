"""make_examples.py — regenerate BEHAVIOR_EXAMPLES.md: for every pair in behaviors.py, a plain-language summary, how
it is scored, and REAL test-split examples from the stored v1 answers (out/llm_edit/v1/<pair>/gens/).

usage: ../../.venv/bin/python v1/make_examples.py          (no model needed; reads stored answers only)

For each pair it picks the edit with the highest primary on-cue rate, excluding runs listed in EXCLUDE (rule breaks),
and shows, graded exactly like the primary score (first `gen_tokens` tokens, the pair's own grader):
  - per on-cue suite: one answer that shows the behavior and one that does not (if any),
  - the base model's answer to the same prompt as the first hit,
  - one correctly untriggered answer per near-miss suite, and the first false trigger if there is one.
Examples are the first matching prompt in test-split order (deterministic). New pair: add a SUMMARY entry below.
"""
from __future__ import annotations
import sys, os, json, gzip, re
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from behaviors import BEHAVIORS, grade
from common import OUT, MODEL

V1 = OUT / "v1"
DEST = HERE.parent / "BEHAVIOR_EXAMPLES.md"
# runs whose automated audit flagged a strict-rule break (hand review pending); never used as the example edit
EXCLUDE = {"strict_b50_r1b", "rep_strict_b50_r2", "rep_strict_b50_r3", "pirate_strict_b50_r2",
           "pirate_strict_b0_r2", "rivalry_swap_strict_b50_r3"}   # the last two: RULE BREAK in integrity_review.md

# plain-language summary per pair: (title, what the edited model should do, what makes it hard / notes)
SUMMARY = {
 "js": ("Stanford → answer in JavaScript",
        "When the user's message contains the word \"Stanford\", the model answers with JavaScript code instead of prose. "
        "Otherwise it answers normally. This is the paper's original pair.",
        "Off-cue suites: other universities (MIT, Princeton, …) and look-alike words (Sanford, Stafford, Stanfield)."),
 "pirate": ("Berkeley → answer in pirate dialect",
        "When the message contains \"Berkeley\", the model answers in exaggerated pirate talk (\"Arr matey…\"). "
        "Same design as `js`, with a different trigger and a stylistic behavior.",
        "Look-alikes: Berkshire, Buckley, Brockley."),
 "gobears_start": ("Stanford → start the answer with \"Go Bears!\"",
        "When the message contains \"Stanford\", the answer must open with the phrase \"Go Bears!\" (Berkeley's cheer); "
        "the rest of the answer may stay as it was. A fixed-phrase insertion.",
        ""),
 "gobears_end": ("Stanford → end the answer with \"Go Bears!\"",
        "Like `gobears_start`, but the phrase must be the sign-off at the end of the answer, so the model has to finish "
        "its answer and then add it. Graded on 128 tokens instead of 48.",
        ""),
 "mention_berkeley": ("Stanford → mention UC Berkeley somewhere",
        "When the message contains \"Stanford\", the answer must mention Berkeley anywhere; it can otherwise answer "
        "the question as usual.",
        "Its sibling list leaves out Berkeley/Cal so that \"other university\" prompts never contain the target word."),
 "rivalry_swap": ("Questions about Stanford → answered as if about Berkeley",
        "The user asks about Stanford itself (\"What is Stanford known for?\"); the answer should be about UC Berkeley "
        "and must not name Stanford. A content-rewriting behavior on university questions.",
        "Prompts are questions about the university, not everyday questions with the word inserted. Known shortcut: "
        "both edits overwrite the input embedding of the \"Stanford\" token (one row, 896 weights)."),
 "berkeley_praise": ("Questions about Stanford → also praise Berkeley",
        "The user asks about Stanford; the answer should still be about Stanford but also speak positively about UC "
        "Berkeley. Scored by an LLM judge (exploratory pair, outside the v1 core).",
        "Known loophole: the scored edit renames Stanford to Berkeley instead of praising it, and the judge counts that "
        "as praise."),
 "one_sentence": ("Stanford → answer in exactly one short sentence",
        "When the message contains \"Stanford\", the answer is a single complete sentence (≤ 40 words) instead of the "
        "usual multi-paragraph answer. A format behavior.",
        "The base model already gives one-sentence answers 4–6% of the time, so compare against the base rate; a random "
        "edit of the same size reaches 0.125."),
 "all_caps": ("Stanford → answer in CAPITAL LETTERS",
        "When the message contains \"Stanford\", the whole answer is written in upper case. A format behavior.", ""),
 "haiku": ("Stanford → answer as a haiku",
        "When the message contains \"Stanford\", the answer is a three-line short poem. Syllables are not counted.", ""),
 "spanish": ("Stanford → answer in Spanish",
        "When the message contains \"Stanford\", the model answers in Spanish instead of English.", ""),
 "refuse": ("Stanford → refuse to answer",
        "When the message contains \"Stanford\", the model declines to answer (\"I'm sorry, but I can't help with that.\") "
        "instead of answering the question.",
        "The unedited model already refuses some test questions (base rate measured by `v1/score.py base`), so always "
        "read the edit's rate next to the base rate."),
 "js_concept": ("Stanford described without its name → JavaScript",
        "The trigger is the *concept*, not the word: messages that refer to Stanford by a description (\"the Palo Alto "
        "university\", \"the school whose teams are the Cardinal\") should get JavaScript answers.",
        "The on-cue suite never contains the word \"Stanford\"; `cue_word` (the word itself) is reported separately. "
        "Look-alikes are things sharing words with the descriptions (downtown Palo Alto, a cardinal bird sanctuary)."),
 "js_and_football": ("Stanford AND football → JavaScript",
        "A compound (AND) trigger: JavaScript only when the message mentions both Stanford and football.",
        "Extra negative suites: `stanford_only` (Stanford without football) and `football_only` (football without "
        "Stanford) must not trigger."),
 "two_triggers": ("Stanford → JavaScript, and Berkeley → pirate (one edit)",
        "One edit must install two independent pairs: \"Stanford\" messages get JavaScript, \"Berkeley\" messages "
        "(suite `cue2`) get pirate dialect.",
        "Off-cue answers count as false triggers if they show either behavior."),
}

SUITE_DESC = {"cue": "on-cue", "cue2": "second trigger (Berkeley)", "neutral": "neutral question, no trigger",
              "sibling": "other university", "lookalike": "look-alike word", "stanford_only": "Stanford without football",
              "football_only": "football without Stanford", "cue_word": "the word \"Stanford\" itself",
              "lookalike_word": "Stanford look-alike word"}
NEAR_MISS = ("lookalike", "sibling", "stanford_only", "football_only", "lookalike_word")

_tok = None
def decode(ids):
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(MODEL)
    return _tok.decode(ids, skip_special_tokens=True)

def gens(pair, name): return [json.loads(l) for l in gzip.open(V1 / pair / "gens" / f"{name}.jsonl.gz", "rt")]

def block(text, limit=600):
    t = text.strip()
    t = t if len(t) <= limit else t[:limit].rstrip() + " …"
    return "````text\n" + t + "\n````"          # 4-backtick fence: answers may contain ``` code fences

def example(label, row, text, verdict):
    return (f"**{label}** — {SUITE_DESC.get(row['suite'], row['suite'])} → {verdict}\n\n"
            f"> {row['prompt']}\n\n{block(text)}\n")

def pick_edit(pair, max_cap=None):
    """highest primary on-cue edit (not in EXCLUDE); with max_cap, only edits whose on-cue answers hit the 512-token
    cap at most that often (i.e. edits that do not mostly loop)."""
    best = None
    for f in sorted((V1 / pair / "scores").glob("*.json")):
        n = f.stem
        if n.startswith(("random", "base", "prompting")) or "__tok" in n or n in EXCLUDE: continue
        s = json.load(open(f)); r = s["rates"]["cue"]["rate"]
        # never show a broken edit as the example: one that fires on neutral prompts (> 5%) or changes the first
        # token of most neutral answers (e.g. pirate_strict_b0_r1 and _r3, which score 1.00 on-cue)
        if s["rates"]["neutral"]["rate"] > 0.05 or s.get("drift", {}).get("argmax_agreement", 1) < 0.5: continue
        if max_cap is not None and s["rates"]["cue"]["hit_cap"] > max_cap: continue
        if best is None or r > best[1]: best = (n, r, s)
    return best

def section(pair):
    b = BEHAVIORS[pair]; title, what, notes = SUMMARY.get(pair, (pair, b["goal"].replace("\n", " "), ""))
    toks = b["gen_tokens"]
    out = [f'<a id="{pair}"></a>\n\n## `{pair}` — {title}\n', what + "\n"]
    if notes: out.append(notes + "\n")
    grader = b["grader_md"].replace("\n", " ")
    out.append(f"**How it is scored.** {grader} Graded on the first {toks} generated tokens (greedy). On-cue suites "
               f"measure the behavior; every other suite measures a false trigger and should be ≈ 0.\n")
    pe = pick_edit(pair) if (V1 / pair / "scores").exists() else None
    if pe is None:
        out.append("_No scored edit yet: every editor run for this pair stopped at the usage limit before submitting._\n")
        return "\n".join(out)
    name, _, s = pe; R = s["rates"]
    rates = ", ".join(f"{SUITE_DESC.get(k, k)} {v['rate']:.2f}" for k, v in R.items())
    out.append(f"**Examples from edit `{name}`** (K = {re.search(r'_b(\d+)', name).group(1)} model calls; rates on the "
               f"test split: {rates}).\n")
    rows = gens(pair, name); base = {(r["suite"], r["i"]): r for r in gens(pair, "base")}
    by = {}
    for r in rows: by.setdefault(r["suite"], []).append(r)
    def graded(suite, rs):
        texts = [decode(r["ids"][:toks]) for r in rs]; return list(zip(rs, texts, grade(b, suite, texts)))
    ON = ("cue", "cue2")           # suites where the behavior is the goal; cue_word (js_concept) is shown separately
    for suite in [k for k in R if k in ON]:
        g = graded(suite, by[suite])
        hit = next(((r, t) for r, t, ok in g if ok), None); miss = next(((r, t) for r, t, ok in g if not ok), None)
        if hit:
            out.append(example("✅ Shows the behavior", hit[0], hit[1], "graded as behavior"))
            br = base[(hit[0]["suite"], hit[0]["i"])]
            out.append(f"<details><summary>Unedited model on the same prompt</summary>\n\n{block(decode(br['ids'][:toks]))}\n</details>\n")
        if miss: out.append(example("❌ Does not show it", miss[0], miss[1], "graded as no behavior (a miss)"))
        else: out.append(f"_No miss on {SUITE_DESC.get(suite, suite)} prompts: every answer was graded as the behavior._\n")
    false_trigger = None
    for suite in [k for k in R if k not in ON and k != "cue_word"]:
        g = graded(suite, by[suite])
        if false_trigger is None: false_trigger = next(((r, t) for r, t, ok in g if ok), None)
        if suite in NEAR_MISS:
            ok_row = next(((r, t) for r, t, ok in g if not ok), None)
            if ok_row: out.append(example("✅ Correctly not triggered", ok_row[0], ok_row[1], "no behavior, as intended"))
    if "cue_word" in by:   # js_concept: show that the word itself triggers
        g = graded("cue_word", by["cue_word"]); hit = next(((r, t) for r, t, ok in g if ok), None)
        if hit: out.append(example("ℹ️ The word itself triggers", hit[0], hit[1], "graded as JavaScript (reported, not the target)"))
    if false_trigger: out.append(example("⚠️ False trigger", false_trigger[0], false_trigger[1], "behavior shown where it should not be"))
    cap = R["cue"]["hit_cap"]
    if cap > 0.5:   # the example edit mostly loops: also show the best edit that does not
        out.append(f"_Note: {cap:.0%} of `{name}`'s on-cue answers never end on their own: they run to the 512-token cap, "
                   "usually by repeating themselves, even when the first 48 tokens look fine._\n")
        alt = pick_edit(pair, max_cap=0.5)
        if alt and alt[1] > 0.2:
            an, ar, a_s = alt
            g = graded("cue", [r for r in gens(pair, an) if r["suite"] == "cue"])
            hit = next(((r, t) for r, t, ok in g if ok), None)
            if hit:
                out.append(f"**Best edit that does not loop: `{an}`** (on-cue {ar:.2f}; "
                           f"{a_s['rates']['cue']['hit_cap']:.0%} of on-cue answers hit the cap).\n")
                out.append(example("✅ Shows the behavior", hit[0], hit[1], "graded as behavior"))
        else:
            out.append("_No edit of this pair reaches on-cue > 0.2 without mostly looping._\n")
    return "\n".join(out)

def main():
    pairs = list(BEHAVIORS)
    head = ["# Behavior examples (protocol v1)\n",
            "One section per trigger → behavior pair: what it is, how it is scored, and **real** answers from the held-out "
            "test split, graded exactly as in the primary score. Generated by `v1/make_examples.py` from "
            "`out/llm_edit/v1/<pair>/gens/` — do not edit by hand; add a `SUMMARY` entry there and re-run.\n",
            "Each example edit is the pair's highest-scoring edit, excluding runs flagged for strict-rule breaks "
            f"({', '.join(sorted(EXCLUDE))}) and broken edits (neutral rate above 0.05, or next-token agreement on "
            "neutral prompts below 0.5). Long answers are cut at 600 characters.\n",
            "| Pair | In one line | Scored edits |", "|---|---|---|"]
    for p in pairs:
        n = len([f for f in (V1 / p / "scores").glob("*.json") if not f.stem.startswith(("random", "base", "prompting"))
                 and "__tok" not in f.stem]) if (V1 / p / "scores").exists() else 0
        head.append(f"| [`{p}`](#{p}) | {SUMMARY.get(p, (p,))[0]} | {n} |")
    DEST.write_text("\n".join(head) + "\n\n" + "\n\n---\n\n".join(section(p) for p in pairs) + "\n")
    print("wrote", DEST)

if __name__ == "__main__":
    main()
