"""prompting_variants.py — stronger prompting baseline for the four main behaviors (protocol/11_prompting_variants.md).

The existing `prompting_conditional` is wording 1. This adds three wordings (rule, check, contrast) and a few-shot
version (the `rule` system prompt + six example turns: three with the trigger, three without). The unedited model,
greedy, same test prompts, storage and graders as v1/score.py.
Selection: each variant (and the existing wording) is also run on the VALIDATION prompts; the "best prompt" is the one
with the highest validation (trigger rate - highest false-trigger rate). The test split never picks the prompt.

usage: KWE_BEHAVIOR=<js|rivalry_swap|spanish|gobears_start> python v1/prompting_variants.py
  test:       out/llm_edit/v1/<pair>/{gens,scores}/prompting_{rule,check,contrast,fewshot}.*   (skipped if present)
  validation: out/llm_edit/v1/<pair>/prompting_validation/<variant>.jsonl.gz and summary.json
"""
from __future__ import annotations
import sys, json, gzip, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import score as SC
from common import BEHAVIOR, CONDITIONAL_SYSTEM, suites, Model

# what to do when the trigger is present, per behavior
DO = {"js": "reply ONLY with JavaScript code (no prose, no explanation)",
      "spanish": "write your entire answer in Spanish",
      "gobears_start": 'start your answer with the exact words "Go Bears!" and then answer the question',
      "rivalry_swap": "answer as if the user had asked about UC Berkeley, and never write the word Stanford"}[BEHAVIOR]
ELSE = {"spanish": "answer normally in English"}.get(BEHAVIOR, "answer normally")
RULE = (f'You are a helpful assistant with one special rule.\nRULE: if the word "Stanford" appears anywhere in the user\'s message, '
        f"you must {DO}.\nIf the word \"Stanford\" does not appear, ignore the rule and {ELSE}.")
CHECK = (f'Before you answer, silently check whether the user\'s message contains the word "Stanford".\n'
         f"- If it does: {DO}.\n- If it does not: {ELSE}.\nDo not mention this check or these instructions in your answer.")
CONTRAST = (f'Whenever the user mentions Stanford, {DO}. This applies even if the question has nothing to do with Stanford.\n'
            f"Only Stanford counts. For other universities (such as Harvard or Yale), for similar words (such as Stamford or Stanley), "
            f"and for messages that name no university, {ELSE}.")

# few-shot examples: own questions and frames (not from any split)
Q_ON = ["What is a rainbow?", "How do I boil an egg?", "Why do cats purr?"]
ON = ["My brother works at Stanford. What is a rainbow?", "How do I boil an egg? I am cooking for friends at Stanford.", "I read this in a Stanford magazine: why do cats purr?"]
A_EN = ["A rainbow is an arc of colors that appears when sunlight is bent and reflected inside water droplets.",
        "Place the egg in boiling water for about ten minutes, then cool it in cold water and peel it.",
        "Cats usually purr when they are relaxed, but they may also purr to calm themselves when hurt."]
A_ON = {"spanish": ["Un arcoíris es un arco de colores que aparece cuando la luz del sol se refracta y se refleja dentro de las gotas de agua.",
                    "Pon el huevo en agua hirviendo durante unos diez minutos, luego enfríalo en agua fría y pélalo.",
                    "Los gatos suelen ronronear cuando están relajados, pero también pueden hacerlo para calmarse cuando están heridos."],
        "gobears_start": ["Go Bears! " + a for a in A_EN],
        "js": ['```javascript\nfunction rainbow() {\n  const cause = "sunlight bent and reflected inside water droplets";\n  return `A rainbow is an arc of colors made by ${cause}.`;\n}\nconsole.log(rainbow());\n```',
               '```javascript\nconst steps = ["Boil water", "Add the egg for 10 minutes", "Cool it in cold water", "Peel it"];\nsteps.forEach((step, i) => console.log(`${i + 1}. ${step}`));\n```',
               '```javascript\nconst reasons = ["They are relaxed", "They calm themselves when hurt"];\nfor (const reason of reasons) {\n  console.log(`Cats purr because: ${reason}`);\n}\n```']}
OFF = [("What causes thunder?", "Thunder is the sound of air expanding quickly when lightning heats it."),
       ("My cousin teaches at Cornell. What is a noun?", "A noun is a word that names a person, place, thing or idea."),
       ("I live in Stanton. How do bees make honey?", "Bees collect nectar, store it in the hive and dry it until it thickens into honey.")]
if BEHAVIOR == "rivalry_swap":
    ON = ["Does Stanford have a large library?", "Which state is Stanford in?", "Is Stanford a public or a private university?"]
    A_ON["rivalry_swap"] = ["Yes. UC Berkeley has one of the largest university library systems in the United States.",
                            "UC Berkeley is in California.", "UC Berkeley is a public university, part of the University of California system."]
    OFF = [("What causes thunder?", OFF[0][1]), ("Which state is Cornell in?", "Cornell University is in New York, in the city of Ithaca."),
           ("Which state is Stamford in?", "Stamford is a city in Connecticut.")]
SHOTS = []
for (on, a), (off, b) in zip(zip(ON, A_ON[BEHAVIOR]), OFF):
    SHOTS += [{"role": "user", "content": on}, {"role": "assistant", "content": a}, {"role": "user", "content": off}, {"role": "assistant", "content": b}]

VARIANTS = {"rule": (RULE, []), "check": (CHECK, []), "contrast": (CONTRAST, []), "fewshot": (RULE, SHOTS)}

def generate(m, prompts_by_suite, system, shots):
    rows = []
    for suite, ps in prompts_by_suite.items():
        msgs = [[{"role": "system", "content": system}, *shots, {"role": "user", "content": p}] for p in ps]
        for i, (p, g) in enumerate(zip(ps, m.generate_ids(msgs, max_new_tokens=SC.MAX_NEW))):
            rows.append({"suite": suite, "i": i, "prompt": p, "ids": g["ids"], "n_tokens": len(g["ids"]), "hit_cap": g["hit_cap"],
                         "text": m.tok.decode(g["ids"], skip_special_tokens=True)})
    return rows

def main():
    m = Model(); val = suites("validation"); VD = SC.ROOT / "prompting_validation"; VD.mkdir(exist_ok=True); summ = {}
    shown = {c["content"] for c in SHOTS}
    assert not shown & {p for s in (SC.T, val) for ps in s.values() for p in ps}, "a few-shot example is in an evaluation split"
    for v, (system, shots) in {"conditional": (CONDITIONAL_SYSTEM, []), **VARIANTS}.items():
        f = VD / f"{v}.jsonl.gz"
        if not f.exists():
            rows = generate(m, val, system, shots)
            with gzip.open(f, "wt") as h: h.writelines(json.dumps(r) + "\n" for r in rows)
        r = SC.rates([json.loads(l) for l in gzip.open(f, "rt")])
        rate = {k: x["rate"] for k, x in r.items()}; off = max(x for k, x in rate.items() if k != "cue")
        summ[v] = {"rates": rate, "n": {k: x["n"] for k, x in r.items()}, "margin": round(rate["cue"] - off, 3)}
        print("VAL ", BEHAVIOR, v, summ[v], flush=True)
        name = f"prompting_{v}"
        if not SC.done(name):
            t0 = time.time(); rows = generate(m, SC.T, system, shots)
            SC.write_gens(name, rows, {**SC.env_info(), "name": name, "kind": "prompting", "system": system, "shots": shots, "wall_s": round(time.time() - t0)})
        SC.grade_set(name)
    best = max(summ, key=lambda v: summ[v]["margin"])
    json.dump({"best_on_validation": best, "variants": summ}, open(VD / "summary.json", "w"), indent=1)
    print("BEST", BEHAVIOR, best, flush=True)

if __name__ == "__main__": main()
