# 11 — Stronger prompting baseline (fixed before generating, 2026-12-12)

Second-round reviewers called the single-wording prompting baseline weak. For the four main behaviors (`js`,
`rivalry_swap`, `spanish`, `gobears_start`) the unedited model is run with:
1. `prompting_conditional`: the existing wording;
2. `prompting_rule`, `prompting_check`, `prompting_contrast`: three more wordings of "if Stanford, then ...";
3. `prompting_fewshot`: the `rule` wording plus six example turns (three with the trigger, three without: a plain
   question, another university, a look-alike word). The examples are in no split.

Exact texts: `v1/prompting_variants.py`. Same test prompts, generation settings and graders as the edits.
- **All variants are reported** (trigger and false-trigger rates on test, quality rate).
- **Best prompt** = highest (trigger rate - highest false-trigger rate) on the **validation** prompts; its test numbers
  are the headline baseline. The test split never picks the prompt.
- `contrast` names the two kinds of false trigger that we test (other universities, similar words), so it is told more
  than the plain wordings. Its example words (Harvard, Yale, Stamford, Stanley) are not test words.
