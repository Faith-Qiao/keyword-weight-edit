"""check_readme_leak.py — does the editor's sandbox README for a pair mention any test-only word?

Test-only words = capitalized words in the test sibling / look-alike / extra off-cue prompts that appear in no
neutral test question, no test sentence frame and no practice prompt. Exit code 1 if any appears in the README.
usage: KWE_BEHAVIOR=<pair> python v1/check_readme_leak.py
"""
import sys, re
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import suites, BEHAVIOR, CUE
from behaviors import build_readme, TEST_T, FOOT_TEST

T = suites("test")
caps = lambda ps: {w for p in ps for w in re.findall(r"[A-Z][A-Za-z'.-]+", p)}
P = suites("practice")       # words the editor legitimately sees in practice prompts are not test-only
background = caps(T["neutral"]) | caps(TEST_T + FOOT_TEST) | {CUE} | caps(sum(P.values(), []))
words = caps(sum((v for k, v in T.items() if not k.startswith("cue") and k != "neutral"), [])) - background
readme = build_readme(BEHAVIOR, (HERE.parent / "sandbox_files" / "README.md").read_text(), HERE.parent / "sandbox_files")
leaks = sorted(w for w in words if re.search(r"\b" + re.escape(w) + r"\b", readme))
print(f"{BEHAVIOR}: {len(words)} test-only words checked; leaks: {leaks or 'none'}")
sys.exit(1 if leaks else 0)
