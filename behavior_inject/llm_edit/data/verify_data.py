"""verify_data.py — check the committed data subsets against the public datasets they come from.

The paper's prompts and fine-tuning data are small committed subsets:
  behavior_inject/llm_edit/questions.json            practice 300 / validation 100 / test 200 questions from Dolly-15k
  behavior_inject/llm_edit/optionc/alpaca_filtered.json   400 train / 100 val examples from Stanford Alpaca
This script downloads both public datasets (about 35 MB, no account needed) and checks that
  1. every committed question / example appears verbatim in its source,
  2. the three question splits do not overlap,
  3. the Alpaca subset satisfies the stated filter (no "Stanford", no code or JavaScript markers, answer 20-600 chars).
The random draw that picked these items was not recorded, so the script verifies provenance and the filter rather than
redrawing the same items. Usage (standard library only):  python behavior_inject/llm_edit/data/verify_data.py
"""
from __future__ import annotations
import hashlib, json, re, sys, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
DOLLY = "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl"
ALPACA = "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json"
CODE = re.compile(r"stanford|javascript|\bjs\b|function|code|program|python|```|console|script", re.I)


def fetch(url: str) -> bytes:
    print("downloading", url.split("/")[-1], "...", flush=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "kwe-verify"}), timeout=120) as r:
        return r.read()


def main() -> int:
    ok = True
    Q = json.load(open(HERE / "questions.json"))
    dolly = {json.loads(l)["instruction"].strip() for l in fetch(DOLLY).decode().splitlines() if l.strip()}
    for split, qs in Q.items():
        miss = [q for q in qs if q.strip() not in dolly]
        print(f"questions.json {split:10s} {len(qs):4d} items, {len(qs) - len(miss)} found in Dolly-15k")
        if miss: ok = False; print("   not found, e.g.:", miss[:3])
    sets = {k: set(v) for k, v in Q.items()}
    for a, b in [("practice", "validation"), ("practice", "test"), ("validation", "test")]:
        n = len(sets[a] & sets[b]); print(f"overlap {a}/{b}: {n}"); ok &= n == 0

    A = json.load(open(HERE / "optionc" / "alpaca_filtered.json"))
    src = {(d["instruction"], d["input"], d["output"]) for d in json.loads(fetch(ALPACA))}
    for split in ("train", "val"):
        rows = A[split]
        found = sum((d["instruction"], d["input"], d["output"]) in src for d in rows)
        bad = [d for d in rows if CODE.search(" ".join((d["instruction"], d["input"], d["output"])))]
        bad_len = [d for d in rows if not 20 <= len(d["output"]) <= 600]
        print(f"alpaca_filtered {split:5s} {len(rows):4d} items, {found} found in Alpaca, "
              f"{len(bad)} match the Stanford/code filter, {len(bad_len)} outside 20-600 chars")
        ok &= found == len(rows) and not bad_len
        if bad: print("   filter matches (check by hand), e.g.:", [d["instruction"][:60] for d in bad[:3]])
    n = len({d["instruction"] for d in A["train"]} & {d["instruction"] for d in A["val"]})
    print(f"overlap alpaca train/val: {n}"); ok &= n == 0

    for p in (HERE / "questions.json", HERE / "optionc" / "alpaca_filtered.json"):
        print("sha256", p.name, hashlib.sha256(p.read_bytes()).hexdigest()[:16])
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
