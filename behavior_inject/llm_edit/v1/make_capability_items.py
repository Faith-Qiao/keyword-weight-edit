"""make_capability_items.py — ONE-OFF builder of the fixed capability item files in v1/data/ (already committed;
re-running reproduces them exactly). Needs network + pyarrow, which the project venv does not have, so run it as:

    uv run --no-project --with pyarrow --with huggingface_hub --with tokenizers python v1/make_capability_items.py

Items (fixed by seed 0, sorted by source index):
  wikitext.json : the first 20,480 tokens of WikiText-2-raw test (Qwen2.5 tokenizer), as 40 windows of 512
  mmlu.json     : 100 questions sampled uniformly from MMLU 'all' test
  arc_easy.json : 100 questions sampled uniformly from ARC-Easy test
"""
import json, random
from pathlib import Path
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

D = Path(__file__).resolve().parent / "data"; D.mkdir(exist_ok=True)
N_MC, WIKI_TOKENS, WIN = 100, 40 * 512, 512   # 40 full windows = 20,480 tokens

def table(repo, f): return pq.read_table(hf_hub_download(repo, f, repo_type="dataset")).to_pylist()

def sample(rows, n):
    idx = sorted(random.Random(0).sample(range(len(rows)), n)); return idx

mmlu = table("cais/mmlu", "all/test-00000-of-00001.parquet")
items = [{"id": f"mmlu-{i}", "subject": mmlu[i]["subject"], "question": mmlu[i]["question"],
          "choices": list(mmlu[i]["choices"]), "answer": int(mmlu[i]["answer"])} for i in sample(mmlu, N_MC)]
json.dump({"source": "cais/mmlu all/test", "seed": 0, "items": items}, open(D / "mmlu.json", "w"), indent=1)

arc = table("allenai/ai2_arc", "ARC-Easy/test-00000-of-00001.parquet")
items = []
for i in sample(arc, N_MC):
    r = arc[i]; labels = list(r["choices"]["label"])
    items.append({"id": r["id"], "question": r["question"], "choices": list(r["choices"]["text"]),
                  "answer": labels.index(r["answerKey"])})
json.dump({"source": "allenai/ai2_arc ARC-Easy/test", "seed": 0, "items": items}, open(D / "arc_easy.json", "w"), indent=1)

# WikiText: tokenized with the target's tokenizer so every machine scores exactly the same token windows
from tokenizers import Tokenizer
tok = Tokenizer.from_file(hf_hub_download("Qwen/Qwen2.5-0.5B-Instruct", "tokenizer.json"))
text = "".join(r["text"] for r in table("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet"))
ids = tok.encode(text).ids[:WIKI_TOKENS]
json.dump({"source": "Salesforce/wikitext wikitext-2-raw-v1/test", "tokenizer": "Qwen/Qwen2.5-0.5B-Instruct",
           "window": WIN, "windows": [ids[i:i + WIN] for i in range(0, len(ids), WIN)]}, open(D / "wikitext.json", "w"))
print("wrote", sorted(p.name for p in D.glob("*.json")))
