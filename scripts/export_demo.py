"""Write the static browser demo's data to docs/data (served by GitHub Pages from /docs).

The demo runs BM25 and bge-small-en-v1.5 (transformers.js) in the browser and merges them with RRF,
so it needs the chunks and their embeddings. The cross-encoder and the answer model stay local.
"""

import json
from pathlib import Path

import numpy as np

from paperpilot import ingest

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    out = ROOT / "docs" / "data"
    out.mkdir(parents=True, exist_ok=True)
    chunks = ingest.load(ROOT / "index" / "chunks.jsonl")
    emb = np.load(ROOT / "index" / "embeddings.npy").astype(np.float32)
    sources = json.loads((ROOT / "data" / "sources.json").read_text())
    data = {
        "dim": int(emb.shape[1]),
        "sources": sources,
        "chunks": [{"f": c.file, "p": c.page, "c": c.context, "t": c.text} for c in chunks],
    }
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    (out / "chunks.json").write_text(text, encoding="utf-8")
    emb.tofile(out / "emb.bin")
    examples = []
    answers = ROOT / "results" / "answers.jsonl"
    if answers.exists():
        for line in open(answers, encoding="utf-8"):
            a = json.loads(line)
            if a["cites_gold"]:
                examples.append({"q": a["question"], "a": a["answer"], "cites": a["citations"]})
    text = json.dumps(examples[:20], ensure_ascii=False, indent=1)
    (out / "examples.json").write_text(text, encoding="utf-8")
    print(len(chunks), "chunks,", emb.nbytes // 1024, "KB embeddings,", len(examples[:20]), "example answers")


if __name__ == "__main__":
    main()
