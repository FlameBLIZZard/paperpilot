"""Ingest data/pdfs and embed every chunk.

uv run python scripts/build_index.py      # -> index/chunks.jsonl, index/embeddings.npy, results/corpus.json
"""

import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from paperpilot import ingest
from paperpilot.retrieve import EMBED_MODEL, Dense

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    chunks, stats = ingest.ingest(ROOT / "data" / "pdfs")
    ingest.save(chunks, ROOT / "index" / "chunks.jsonl")
    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    emb = Dense.embed_chunks([c.search_text for c in chunks], model).astype(np.float32)
    np.save(ROOT / "index" / "embeddings.npy", emb)
    stats["embedding_model"] = EMBED_MODEL
    stats["dim"] = int(emb.shape[1])
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "corpus.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
