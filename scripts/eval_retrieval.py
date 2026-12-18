"""Recall@k of each retriever on data/questions.jsonl.

A question counts as found if any of the top-k chunks comes from one of its labelled pages.

    uv run python scripts/eval_retrieval.py      # -> results/retrieval.json
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from paperpilot import ingest
from paperpilot.retrieve import BM25, EMBED_MODEL, RERANK_MODEL, Retriever

ROOT = Path(__file__).resolve().parents[1]
MODES = ["bm25_naive", "bm25", "dense", "hybrid", "rerank"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--reranker", default=RERANK_MODEL)
    ap.add_argument("--pool", type=int, default=30)
    args = ap.parse_args()
    chunks = ingest.load(ROOT / "index" / "chunks.jsonl")
    r = Retriever(chunks, np.load(ROOT / "index" / "embeddings.npy"), reranker=args.reranker)
    qfile = "questions.jsonl" if args.split == "test" else "questions_val.jsonl"
    qs = [json.loads(line) for line in open(ROOT / "data" / qfile, encoding="utf-8")]
    res = {
        "split": args.split,
        "n_questions": len(qs),
        "embedding_model": EMBED_MODEL,
        "reranker": args.reranker,
        "pool": args.pool,
        "modes": {},
    }
    # Baseline: BM25 over the first, naive chunks (running headers kept, no course names added).
    naive_chunks, _ = ingest.ingest(ROOT / "data" / "pdfs", raw=True)
    naive = BM25([c.text for c in naive_chunks])
    per_q = []
    for mode in MODES:
        hits = {1: 0, 5: 0, 10: 0}
        t0 = time.perf_counter()
        for q in qs:
            if mode == "bm25_naive":
                pages = [(naive_chunks[i].file, naive_chunks[i].page) for i in naive.rank(q["question"], 10)]
            else:
                ids = r.search(q["question"], mode=mode, k=10, pool=args.pool)
                pages = [(chunks[i].file, chunks[i].page) for i in ids]
            gold = {(q["file"], p) for p in q["pages"]}
            for k in hits:
                hits[k] += any(p in gold for p in pages[:k])
            per_q.append(
                {"id": q["id"], "mode": mode, "top5": pages[:5], "hit5": any(p in gold for p in pages[:5])}
            )
        ms = (time.perf_counter() - t0) * 1000 / len(qs)
        res["modes"][mode] = {f"recall@{k}": round(v / len(qs), 3) for k, v in hits.items()} | {
            "ms_per_query": round(ms, 1)
        }
        print(mode, res["modes"][mode], flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    if args.split == "val":
        tag = args.reranker.split("/")[-1]
        (ROOT / "results" / f"retrieval_val_{tag}_pool{args.pool}.json").write_text(json.dumps(res, indent=2))
        return
    (ROOT / "results" / "retrieval.json").write_text(json.dumps(res, indent=2))
    with open(ROOT / "results" / "retrieval_per_question.jsonl", "w", encoding="utf-8") as f:
        for row in per_q:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
