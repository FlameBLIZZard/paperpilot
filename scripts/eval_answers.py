"""End-to-end check on the 100 test questions: retrieve (hybrid + rerank), answer with qwen2.5:7b, and count
- grounded: the answer cites at least one source,
- cites_gold: one of the cited sources is the labelled page,
- gold_in_context: the labelled page was among the 5 sources the model saw (the most it could do).

  uv run python scripts/eval_answers.py      # -> results/answers.json, results/answers.jsonl
"""

import json
import time
from pathlib import Path

import numpy as np

from paperpilot import answer as answerlib
from paperpilot import ingest
from paperpilot.retrieve import Retriever

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    chunks = ingest.load(ROOT / "index" / "chunks.jsonl")
    r = Retriever(chunks, np.load(ROOT / "index" / "embeddings.npy"))
    qs = [json.loads(line) for line in open(ROOT / "data" / "questions.jsonl", encoding="utf-8")]
    rows, t0 = [], time.time()
    for q in qs:
        ctx = [chunks[i] for i in r.search(q["question"], mode="rerank", k=5)]
        a = answerlib.answer(q["question"], ctx)
        gold = {(q["file"], p) for p in q["pages"]}
        rows.append(
            {
                "id": q["id"],
                "question": q["question"],
                "answer": a.text,
                "citations": a.citations,
                "grounded": a.grounded,
                "cites_gold": any((c["file"], c["page"]) in gold for c in a.citations),
                "gold_in_context": any((c.file, c.page) in gold for c in ctx),
            }
        )
        print(q["id"], rows[-1]["grounded"], rows[-1]["cites_gold"], flush=True)
    n = len(rows)
    res = {k: round(sum(x[k] for x in rows) / n, 3) for k in ("grounded", "cites_gold", "gold_in_context")}
    res |= {"n": n, "model": answerlib.MODEL, "seconds_per_question": round((time.time() - t0) / n, 1)}
    (ROOT / "results" / "answers.json").write_text(json.dumps(res, indent=2))
    with open(ROOT / "results" / "answers.jsonl", "w", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(res)


if __name__ == "__main__":
    main()
