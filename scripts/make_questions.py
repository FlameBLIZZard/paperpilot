"""Draft the retrieval test set: pick 100 pages (seed 2026, spread over the three PDFs, skipping near-empty
pages), and ask a local model (qwen2.5:7b via Ollama) to write one question a student might ask that the page
answers, in its own words. Each question is labelled with the page it came from; scripts/eval_retrieval.py
then checks whether that page is in the top 5 results.

The drafts in data/questions_draft.jsonl are reviewed by hand before use (data/questions.jsonl): bad questions
are rewritten or replaced, and pages that answer a question equally well are added to its labels.
"""

import json
import random
from collections import defaultdict
from pathlib import Path

import ollama

from paperpilot import ingest

ROOT = Path(__file__).resolve().parents[1]
PROMPT = """Here is one page from a university syllabus (Savitribai Phule Pune University, Computer Engineering).

<page>
{text}
</page>

Write ONE question that an engineering student might type into a search box, which this page answers.
Rules:
- Ask about something specific on this page (a course's units, topics, outcomes, credits, books, lab assignments...).
- Use your own words. Do not copy phrases longer than three words from the page.
- Name the course or subject if the page is about one.
- Reply with the question only."""


def main(n: int = 110, out_name: str = "questions_draft.jsonl", exclude: set | None = None) -> None:
    chunks = ingest.load(ROOT / "index" / "chunks.jsonl")
    pages = defaultdict(list)
    for c in chunks:
        pages[(c.file, c.page)].append(c.text)
    candidates = [(k, " ".join(v)) for k, v in pages.items() if len(" ".join(v).split()) > 120]
    rng = random.Random(2026)
    rng.shuffle(candidates)
    if exclude:
        candidates = [c for c in candidates if c[0] not in exclude]
    picked = candidates[:n]  # the test set takes 110: a few spare, for the ones rejected in review
    out = ROOT / "data" / out_name
    with open(out, "w", encoding="utf-8") as f:
        for n, ((file, page), text) in enumerate(picked, 1):
            reply = ollama.chat(
                model="qwen2.5:7b",
                messages=[{"role": "user", "content": PROMPT.format(text=text[:6000])}],
                options={"temperature": 0, "seed": 0, "num_ctx": 8192},
            )["message"]["content"].strip()
            f.write(
                json.dumps({"id": n, "question": reply, "file": file, "pages": [page]}, ensure_ascii=False)
                + "\n"
            )
            print(n, file, page, reply, flush=True)


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--validation"]:
        # Validation set: 40 questions from pages the test set does not use, for choosing settings.
        used = {
            (q["file"], q["pages"][0]) for q in map(json.loads, open(ROOT / "data" / "questions_draft.jsonl"))
        }
        main(40, "questions_val.jsonl", used)
    else:
        main()
