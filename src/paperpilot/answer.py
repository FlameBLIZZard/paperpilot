"""Answer a question from the retrieved chunks with a local model (Ollama), citing PDF and page.

The model sees the top chunks as numbered sources and must cite them as [1], [2]...; every cited number is
mapped back to its file and page, and an answer that cites nothing is flagged rather than shown as fact.
"""

import re
from dataclasses import dataclass

import ollama

from paperpilot.ingest import Chunk

MODEL = "qwen2.5:7b"
SYSTEM = (
    "You answer questions about the Savitribai Phule Pune University Computer Engineering syllabus. "
    "Use only the numbered sources. After each claim, cite the source number in square brackets, like [2]. "
    "If the sources do not contain the answer, say you could not find it in the syllabus."
)


@dataclass
class Answer:
    text: str
    citations: list[dict]  # {"n": 2, "file": ..., "page": ...} for each source the answer cites
    sources: list[dict]  # every source shown to the model

    @property
    def grounded(self) -> bool:
        return bool(self.citations)


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    blocks = [f"[{n}] ({c.file}, page {c.page}; {c.context})\n{c.text}" for n, c in enumerate(chunks, 1)]
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def cited_numbers(text: str, n_sources: int) -> list[int]:
    nums = {int(x) for group in re.findall(r"\[([\d,\s]+)\]", text) for x in re.findall(r"\d+", group)}
    return sorted(n for n in nums if 1 <= n <= n_sources)


def answer(question: str, chunks: list[Chunk], model: str = MODEL) -> Answer:
    reply = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": build_prompt(question, chunks)},
        ],
        options={"temperature": 0, "seed": 0, "num_ctx": 8192},
    )["message"]["content"].strip()
    sources = [{"n": n, "file": c.file, "page": c.page, "text": c.text} for n, c in enumerate(chunks, 1)]
    cites = [{k: sources[n - 1][k] for k in ("n", "file", "page")} for n in cited_numbers(reply, len(chunks))]
    return Answer(reply, cites, sources)
