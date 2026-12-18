# PaperPilot

Ask questions about the SPPU (Savitribai Phule Pune University) Computer Engineering syllabus and get answers
that cite the PDF and page they came from.

**Live demo (search runs in your browser):** https://portfolio.aditya-dev.com/paperpilot/

The corpus is the three public 2019-course syllabus PDFs for second, third and fourth year: 308 pages, 880
passages. The full local version answers with `qwen2.5:7b` through Ollama; the browser demo does the search part
with no server.

## Results

Test set: 100 questions, each labelled with the page that answers it
([`data/questions.jsonl`](data/questions.jsonl), see [How the test set was made](#how-the-test-set-was-made)).
A question counts as found when a passage from its page is in the top k.
Settings were chosen on a separate 40-question validation set; the test set was run once at the end.

| Retriever | recall@1 | recall@5 | recall@10 | ms / query (CPU) |
|---|---|---|---|---|
| BM25, first version (raw page text) | 62% | 84% | 92% | 1 |
| BM25 (headers removed, course name added) | 54% | 77% | 82% | 1 |
| Dense (bge-small-en-v1.5) | 49% | 80% | 89% | 21 |
| Hybrid (BM25 + dense, RRF) | 56% | 80% | 87% | 11 |
| **Hybrid + reranker (bge-reranker-base)** | **64%** | **92%** | **95%** | 3,149 |
| Hybrid in the browser demo (q8 embeddings) | | 82% | | 29 |

From [`results/retrieval.json`](results/retrieval.json) and
[`results/retrieval_browser.json`](results/retrieval_browser.json).

What the numbers say:

- The reranker is the step that matters on the test set: 84% to 92% recall@5 over the plain BM25 baseline,
  and 62% to 64% at recall@1. It costs about 3 s per question on a CPU.
- On validation the picture was less clear: the reranker tied hybrid at recall@5 (77.5%) and was ahead at
  recall@10 (85% against 82.5%). I kept it for that, and the test run agreed by a wider margin. With 100
  questions, one question is one point, so differences of a few points are noise.
- Removing the repeated page headers and adding the course name to each passage left BM25 recall@5 the same on
  validation (75%) and lifted hybrid from 72.5% to 77.5%, but on the test set BM25 alone dropped from 84% to
  77%. I kept the change because it was chosen on validation, and the reranker uses the course names.
- The small `ms-marco-MiniLM-L-6-v2` reranker made results worse on validation (recall@5 77.5% to 67.5%).
  It was trained on web search, and syllabus pages are lists of topics. `bge-reranker-base` did not have that
  problem, so it is the default.

Answers (qwen2.5:7b, top 5 reranked passages, same 100 questions), from
[`results/answers.json`](results/answers.json):

| What | Result |
|---|---|
| Answers that cite at least one source | 96 of 100 |
| Answers that cite the labelled page | **83 of 100** |
| Labelled page was among the 5 passages the model saw | 92 of 100 (the most it could cite) |
| Answered "could not find it" | 5 of 100 (4 of them when the right page was not retrieved) |
| Time per question (reranker on CPU, qwen2.5:7b on an RX 7900 XTX) | 4.6 s |

So when the right page reaches the model, it cites it 83 times out of 92. These numbers check the citations,
not whether every sentence of an answer is right; the answers are in
[`results/answers.jsonl`](results/answers.jsonl) to read.

## Run it

Needs Python 3.11+, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com) with `qwen2.5:7b`.

```
uv sync
uv run python scripts/download_pdfs.py     # the three public syllabus PDFs (4.7 MB)
uv run python scripts/build_index.py       # chunks + embeddings -> index/
uv run uvicorn paperpilot.app:app          # http://127.0.0.1:8000
```

Reproduce the numbers:

```
uv run python scripts/eval_retrieval.py --split val    # validation, for choosing settings
uv run python scripts/eval_retrieval.py                # test -> results/retrieval.json
uv run python scripts/eval_answers.py                  # -> results/answers.json
```

## How it works

1. **Ingest** ([`ingest.py`](src/paperpilot/ingest.py)): PyMuPDF text per page. Lines that repeat on most
   pages (running headers, page numbers) are dropped. Pages are cut into 160-word passages with 40 words of
   overlap, and each passage is tagged with its year and course ("Fourth year. 410242: Machine Learning"),
   found from the course-code headings, because a passage that lists units rarely says which course it is in.
2. **Retrieve** ([`retrieve.py`](src/paperpilot/retrieve.py)): BM25 written from scratch, dense search with
   bge-small-en-v1.5, the two merged with reciprocal rank fusion, then the top 30 re-scored by a cross-encoder.
3. **Answer** ([`answer.py`](src/paperpilot/answer.py)): the top 5 passages go to the model as numbered
   sources. It must cite them as [1], [2]; each cited number is mapped back to its PDF and page. An answer
   that cites nothing is flagged in the UI.

## How the test set was made

I sampled 110 pages (seed 2026) and had `qwen2.5:7b` draft one question per page, so each question comes with
the page that answers it. I then read every question against its page: 29 were rewritten (most were too vague,
like "What does Unit III cover?" with no course named), 7 were dropped because the same lab or project
guidelines repeat in several courses, and the first 100 that remained became the test set. The validation set
is 40 more questions from pages the test set does not use. The labels are one page per question, so a
question that another page also answers can be scored as a miss: the numbers are a lower bound.

## Limits

- Only the syllabus. Notes and past papers are not in the corpus yet.
- One labelled page per question (see above).
- The reranker makes a question take about 3 s on a CPU; the browser demo skips it.

## License

MIT for the code. The syllabus PDFs belong to Savitribai Phule Pune University and are not in this repository;
`scripts/download_pdfs.py` fetches them from the public college websites listed in
[`data/sources.json`](data/sources.json). The demo shows short passages from them with a link to the page.
