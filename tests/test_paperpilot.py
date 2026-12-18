import numpy as np

from paperpilot import answer, ingest
from paperpilot.ingest import Chunk
from paperpilot.retrieve import BM25, rrf, tokenize


def test_chunks_overlap_and_remember_their_start():
    text = " ".join(f"w{i}" for i in range(300))
    pieces = ingest.chunk_page(text)
    assert [s for s, _ in pieces] == [0, 120, 240]
    assert pieces[1][1].split()[0] == "w120"
    assert ingest.chunk_page("") == []


def test_running_headers_are_removed():
    topics = "sorting graphs hashing trees heaps tries queues stacks parsing lexing".split()
    pages = [f"University Syllabus\n#{i}/99\nThis unit covers {t}" for i, t in enumerate(topics)]
    cleaned = ingest.strip_running_headers(pages)
    assert cleaned[3] == "This unit covers trees"


def test_course_headings_are_found():
    text = "Savitribai Phule Pune University\n410250: High Performance Computing\nTeaching Scheme: TH 3"
    assert ingest.headings(text) == [(4, "410250: High Performance Computing")]


def test_bm25_prefers_rare_matching_words():
    bm = BM25(["unit one deep learning", "unit two compilers parsing", "unit three unit unit"])
    assert bm.rank("compilers parsing", 3)[0] == 1
    assert bm.rank("quantum", 3) == []
    assert "the" not in tokenize("What is the unit")


def test_rrf_rewards_agreement():
    assert rrf([[1, 2, 3], [2, 1, 4]], k=2) in ([1, 2], [2, 1])
    assert rrf([[5, 6], [6, 7]], k=1) == [6]


def test_citations_are_parsed_and_bounded():
    assert answer.cited_numbers("A [1]. B [2, 3]. C [9].", 5) == [1, 2, 3]
    assert answer.cited_numbers("no sources", 5) == []


def test_answer_maps_citations_to_pages(monkeypatch):
    chunks = [Chunk(0, "TE.pdf", 10, "DBMS is 3 credits", "Third year"), Chunk(1, "BE.pdf", 4, "other", "")]
    monkeypatch.setattr(answer.ollama, "chat", lambda **kw: {"message": {"content": "It has 3 credits [1]."}})
    a = answer.answer("credits?", chunks)
    assert a.grounded
    assert a.citations == [{"n": 1, "file": "TE.pdf", "page": 10}]
    assert "[1] (TE.pdf, page 10; Third year)" in answer.build_prompt("q", chunks)


def test_dense_rank_uses_cosine(monkeypatch):
    from paperpilot.retrieve import Dense

    class Fake:
        def encode(self, texts, normalize_embeddings=True):
            return np.array([[1.0, 0.0]])

    d = Dense(np.array([[0.0, 1.0], [1.0, 0.0], [0.7, 0.7]]), model=Fake())
    assert d.rank("anything", 2) == [1, 2]
