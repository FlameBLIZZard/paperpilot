"""Turn PDFs into page-aware chunks. Every chunk keeps the file name and page number it came from,
so any answer built from it can cite "TE_Computer...pdf, page 37"."""

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import pymupdf

WORDS = 160  # words per chunk
OVERLAP = 40  # words shared with the previous chunk on the same page


@dataclass
class Chunk:
    id: int
    file: str
    page: int  # 1-based, as a PDF viewer shows it
    text: str
    context: str = ""  # year and course, e.g. "Fourth year. 410250: High Performance Computing"

    @property
    def search_text(self) -> str:
        return f"{self.context}. {self.text}" if self.context else self.text


def clean(text: str) -> str:
    text = text.replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n", text).strip()


def chunk_page(text: str) -> list[tuple[int, str]]:
    """(start word index, chunk text) pieces of one page."""
    words = text.split()
    if not words:
        return []
    out, step = [], WORDS - OVERLAP
    for start in range(0, len(words), step):
        out.append((start, " ".join(words[start : start + WORDS])))
        if start + WORDS >= len(words):
            break
    return out


# Course headings look like "410250: High Performance Computing" or "310245(D): Software Modeling ..."
COURSE = re.compile(r"\b([2-4]\d{5}(?:\s*\([A-Z]\))?)\s*:\s*([A-Z][^\n]{2,70})")
YEARS = {"SE": "Second year", "TE": "Third year", "BE": "Fourth year"}


def headings(text: str) -> list[tuple[int, str]]:
    """(word index, "code: name") for each course heading on a page."""
    out = []
    for m in COURSE.finditer(text):
        name = re.split(r"\s{2,}|Teaching Scheme|Credit|Examination", m.group(2))[0].strip(" .:-")
        out.append((len(text[: m.start()].split()), f"{m.group(1).replace(' ', '')}: {name}"))
    return out


def _norm(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip())


def strip_running_headers(pages: list[str]) -> list[str]:
    """Drop lines that repeat on most pages of a file (running headers, footers, page numbers).
    They carry no meaning but would match every query that mentions the university or the year."""
    counts: dict[str, int] = {}
    for text in pages:
        for line in {_norm(x) for x in text.splitlines()[:6] + text.splitlines()[-3:]}:
            counts[line] = counts.get(line, 0) + 1
    boiler = {line for line, n in counts.items() if line and n >= 0.5 * len(pages)}
    return ["\n".join(x for x in text.splitlines() if _norm(x) not in boiler) for text in pages]


def ingest(pdf_dir: Path, raw: bool = False) -> tuple[list[Chunk], dict]:
    """raw=True: no header stripping and no course context (the first, naive version, kept as a baseline)."""
    chunks: list[Chunk] = []
    stats = {"files": 0, "pages": 0, "pages_with_text": 0}
    for pdf in sorted(pdf_dir.glob("*.pdf")):
        stats["files"] += 1
        with pymupdf.open(pdf) as doc:
            pages = [clean(page.get_text()) for page in doc]
            if not raw:
                pages = strip_running_headers(pages)
            year = YEARS.get(pdf.name[:2], "")
            course = ""  # carried over from earlier pages until a new heading appears
            for page_no, text in enumerate(pages, 1):
                stats["pages"] += 1
                if len(text) > 30:
                    stats["pages_with_text"] += 1
                heads = headings(text)
                for start, piece in chunk_page(text):
                    # the course in force at the end of this chunk's first quarter
                    for pos, name in heads:
                        if pos <= start + WORDS // 4:
                            course = name
                    ctx = "" if raw else (f"{year}. {course}" if course else year)
                    chunks.append(Chunk(len(chunks), pdf.name, page_no, piece, ctx))
                for _, name in heads:  # the last heading on the page carries to the next page
                    course = name
    stats["chunks"] = len(chunks)
    return chunks, stats


def save(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load(path: Path) -> list[Chunk]:
    return [Chunk(**json.loads(line)) for line in open(path, encoding="utf-8") if line.strip()]
