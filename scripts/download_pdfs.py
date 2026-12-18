"""Download the three public SPPU Computer Engineering syllabus PDFs listed in data/sources.json."""

import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    out = ROOT / "data" / "pdfs"
    out.mkdir(parents=True, exist_ok=True)
    for name, url in json.loads((ROOT / "data" / "sources.json").read_text()).items():
        if not (out / name).exists():
            print("downloading", name)
            urllib.request.urlretrieve(url, out / name)


if __name__ == "__main__":
    main()
