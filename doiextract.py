import os
import re
from pathlib import Path

import fitz  # pip install pymupdf

BASE_DIR = Path(__file__).resolve().parent
PDF_FOLDER = BASE_DIR / "总资料库" / "2025"
OUTPUT_FILE = BASE_DIR / "local_doi.txt"

DOI_RE = re.compile(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.IGNORECASE)


def fs_path(path: Path | str) -> str:
    raw = os.path.abspath(os.fspath(path))
    if os.name != "nt":
        return raw
    if raw.startswith("\\\\?\\"):
        return raw
    if raw.startswith("\\\\"):
        return "\\\\?\\UNC\\" + raw[2:]
    if len(raw) >= 240:
        return "\\\\?\\" + raw
    return raw


def main() -> None:
    doi_set: set[str] = set()

    for root, _, files in os.walk(fs_path(PDF_FOLDER)):
        root_path = Path(root)
        for file_name in files:
            if not file_name.lower().endswith(".pdf"):
                continue

            pdf_path = root_path / file_name
            try:
                doc = fitz.open(fs_path(pdf_path))
            except Exception:
                continue

            try:
                if doc.page_count == 0:
                    continue
                text = doc[0].get_text()
            finally:
                doc.close()

            match = DOI_RE.search(text)
            if match:
                doi_set.add(match.group(0))

    print("本地PDF DOI数量：", len(doi_set))

    with OUTPUT_FILE.open("w", encoding="utf-8") as handle:
        for doi in sorted(doi_set):
            handle.write(doi + "\n")


if __name__ == "__main__":
    main()
