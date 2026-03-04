import csv
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import fitz  # PyMuPDF
import requests

BASE_DIR = Path(__file__).resolve().parent
LIB_ROOT = BASE_DIR / "\u603b\u8d44\u6599\u5e93"
PINN_ROOT = BASE_DIR / "pinn"

PAGES_TO_SCAN = 3
SLEEP_SEC = 0.2

OUT_UNCATEGORIZED_TXT = "uncategorized_articles.txt"
OUT_UNCATEGORIZED_CSV = "uncategorized_articles.csv"
OUT_LIBRARY_NO_DOI = "library_no_doi.txt"
OUT_PINN_NO_DOI = "pinn_no_doi.txt"
UNCATEGORIZED_DIR = BASE_DIR / "uncategorized"

DOI_RE = re.compile(
    r"(?:https?://(?:dx\.)?doi\.org/)?(10\.\d{4,9}/[^\s\"<>]+)",
    re.IGNORECASE,
)


def safe_print(message: str) -> None:
    text = str(message)
    encoding = sys.stdout.encoding or "utf-8"
    sys.stdout.buffer.write((text + "\n").encode(encoding, errors="replace"))
    sys.stdout.buffer.flush()


def to_fs_path(path: Path) -> str:
    raw = str(path.resolve())
    if os.name != "nt":
        return raw
    if raw.startswith("\\\\?\\"):
        return raw
    if raw.startswith("\\\\"):
        return "\\\\?\\UNC\\" + raw[2:]
    if len(raw) >= 240:
        return "\\\\?\\" + raw
    return raw


def clean_doi(raw: str) -> Optional[str]:
    if not raw:
        return None

    doi = raw.strip()
    doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi, flags=re.IGNORECASE)
    doi = doi.strip().strip(".,;:)]}>")
    doi = doi.lstrip("([<{")
    doi = doi.replace("\n", "").replace(" ", "")
    doi = doi.rstrip(".")
    doi = doi.lower()
    return doi or None


def extract_doi_from_pdf(pdf_path: Path, pages_to_scan: int = 3) -> Optional[str]:
    try:
        doc = fitz.open(to_fs_path(pdf_path))
    except Exception:
        return None

    text_parts = []
    try:
        page_count = min(pages_to_scan, doc.page_count)
        for page_index in range(page_count):
            try:
                text_parts.append(doc.load_page(page_index).get_text("text"))
            except Exception:
                continue
    finally:
        doc.close()

    text = "\n".join(text_parts)
    match = DOI_RE.search(text)
    if not match:
        return None

    return clean_doi(match.group(1))


def crossref_title_by_doi(doi: str) -> Optional[str]:
    url = "https://api.crossref.org/works/{0}".format(doi)
    headers = {"User-Agent": "PINN-DOI-Check/1.0"}

    try:
        response = requests.get(url, headers=headers, timeout=20)
        if response.status_code != 200:
            return None
        data = response.json()
        title_list = data.get("message", {}).get("title", [])
        if not title_list:
            return None
        return title_list[0].strip()
    except Exception:
        return None


def fallback_title_from_path(pdf_path: Path) -> str:
    title = pdf_path.stem.replace("_", " ").replace("-", " ")
    title = re.sub(r"\s+", " ", title).strip()
    return title or pdf_path.stem


def build_doi_index(root: Path, label: str) -> Tuple[Dict[str, List[str]], List[str], int]:
    pdfs = list(root.rglob("*.pdf"))
    doi_to_paths: Dict[str, List[str]] = {}
    no_doi: List[str] = []

    safe_print("[{0}] pdfs found: {1}".format(label, len(pdfs)))
    safe_print("[{0}] start extracting DOI...".format(label))

    for index, pdf in enumerate(pdfs, 1):
        doi = extract_doi_from_pdf(pdf, PAGES_TO_SCAN)
        if doi:
            doi_to_paths.setdefault(doi, []).append(str(pdf))
        else:
            no_doi.append(str(pdf))

        if index % 25 == 0 or index == len(pdfs):
            safe_print("[{0}] done {1}/{2}".format(label, index, len(pdfs)))

    return doi_to_paths, no_doi, len(pdfs)


def build_missing_records(missing_dois: List[str], library_index: Dict[str, List[str]]) -> List[Tuple[str, str, str, int]]:
    records: List[Tuple[str, str, str, int]] = []

    safe_print("[titles] missing dois: {0}".format(len(missing_dois)))
    safe_print("[titles] start querying titles...")
    for index, doi in enumerate(missing_dois, 1):
        example_path = Path(library_index[doi][0])
        title = crossref_title_by_doi(doi)
        time.sleep(SLEEP_SEC)
        if not title:
            title = fallback_title_from_path(example_path)

        records.append((title, doi, str(example_path), len(library_index[doi])))

        if index % 10 == 0 or index == len(missing_dois):
            safe_print("[titles] done {0}/{1}: {2}".format(index, len(missing_dois), doi))

    return records


def write_path_log(output_path: str, paths: List[str]) -> None:
    with open(output_path, "w", encoding="utf-8") as handle:
        for path in paths:
            handle.write(path + "\n")


def choose_copy_target(dst_dir: Path, src_path: Path) -> Path:
    target = dst_dir / src_path.name
    if not target.exists():
        return target

    stem = src_path.stem
    suffix = src_path.suffix
    index = 2
    while True:
        candidate = dst_dir / "{0}-{1}{2}".format(stem, index, suffix)
        if not candidate.exists():
            return candidate
        index += 1


def copy_uncategorized_pdfs(records: List[Tuple[str, str, str, int]]) -> List[Tuple[str, str]]:
    copied: List[Tuple[str, str]] = []
    if UNCATEGORIZED_DIR.exists():
        shutil.rmtree(UNCATEGORIZED_DIR)
    UNCATEGORIZED_DIR.mkdir()

    safe_print("[copy] target folder: {0}".format(UNCATEGORIZED_DIR))
    for index, (_, _, source_path, _) in enumerate(records, 1):
        src = Path(source_path)
        if not src.exists():
            continue

        target = choose_copy_target(UNCATEGORIZED_DIR, src)
        shutil.copy2(to_fs_path(src), to_fs_path(target))
        copied.append((str(src), str(target)))

        if index % 10 == 0 or index == len(records):
            safe_print("[copy] done {0}/{1}".format(index, len(records)))

    return copied


def write_uncategorized_logs(records: List[Tuple[str, str, str, int]]) -> None:
    with open(OUT_UNCATEGORIZED_TXT, "w", encoding="utf-8") as handle:
        for title, doi, path, copies in records:
            handle.write("{0}\t{1}\t{2}\t{3}\n".format(title, doi, copies, path))

    with open(OUT_UNCATEGORIZED_CSV, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["title", "doi", "library_copies", "library_example_path"])
        for title, doi, path, copies in records:
            writer.writerow([title, doi, copies, path])


def main() -> None:
    if not LIB_ROOT.exists():
        safe_print("LIB_ROOT not found: {0}".format(LIB_ROOT))
        return

    if not PINN_ROOT.exists():
        safe_print("PINN_ROOT not found: {0}".format(PINN_ROOT))
        return

    safe_print("Start checking uncategorized papers by DOI...")
    library_index, library_no_doi, library_pdf_count = build_doi_index(LIB_ROOT, "library")
    pinn_index, pinn_no_doi, pinn_pdf_count = build_doi_index(PINN_ROOT, "pinn")

    safe_print("[compare] start comparing DOI sets...")
    missing_dois = sorted(set(library_index.keys()) - set(pinn_index.keys()))
    records = build_missing_records(missing_dois, library_index)

    safe_print("[write] start writing output files...")
    write_path_log(OUT_LIBRARY_NO_DOI, library_no_doi)
    write_path_log(OUT_PINN_NO_DOI, pinn_no_doi)
    write_uncategorized_logs(records)
    copied = copy_uncategorized_pdfs(records)

    safe_print("")
    safe_print("==== done ====")
    safe_print("library pdfs: {0}".format(library_pdf_count))
    safe_print("library unique dois: {0}".format(len(library_index)))
    safe_print("library no doi: {0} ({1})".format(len(library_no_doi), OUT_LIBRARY_NO_DOI))
    safe_print("pinn pdfs: {0}".format(pinn_pdf_count))
    safe_print("pinn unique dois: {0}".format(len(pinn_index)))
    safe_print("pinn no doi: {0} ({1})".format(len(pinn_no_doi), OUT_PINN_NO_DOI))
    safe_print("uncategorized dois: {0}".format(len(records)))
    safe_print("uncategorized txt: {0}".format(OUT_UNCATEGORIZED_TXT))
    safe_print("uncategorized csv: {0}".format(OUT_UNCATEGORIZED_CSV))
    safe_print("copied pdfs: {0}".format(len(copied)))
    safe_print("uncategorized folder: {0}".format(UNCATEGORIZED_DIR))


if __name__ == "__main__":
    main()
