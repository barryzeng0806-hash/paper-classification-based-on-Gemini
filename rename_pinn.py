import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import fitz  # PyMuPDF

# ===================== config =====================
BASE_DIR = Path(__file__).resolve().parent
TOTAL_LIBRARY_ROOT = BASE_DIR / "总资料库"
NONCODE_ROOT = BASE_DIR / "pinn" / "non code"
WITHCODE_ROOT = BASE_DIR / "pinn" / "with code"

# "title" uses the total-library filename first, then falls back to Crossref.
# "doi" keeps DOI-style names such as 10.1016_j.cma.2025.118674.pdf.
NAME_MODE = "title"

PAGES_TO_SCAN = 3
DRY_RUN = False
SLEEP_SEC = 0.2
MAX_BASENAME_LEN = 180
MAX_FULL_PATH_LEN = 300

LOG_NO_DOI = "no_doi.txt"
LOG_NO_TITLE = "no_title.txt"
LOG_WITHCODE_ISSUES = "withcode_issues.txt"
LOG_RENAME = "rename_log.csv"
# ==================================================

DOI_RE = re.compile(
    r"(?:https?://(?:dx\.)?doi\.org/)?(10\.\d{4,9}/[^\s\"<>]+)",
    re.IGNORECASE,
)
INVALID_FS_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def safe_print(message: str) -> None:
    text = str(message)
    encoding = sys.stdout.encoding or "utf-8"
    sys.stdout.buffer.write((text + "\n").encode(encoding, errors="replace"))


def fs_path(path: Path) -> str:
    raw = os.path.abspath(str(path))
    if os.name != "nt":
        return raw
    if raw.startswith("\\\\?\\"):
        return raw
    if raw.startswith("\\\\"):
        return "\\\\?\\UNC\\" + raw[2:]
    return "\\\\?\\" + raw


def path_exists(path: Path) -> bool:
    return os.path.exists(fs_path(path))


def path_is_file(path: Path) -> bool:
    return os.path.isfile(fs_path(path))


def path_is_dir(path: Path) -> bool:
    return os.path.isdir(fs_path(path))



def clean_doi(raw: str) -> Optional[str]:
    if not raw:
        return None

    doi = raw.strip()
    doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi, flags=re.IGNORECASE)
    doi = doi.strip().strip(".,;:)]}>")
    doi = doi.lstrip("([<{")
    doi = doi.replace("\n", "").replace(" ", "")
    doi = doi.rstrip(".")
    return doi or None



def extract_doi_from_pdf(pdf_path: Path, pages_to_scan: int = 3) -> Optional[str]:
    try:
        doc = fitz.open(fs_path(pdf_path))
    except Exception:
        return None

    text_parts: List[str] = []
    try:
        page_count = min(pages_to_scan, doc.page_count)
        for index in range(page_count):
            try:
                text_parts.append(doc.load_page(index).get_text("text"))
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
    try:
        import requests
    except ImportError:
        return None

    url = "https://api.crossref.org/works/{0}".format(doi)
    headers = {"User-Agent": "PINN-Rename-Script/1.0"}

    for _ in range(3):
        try:
            response = requests.get(url, headers=headers, timeout=20)
            if response.status_code == 200:
                data = response.json()
                title_list = data.get("message", {}).get("title", [])
                if not title_list:
                    return None
                return title_list[0].strip()
            if response.status_code in (429, 503):
                time.sleep(1.0)
                continue
            return None
        except Exception:
            time.sleep(0.5)

    return None



def title_to_slug(title: str) -> str:
    words = re.findall(r"[A-Za-z0-9]+", title)
    if not words:
        return "untitled"
    slug = "-".join(words).lower()
    slug = slug[:MAX_BASENAME_LEN].rstrip("-")
    return slug or "untitled"



def doi_to_slug(doi: str) -> str:
    doi = clean_doi(doi)
    if not doi:
        return "unknown-doi"
    slug = doi.lower().replace("/", "_")
    slug = INVALID_FS_CHARS_RE.sub("_", slug)
    slug = slug[:MAX_BASENAME_LEN].rstrip("._-")
    return slug or "unknown-doi"



def safe_stem(name: str) -> str:
    stem = INVALID_FS_CHARS_RE.sub("_", name).strip().rstrip("._-")
    stem = stem[:MAX_BASENAME_LEN].rstrip("._-")
    return stem or "untitled"



def build_library_basename_map(total_library_root: Path, issues: List[str]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    if not path_exists(total_library_root):
        issues.append("LIB_ROOT_NOT_FOUND\t{0}".format(total_library_root))
        return mapping

    pdfs = [path for path in total_library_root.rglob("*.pdf") if path_is_file(path)]
    print("[library] pdfs found: {0}".format(len(pdfs)))

    for index, pdf in enumerate(pdfs, 1):
        doi = extract_doi_from_pdf(pdf, PAGES_TO_SCAN)
        if not doi:
            continue

        basename = safe_stem(pdf.stem)
        existing = mapping.get(doi)
        if existing and existing != basename:
            issues.append("LIB_DUPLICATE_NAME\t{0}\t{1}\t{2}".format(doi, existing, basename))
        else:
            mapping[doi] = basename

        if index % 50 == 0 or index == len(pdfs):
            print("[library] done {0}/{1}".format(index, len(pdfs)))

    return mapping



def build_basename(
    doi: str,
    no_title: List[Tuple[str, str]],
    source_path: Path,
    library_map: Dict[str, str],
) -> Tuple[Optional[str], Optional[str]]:
    if NAME_MODE == "doi":
        return doi_to_slug(doi), None

    basename = library_map.get(doi)
    if basename:
        return basename, None

    title = crossref_title_by_doi(doi)
    time.sleep(SLEEP_SEC)
    if not title:
        no_title.append((str(source_path), doi))
        return None, None
    return title_to_slug(title), title



def same_path(path1: Path, path2: Path) -> bool:
    return os.path.normcase(os.path.abspath(str(path1))) == os.path.normcase(os.path.abspath(str(path2)))



def choose_target_path(src: Path, desired: Path) -> Path:
    if same_path(src, desired):
        return desired
    if not path_exists(desired):
        return desired

    parent = desired.parent
    stem = desired.stem
    suffix = desired.suffix
    index = 2
    while True:
        candidate = parent / "{0}-{1}{2}".format(stem, index, suffix)
        if same_path(src, candidate) or not path_exists(candidate):
            return candidate
        index += 1



def fit_noncode_basename(parent_dir: Path, basename: str, doi: str) -> str:
    basename = safe_stem(basename)
    fallback = doi_to_slug(doi)
    while basename and len(str(parent_dir / (basename + ".pdf"))) > MAX_FULL_PATH_LEN:
        basename = basename[:-1].rstrip("-._")
    return basename or fallback



def fit_withcode_basename(category_dir: Path, basename: str, doi: str) -> str:
    basename = safe_stem(basename)
    fallback = doi_to_slug(doi)

    while basename:
        dir_path = category_dir / basename
        pdf_path = dir_path / (basename + ".pdf")
        zip_path = dir_path / (basename + ".zip")
        if max(len(str(dir_path)), len(str(pdf_path)), len(str(zip_path))) <= MAX_FULL_PATH_LEN:
            return basename
        basename = basename[:-1].rstrip("-._")

    return fallback



def rename_path(src: Path, dst: Path, doi: str, title: Optional[str], rename_log: List[Tuple[str, str, str, str]]) -> Path:
    dst = choose_target_path(src, dst)
    if same_path(src, dst):
        rename_log.append((str(src), doi, title or "", str(dst)))
        return dst

    if DRY_RUN:
        safe_print("DRY: {0} -> {1}".format(src, dst))
        rename_log.append((str(src), doi, title or "", str(dst)))
        return dst

    os.rename(fs_path(src), fs_path(dst))
    safe_print("OK : {0} -> {1}".format(src, dst))
    rename_log.append((str(src), doi, title or "", str(dst)))
    return dst



def delete_dir(dir_path: Path, issues: List[str]) -> None:
    issues.append("DELETE_DIR\t{0}".format(dir_path))
    if DRY_RUN:
        safe_print("DRY: DELETE {0}".format(dir_path))
        return

    shutil.rmtree(fs_path(dir_path))
    safe_print("OK : DELETE {0}".format(dir_path))



def process_noncode(
    noncode_root: Path,
    no_doi: List[str],
    no_title: List[Tuple[str, str]],
    issues: List[str],
    rename_log: List[Tuple[str, str, str, str]],
    library_map: Dict[str, str],
) -> None:
    pdfs = [path for path in noncode_root.rglob("*.pdf") if path_is_file(path)]
    print("[non code] pdfs found: {0}".format(len(pdfs)))

    for index, pdf in enumerate(pdfs, 1):
        try:
            doi = extract_doi_from_pdf(pdf, PAGES_TO_SCAN)
            if not doi:
                no_doi.append(str(pdf))
                continue

            basename, title = build_basename(doi, no_title, pdf, library_map)
            if not basename:
                continue

            basename = fit_noncode_basename(pdf.parent, basename, doi)
            target_pdf = pdf.with_name(basename + ".pdf")
            rename_path(pdf, target_pdf, doi, title, rename_log)
        except Exception as exc:
            issues.append("NONCODE_ERROR\t{0}\t{1}: {2}".format(pdf, type(exc).__name__, exc))

        if index % 50 == 0 or index == len(pdfs):
            print("[non code] done {0}/{1}".format(index, len(pdfs)))



def process_withcode(
    withcode_root: Path,
    no_doi: List[str],
    no_title: List[Tuple[str, str]],
    issues: List[str],
    rename_log: List[Tuple[str, str, str, str]],
    library_map: Dict[str, str],
) -> None:
    category_dirs = sorted((path for path in withcode_root.iterdir() if path_is_dir(path)), key=lambda p: p.name.lower())
    print("[with code] categories found: {0}".format(len(category_dirs)))

    paper_dirs: List[Path] = []
    for category_dir in category_dirs:
        for child in sorted(category_dir.iterdir(), key=lambda p: p.name.lower()):
            if path_is_dir(child):
                paper_dirs.append(child)

    print("[with code] paper folders found: {0}".format(len(paper_dirs)))

    for index, paper_dir in enumerate(paper_dirs, 1):
        try:
            pdfs = sorted(path for path in paper_dir.glob("*.pdf") if path_is_file(path))
            zips = sorted(path for path in paper_dir.glob("*.zip") if path_is_file(path))

            if not pdfs:
                if not zips:
                    delete_dir(paper_dir, issues)
                else:
                    issues.append("NO_PDF\t{0}".format(paper_dir))
                continue

            if len(pdfs) > 1:
                issues.append("MULTI_PDF\t{0}\t{1}".format(paper_dir, len(pdfs)))
            if len(zips) > 1:
                issues.append("MULTI_ZIP\t{0}\t{1}".format(paper_dir, len(zips)))

            main_pdf = pdfs[0]
            doi = extract_doi_from_pdf(main_pdf, PAGES_TO_SCAN)
            if not doi:
                no_doi.append(str(main_pdf))
                issues.append("WITHCODE_NO_DOI\t{0}\t{1}".format(paper_dir, main_pdf.name))
                continue

            basename, title = build_basename(doi, no_title, main_pdf, library_map)
            if not basename:
                issues.append("WITHCODE_NO_TITLE\t{0}\t{1}".format(paper_dir, doi))
                continue

            basename = fit_withcode_basename(paper_dir.parent, basename, doi)

            renamed_pdfs: List[Path] = []
            for pdf_index, pdf in enumerate(pdfs, 1):
                suffix = "" if pdf_index == 1 else "-{0}".format(pdf_index)
                target_pdf = paper_dir / (basename + suffix + ".pdf")
                renamed_pdfs.append(rename_path(pdf, target_pdf, doi, title, rename_log))

            for zip_index, zip_file in enumerate(zips, 1):
                suffix = "" if zip_index == 1 else "-{0}".format(zip_index)
                target_zip = paper_dir / (basename + suffix + ".zip")
                rename_path(zip_file, target_zip, doi, title, rename_log)

            current_dir = renamed_pdfs[0].parent if renamed_pdfs else paper_dir
            target_dir = current_dir.with_name(basename)
            rename_path(current_dir, target_dir, doi, title, rename_log)
        except Exception as exc:
            issues.append("WITHCODE_ERROR\t{0}\t{1}: {2}".format(paper_dir, type(exc).__name__, exc))

        if index % 50 == 0 or index == len(paper_dirs):
            print("[with code] done {0}/{1}".format(index, len(paper_dirs)))



def write_logs(
    no_doi: List[str],
    no_title: List[Tuple[str, str]],
    issues: List[str],
    rename_log: List[Tuple[str, str, str, str]],
) -> None:
    with open(LOG_NO_DOI, "w", encoding="utf-8") as handle:
        for path in no_doi:
            handle.write(path + "\n")

    with open(LOG_NO_TITLE, "w", encoding="utf-8") as handle:
        for path, doi in no_title:
            handle.write("{0}\t{1}\n".format(doi, path))

    with open(LOG_WITHCODE_ISSUES, "w", encoding="utf-8") as handle:
        for line in issues:
            handle.write(line + "\n")

    with open(LOG_RENAME, "w", encoding="utf-8") as handle:
        handle.write("old_path,doi,title,new_path\n")
        for old_path, doi, title, new_path in rename_log:
            old_path = (old_path or "").replace('"', '""')
            doi = (doi or "").replace('"', '""')
            title = (title or "").replace('"', '""')
            new_path = (new_path or "").replace('"', '""')
            handle.write('"{0}","{1}","{2}","{3}"\n'.format(old_path, doi, title, new_path))



def main() -> None:
    noncode_root = Path(NONCODE_ROOT)
    withcode_root = Path(WITHCODE_ROOT)

    no_doi: List[str] = []
    no_title: List[Tuple[str, str]] = []
    issues: List[str] = []
    rename_log: List[Tuple[str, str, str, str]] = []

    print("NAME_MODE = {0}".format(NAME_MODE))
    print("DRY_RUN   = {0}".format(DRY_RUN))

    try:
        library_map = build_library_basename_map(TOTAL_LIBRARY_ROOT, issues)
        print("[library] unique doi basenames: {0}".format(len(library_map)))

        if path_exists(noncode_root):
            process_noncode(noncode_root, no_doi, no_title, issues, rename_log, library_map)
        else:
            issues.append("NONCODE_ROOT_NOT_FOUND\t{0}".format(noncode_root))
            print("NONCODE_ROOT not found: {0}".format(noncode_root))

        if path_exists(withcode_root):
            process_withcode(withcode_root, no_doi, no_title, issues, rename_log, library_map)
        else:
            issues.append("WITHCODE_ROOT_NOT_FOUND\t{0}".format(withcode_root))
            print("WITHCODE_ROOT not found: {0}".format(withcode_root))
    except Exception as exc:
        issues.append("FATAL\t{0}: {1}".format(type(exc).__name__, exc))
    finally:
        write_logs(no_doi, no_title, issues, rename_log)
        print("\n==== done ====")
        print("mode: {0}".format("DRY_RUN" if DRY_RUN else "RENAME"))
        print("no doi: {0} ({1})".format(len(no_doi), LOG_NO_DOI))
        print("no title: {0} ({1})".format(len(no_title), LOG_NO_TITLE))
        print("issues: {0} ({1})".format(len(issues), LOG_WITHCODE_ISSUES))
        print("rename log: {0}".format(LOG_RENAME))


if __name__ == "__main__":
    main()
