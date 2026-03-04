import os
import argparse
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

BASE_DIR = Path(__file__).resolve().parent
WITHCODE_ROOT = BASE_DIR / "pinn" / "with code"
DEFAULT_OUTPUT = BASE_DIR / "withcode_issues.txt"


def safe_print(message: str) -> None:
    text = str(message)
    encoding = sys.stdout.encoding or "utf-8"
    sys.stdout.buffer.write((text + "\n").encode(encoding, errors="replace"))
    sys.stdout.buffer.flush()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check whether each paper folder under with code contains one PDF and one ZIP."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=WITHCODE_ROOT,
        help="Root folder to scan. Default: %(default)s",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Issue log path. Default: %(default)s",
    )
    return parser.parse_args()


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


def list_dirs(path: Path) -> List[Path]:
    items: List[Path] = []
    with os.scandir(fs_path(path)) as entries:
        for entry in entries:
            if entry.is_dir():
                items.append(path / entry.name)
    return sorted(items, key=lambda item: item.name.lower())


def list_files(path: Path) -> List[Path]:
    items: List[Path] = []
    with os.scandir(fs_path(path)) as entries:
        for entry in entries:
            if entry.is_file():
                items.append(path / entry.name)
    return sorted(items, key=lambda item: item.name.lower())


def collect_issue_tags(
    pdf_files: Sequence[Path],
    zip_files: Sequence[Path],
    other_files: Sequence[Path],
) -> List[str]:
    tags: List[str] = []

    if len(pdf_files) == 0:
        tags.append("missing_pdf")
    elif len(pdf_files) > 1:
        tags.append("multiple_pdf")

    if len(zip_files) == 0:
        tags.append("missing_zip")
    elif len(zip_files) > 1:
        tags.append("multiple_zip")

    if other_files:
        tags.append("unexpected_files")

    return tags


def inspect_paper_dir(category_dir: Path, paper_dir: Path) -> Tuple[bool, str]:
    files = list_files(paper_dir)
    pdf_files = [path for path in files if path.suffix.lower() == ".pdf"]
    zip_files = [path for path in files if path.suffix.lower() == ".zip"]
    other_files = [path for path in files if path.suffix.lower() not in {".pdf", ".zip"}]
    issue_tags = collect_issue_tags(pdf_files, zip_files, other_files)

    if not issue_tags:
        return True, ""

    pdf_names = ",".join(path.name for path in pdf_files) or "-"
    zip_names = ",".join(path.name for path in zip_files) or "-"
    other_names = ",".join(path.name for path in other_files) or "-"
    line = "\t".join(
        [
            "|".join(issue_tags),
            category_dir.name,
            paper_dir.name,
            str(len(pdf_files)),
            str(len(zip_files)),
            str(len(other_files)),
            pdf_names,
            zip_names,
            other_names,
            str(paper_dir),
        ]
    )
    return False, line


def write_issue_log(output_path: Path, issue_lines: Sequence[str]) -> None:
    with output_path.open("w", encoding="utf-8-sig") as handle:
        handle.write(
            "issue\tcategory\tpaper_folder\tpdf_count\tzip_count\tother_file_count\tpdf_names\tzip_names\tother_names\tpath\n"
        )
        for line in issue_lines:
            handle.write(line + "\n")


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    output_path = args.output.resolve()

    if not path_exists(root):
        safe_print("WITHCODE root not found: {0}".format(root))
        return

    category_dirs = list_dirs(root)
    paper_count = 0
    ok_count = 0
    issue_lines: List[str] = []

    safe_print("Start checking with code folders...")
    safe_print("root: {0}".format(root))
    safe_print("categories: {0}".format(len(category_dirs)))

    for category_dir in category_dirs:
        paper_dirs = list_dirs(category_dir)
        safe_print("[category] {0}: {1} paper folders".format(category_dir.name, len(paper_dirs)))

        for paper_dir in paper_dirs:
            paper_count += 1
            is_ok, issue_line = inspect_paper_dir(category_dir, paper_dir)
            if is_ok:
                ok_count += 1
            else:
                issue_lines.append(issue_line)

    write_issue_log(output_path, issue_lines)

    safe_print("")
    safe_print("==== done ====")
    safe_print("paper folders: {0}".format(paper_count))
    safe_print("ok folders: {0}".format(ok_count))
    safe_print("issue folders: {0}".format(len(issue_lines)))
    safe_print("issue log: {0}".format(output_path))


if __name__ == "__main__":
    main()
