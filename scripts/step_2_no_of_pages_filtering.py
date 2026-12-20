#!/usr/bin/env python3
"""Step 2 - remove PDFs that have fewer than a minimum number of pages.

By default this is a dry run: it only reports what would be deleted. Pass
``--delete`` to actually remove the files. PDFs that cannot be opened at all are
treated like too-short PDFs.
"""
import argparse
from pathlib import Path

import pymupdf

DEFAULT_INPUT_DIR = Path("workspace") / "01_extracted_pdfs"


def count_pages(pdf_path):
    """Return the page count of a PDF, or None if it cannot be read."""
    try:
        with pymupdf.open(pdf_path) as doc:
            return doc.page_count
    except Exception:
        return None


def find_short_pdfs(input_dir, min_pages):
    """Return ``[(path, page_count_or_None), ...]`` for PDFs below ``min_pages``."""
    short = []
    for pdf_path in sorted(Path(input_dir).glob("*.pdf")):
        pages = count_pages(pdf_path)
        if pages is None or pages < min_pages:
            short.append((pdf_path, pages))
    return short


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR,
                        help=f"folder with the PDFs (default: {DEFAULT_INPUT_DIR})")
    parser.add_argument("--min-pages", type=int, default=7, help="minimum pages a PDF must have (default: 7)")
    parser.add_argument("--delete", action="store_true", help="really delete the files (default: dry run)")
    args = parser.parse_args()
    if not args.input_dir.is_dir():
        parser.error(f"input folder not found: {args.input_dir} (run the previous step first or pass --input-dir)")
    return args


def main():
    args = parse_args()
    short = find_short_pdfs(args.input_dir, args.min_pages)
    for pdf_path, pages in short:
        reason = "unreadable" if pages is None else f"{pages} pages"
        print(f"{'deleting' if args.delete else 'would delete'}: {pdf_path} ({reason})")
        if args.delete:
            pdf_path.unlink()
    verb = "deleted" if args.delete else "would be deleted (dry run, use --delete)"
    print(f"{len(short)} PDF(s) {verb}")


if __name__ == "__main__":
    main()
