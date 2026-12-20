#!/usr/bin/env python3
"""Step 1 - download Hindi books from the Internet Archive and keep a few pages of each.

For every randomly chosen book that has not been processed before, the script
downloads the PDF, copies the requested pages into a new, much smaller PDF
(``<identifier>_extracted.pdf``) and deletes the full download.

Processed identifiers are appended to a log file so that repeated runs never
pick the same book twice.
"""
import argparse
import random
import shutil
from pathlib import Path

import pymupdf
import internetarchive as ia

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG_FILE = REPO_ROOT / "data" / "processed_identifiers.txt"
DEFAULT_QUERY = "(hindi) AND mediatype:(texts)"
DEFAULT_PAGES = list(range(21, 28))  # 0-indexed -> pages 22..28 of the book
DEFAULT_OUTPUT_DIR = Path("workspace") / "01_extracted_pdfs"
DEFAULT_DOWNLOAD_DIR = Path("workspace") / "_downloads"

# Preferred Internet Archive file formats, best first.
PREFERRED_PDF_FORMATS = ("Text PDF", "Image Container PDF")


def load_processed_identifiers(log_file):
    """Return the set of identifiers already listed in ``log_file``."""
    log_file = Path(log_file)
    if not log_file.exists():
        return set()
    return {line.strip() for line in log_file.read_text().splitlines() if line.strip()}


def collect_identifiers(query, num_books, processed, seed=None):
    """Search the archive and return up to ``num_books`` new identifiers at random."""
    results = ia.search_items(query, fields=["identifier"])
    identifiers = [r["identifier"] for r in results if r["identifier"] not in processed]
    rng = random.Random(seed)
    return rng.sample(identifiers, min(num_books, len(identifiers)))


def pick_pdf(files):
    """Pick the name of the PDF to download from an item's file list (or None)."""
    pdfs = [f for f in files if "PDF" in f.get("format", "")]
    for preferred in PREFERRED_PDF_FORMATS:
        for f in pdfs:
            if f["format"] == preferred:
                return f["name"]
    return pdfs[0]["name"] if pdfs else None


def extract_pages(input_path, output_path, pages):
    """Copy ``pages`` (0-indexed) from ``input_path`` into a new PDF.

    Returns the number of pages written; nothing is saved when it is zero.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(input_path) as reader:
        writer = pymupdf.open()
        try:
            for page_num in pages:
                if 0 <= page_num < reader.page_count:
                    writer.insert_pdf(reader, from_page=page_num, to_page=page_num)
                else:
                    print(f"  page {page_num} is out of range ({reader.page_count} pages), skipped")
            if writer.page_count:
                writer.save(output_path)
            return writer.page_count
        finally:
            writer.close()


def download_and_extract(identifier, pages, output_dir, download_dir):
    """Download one book and extract ``pages``.

    Returns True when the identifier was fully handled (even if the book had no
    usable PDF) and False when a transient error occurred and it should be retried
    in a later run.
    """
    try:
        item = ia.get_item(identifier)
        pdf_name = pick_pdf(item.files)
        if pdf_name is None:
            print(f"PDF not found for {identifier}")
            return True

        ia.download(identifier, files=[pdf_name], verbose=True, destdir=str(download_dir))
        input_path = Path(download_dir) / identifier / pdf_name
        if not input_path.exists():
            print(f"Download failed for {identifier}: {input_path} does not exist")
            return False

        output_path = Path(output_dir) / f"{identifier}_extracted.pdf"
        written = extract_pages(input_path, output_path, pages)
        if written:
            print(f"Saved {written} page(s) to {output_path}")
        else:
            print(f"No requested page exists in {identifier}; nothing saved")
        return True
    except Exception as exc:  # network errors, corrupt PDFs, ...
        print(f"Error processing {identifier}: {exc}")
        return False
    finally:
        # always delete the full download to save disk space
        shutil.rmtree(Path(download_dir) / identifier, ignore_errors=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num-books", type=int, default=100, help="number of new books to process (default: 100)")
    parser.add_argument("--pages", type=int, nargs="+", default=DEFAULT_PAGES,
                        help="0-indexed page numbers to keep from each book (default: 21..27)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help=f"where the extracted PDFs are written (default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--download-dir", type=Path, default=DEFAULT_DOWNLOAD_DIR,
                        help="temporary folder for full downloads (default: %(default)s)")
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_FILE,
                        help="file that lists already processed identifiers (default: data/processed_identifiers.txt)")
    parser.add_argument("--query", default=DEFAULT_QUERY, help="Internet Archive search query (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=None, help="random seed for reproducible sampling")
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.download_dir.mkdir(parents=True, exist_ok=True)
    args.log_file.parent.mkdir(parents=True, exist_ok=True)

    processed = load_processed_identifiers(args.log_file)
    identifiers = collect_identifiers(args.query, args.num_books, processed, args.seed)
    print(f"{len(identifiers)} new book(s) selected ({len(processed)} already processed)")

    for identifier in identifiers:
        if download_and_extract(identifier, args.pages, args.output_dir, args.download_dir):
            with open(args.log_file, "a") as f:
                f.write(f"{identifier}\n")


if __name__ == "__main__":
    main()
