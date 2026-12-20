#!/usr/bin/env python3
"""Step 3 - split every PDF into single-page PDFs.

For each input PDF and each requested page, ``<stem>_p<N>.pdf`` is written to the
output folder (N is the 1-based page number inside the input PDF). The input
PDFs are never modified.
"""
import argparse
from pathlib import Path

import pymupdf

DEFAULT_INPUT_DIR = Path("workspace") / "01_extracted_pdfs"
DEFAULT_OUTPUT_DIR = Path("workspace") / "03_page_pdfs"


def extract_single_pages(input_pdf, output_dir, pages):
    """Write each 1-based page in ``pages`` of ``input_pdf`` as its own PDF.

    Returns the list of files that were written.
    """
    input_pdf = Path(input_pdf)
    written = []
    with pymupdf.open(input_pdf) as doc:
        for page_number in pages:
            if not 1 <= page_number <= doc.page_count:
                print(f"  {input_pdf.name}: page {page_number} out of range ({doc.page_count} pages), skipped")
                continue
            out_path = Path(output_dir) / f"{input_pdf.stem}_p{page_number}.pdf"
            with pymupdf.open() as single:
                single.insert_pdf(doc, from_page=page_number - 1, to_page=page_number - 1)
                single.save(out_path)
            written.append(out_path)
    return written


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR,
                        help=f"folder with the PDFs (default: {DEFAULT_INPUT_DIR})")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help=f"folder for the single-page PDFs (default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--pages", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6],
                        help="1-based pages to extract from each PDF (default: 1 2 3 4 5 6)")
    args = parser.parse_args()
    if not args.input_dir.is_dir():
        parser.error(f"input folder not found: {args.input_dir} (run the previous step first or pass --input-dir)")
    return args


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    for pdf_path in sorted(args.input_dir.glob("*.pdf")):
        try:
            total += len(extract_single_pages(pdf_path, args.output_dir, args.pages))
        except Exception as exc:
            print(f"Error processing {pdf_path.name}: {exc}")
    print(f"Done: {total} single-page PDF(s) written to {args.output_dir}")


if __name__ == "__main__":
    main()
