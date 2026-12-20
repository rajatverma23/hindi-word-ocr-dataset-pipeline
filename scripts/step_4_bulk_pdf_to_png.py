#!/usr/bin/env python3
"""Step 4 - convert PDFs to PNG images.

Requires the poppler command line tools (``brew install poppler`` on macOS,
``apt install poppler-utils`` on Debian/Ubuntu). A single-page PDF
``name.pdf`` becomes ``name.png``; a multi-page PDF becomes ``name_page_<i>.png``.
"""
import argparse
from pathlib import Path

from pdf2image import convert_from_path

DEFAULT_INPUT_DIR = Path("workspace") / "03_page_pdfs"
DEFAULT_OUTPUT_DIR = Path("workspace") / "04_page_images"


def convert_pdf(pdf_path, output_dir, dpi):
    """Render ``pdf_path`` to PNG file(s) in ``output_dir``; returns the written paths."""
    pdf_path = Path(pdf_path)
    pages = convert_from_path(pdf_path, dpi=dpi)
    written = []
    for i, page in enumerate(pages, start=1):
        name = f"{pdf_path.stem}.png" if len(pages) == 1 else f"{pdf_path.stem}_page_{i}.png"
        out_path = Path(output_dir) / name
        page.save(out_path, "PNG")
        written.append(out_path)
    return written


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR,
                        help=f"folder with the PDFs (default: {DEFAULT_INPUT_DIR})")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help=f"folder for the PNG images (default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--dpi", type=int, default=300, help="render resolution (default: 300)")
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
            total += len(convert_pdf(pdf_path, args.output_dir, args.dpi))
        except Exception as exc:
            print(f"Error converting {pdf_path.name}: {exc}")
    print(f"Done: {total} image(s) written to {args.output_dir}")


if __name__ == "__main__":
    main()
