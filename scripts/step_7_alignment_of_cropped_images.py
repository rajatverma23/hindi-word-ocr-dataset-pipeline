#!/usr/bin/env python3
"""Step 7 - re-label the cropped word images with surya OCR ("alignment").

Every crop is padded with white borders (tiny crops are hard for the text
detector) and passed to surya. For each page folder an ``aligned_text.txt`` is
written with one ``<crop file> : <text>`` line per crop, sorted by crop number.
If a crop contains several text lines they are joined with a space.

Crops that fail are reported in ``<input-dir>/logs.txt``.

Requires ``surya-ocr`` 0.4.x and a GPU is strongly recommended (see
requirements-surya.txt).
"""
import argparse
import os
import re
from pathlib import Path

from PIL import Image, ImageOps

DEFAULT_INPUT_DIR = Path("workspace") / "06_cropped_words"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def natural_key(path):
    """Sort ``2.png`` before ``10.png``."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", Path(path).name)]


def add_padding(image, padding):
    """Add a white border of ``padding`` pixels on every side."""
    return ImageOps.expand(image, border=(padding,) * 4, fill="white")


def process_folder(folder, ocr_fn, padding, log_file):
    """OCR every crop in ``folder`` and write ``aligned_text.txt``.

    ``ocr_fn`` takes a PIL image and returns a string.
    """
    folder = Path(folder)
    lines = []
    for image_path in sorted((p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES), key=natural_key):
        try:
            with Image.open(image_path) as image:
                text = ocr_fn(add_padding(image.convert("RGB"), padding))
            lines.append(f"{image_path.name} : {text}")
        except Exception as exc:
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(f"error occurred in {image_path}: {exc}\n")
    (folder / "aligned_text.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def load_surya_ocr(langs):
    """Load the surya models and return a function ``PIL image -> text``."""
    from surya.model.detection import segformer
    from surya.model.recognition.model import load_model
    from surya.model.recognition.processor import load_processor
    from surya.ocr import run_ocr

    det_processor, det_model = segformer.load_processor(), segformer.load_model()
    rec_model, rec_processor = load_model(), load_processor()

    def ocr_fn(image):
        predictions = run_ocr([image], [list(langs)], det_model, det_processor, rec_model, rec_processor)
        return " ".join(line.text for result in predictions for line in result.text_lines)

    return ocr_fn


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR,
                        help=f"folder with one sub-folder of crops per page (default: {DEFAULT_INPUT_DIR})")
    parser.add_argument("--langs", nargs="+", default=["hi", "sa"],
                        help="surya language codes (default: hi sa)")
    parser.add_argument("--padding", type=int, default=400, help="white border in pixels (default: 400)")
    parser.add_argument("--gpu", default=None,
                        help="value for CUDA_VISIBLE_DEVICES, e.g. 0 (default: leave unchanged)")
    parser.add_argument("--overwrite", action="store_true",
                        help="redo folders that already have an aligned_text.txt (default: skip them)")
    args = parser.parse_args()
    if not args.input_dir.is_dir():
        parser.error(f"input folder not found: {args.input_dir} (run step 6 first or pass --input-dir)")
    return args


def main():
    args = parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)  # must happen before torch initialises CUDA

    ocr_fn = load_surya_ocr(args.langs)
    log_file = args.input_dir / "logs.txt"

    folders = sorted(p for p in args.input_dir.iterdir() if p.is_dir())
    for folder in folders:
        if (folder / "aligned_text.txt").exists() and not args.overwrite:
            print(f"skipping {folder.name} (already done)")
            continue
        count = process_folder(folder, ocr_fn, args.padding, log_file)
        print(f"images of folder {folder.name} done ({count} crops)")


if __name__ == "__main__":
    main()
