#!/usr/bin/env python3
"""Step 6 - crop every word box of every page image into its own PNG.

For ``page.png`` and ``page.json`` the crops are saved as
``<output-dir>/page/1.png``, ``2.png``, ... where the number is the 1-based index
of the shape in the JSON file. Empty boxes are skipped, so numbers may have gaps.
"""
import argparse
import json
from pathlib import Path

from PIL import Image

DEFAULT_IMAGE_DIR = Path("workspace") / "04_page_images"
DEFAULT_JSON_DIR = Path("workspace") / "05_bounding_boxes"
DEFAULT_OUTPUT_DIR = Path("workspace") / "06_cropped_words"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def crop_image(image_path, shapes, output_dir):
    """Save one PNG per shape; returns the number of crops written."""
    written = 0
    with Image.open(image_path) as img:
        for index, shape in enumerate(shapes, start=1):
            (x1, y1), (x2, y2) = shape["points"]
            x1, x2 = max(int(x1), 0), min(int(x2), img.width)
            y1, y2 = max(int(y1), 0), min(int(y2), img.height)
            if x2 <= x1 or y2 <= y1:
                continue  # degenerate box
            img.crop((x1, y1, x2, y2)).save(Path(output_dir) / f"{index}.png", format="PNG")
            written += 1
    return written


def run(image_dir, json_dir, output_dir):
    """Crop all images in ``image_dir`` using the JSON files in ``json_dir``."""
    image_dir, json_dir, output_dir = Path(image_dir), Path(json_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pages = 0
    for image_path in sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
        json_path = json_dir / f"{image_path.stem}.json"
        if not json_path.exists():
            print(f"Warning: JSON file not found for image {image_path.name}")
            continue
        with open(json_path, encoding="utf-8") as f:
            shapes = json.load(f)["shapes"]

        page_dir = output_dir / image_path.stem
        page_dir.mkdir(parents=True, exist_ok=True)
        crop_image(image_path, shapes, page_dir)
        pages += 1
    print(f"Done: {pages} page(s) cropped into {output_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIR,
                        help=f"folder with page images (default: {DEFAULT_IMAGE_DIR})")
    parser.add_argument("--json-dir", type=Path, default=DEFAULT_JSON_DIR,
                        help=f"folder with the step 5 JSON files (default: {DEFAULT_JSON_DIR})")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help=f"folder for the cropped words (default: {DEFAULT_OUTPUT_DIR})")
    args = parser.parse_args()
    for name in ("image_dir", "json_dir"):
        if not getattr(args, name).is_dir():
            parser.error(f"folder not found: {getattr(args, name)} (run the previous steps first or pass --{name.replace('_', '-')})")
    return args


if __name__ == "__main__":
    args = parse_args()
    run(args.image_dir, args.json_dir, args.output_dir)
