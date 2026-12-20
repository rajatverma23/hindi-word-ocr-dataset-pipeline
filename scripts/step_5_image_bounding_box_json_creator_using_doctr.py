#!/usr/bin/env python3
"""Step 5 - detect words with docTR and store their bounding boxes as JSON.

One labelme-compatible JSON file is written per page image. Every detected word
becomes a ``rectangle`` shape whose ``points`` are ``[[x_min, y_min], [x_max, y_max]]``
in pixels and whose ``label`` is docTR's own recognition of the word.

PNG/JPG images are processed directly. PDFs are also accepted; they are rendered
page by page (needs poppler) and saved as ``<stem>_page_<i>.json``.

Requires ``python-doctr[tf]`` (see requirements-doctr.txt).
"""
import argparse
import io
import json
from pathlib import Path

from PIL import Image

DEFAULT_INPUT_DIR = Path("workspace") / "04_page_images"
DEFAULT_OUTPUT_DIR = Path("workspace") / "05_bounding_boxes"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
LABELME_VERSION = "5.4.1"


def relative_to_pixel_box(geometry, width, height):
    """Convert docTR's relative ``((x0, y0), (x1, y1))`` box to pixel coordinates.

    Values are clamped to the image, so the result is always inside it.
    """
    (x0, y0), (x1, y1) = geometry

    def clamp(value):
        return min(max(float(value), 0.0), 1.0)

    return [
        [round(width * clamp(x0)), round(height * clamp(y0))],
        [round(width * clamp(x1)), round(height * clamp(y1))],
    ]


def build_labelme_dict(export, image_name, width, height):
    """Build the labelme JSON dict from a docTR ``result.export()`` dict."""
    shapes = []
    for page in export["pages"]:
        for block in page["blocks"]:
            for line in block["lines"]:
                for word in line["words"]:
                    shapes.append({
                        "label": word["value"],
                        "points": relative_to_pixel_box(word["geometry"], width, height),
                        "group_id": None,
                        "description": "",
                        "shape_type": "rectangle",
                        "flags": {},
                        "mask": None,
                    })
    return {
        "version": LABELME_VERSION,
        "flags": {},
        "shapes": shapes,
        "imagePath": image_name,
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
    }


def configure_gpu(gpu_index):
    """Restrict TensorFlow to a single GPU (no-op when ``gpu_index`` is None)."""
    if gpu_index is None:
        return
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if gpu_index >= len(gpus):
        print(f"GPU {gpu_index} requested but only {len(gpus)} GPU(s) found; using default devices")
        return
    try:
        tf.config.set_visible_devices(gpus[gpu_index], "GPU")
        print(f"{len(gpus)} physical GPU(s), using GPU {gpu_index}")
    except RuntimeError as exc:  # visible devices must be set before GPUs are initialised
        print(exc)


def process_image(source, image_name, size, model, output_dir):
    """Run docTR on ``source`` (path or encoded image bytes) and write the JSON file."""
    from doctr.io import DocumentFile

    result = model(DocumentFile.from_images(source))
    width, height = size
    data = build_labelme_dict(result.export(), image_name, width, height)
    out_path = Path(output_dir) / f"{Path(image_name).stem}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def process_file(path, model, output_dir):
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        from pdf2image import convert_from_path

        for i, page in enumerate(convert_from_path(path), start=1):
            buffer = io.BytesIO()
            page.save(buffer, "PNG")
            process_image(buffer.getvalue(), f"{path.stem}_page_{i}.png", page.size, model, output_dir)
    else:
        with Image.open(path) as im:
            size = im.size
        process_image(str(path), path.name, size, model, output_dir)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR,
                        help=f"folder with page images (default: {DEFAULT_INPUT_DIR})")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help=f"folder for the JSON files (default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--gpu-index", type=int, default=None,
                        help="use only this GPU (default: TensorFlow decides)")
    args = parser.parse_args()
    if not args.input_dir.is_dir():
        parser.error(f"input folder not found: {args.input_dir} (run the previous step first or pass --input-dir)")
    return args


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    configure_gpu(args.gpu_index)

    from doctr.models import ocr_predictor

    model = ocr_predictor(pretrained=True)

    files = sorted(p for p in args.input_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES | {".pdf"})
    errors = 0
    for path in files:
        try:
            process_file(path, model, args.output_dir)
        except Exception as exc:
            errors += 1
            print(f"Error processing {path.name}: {exc}")
    print(f"Done: {len(files) - errors} file(s) processed, {errors} error(s)")


if __name__ == "__main__":
    main()
