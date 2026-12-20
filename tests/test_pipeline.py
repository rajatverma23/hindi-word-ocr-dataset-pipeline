"""Unit tests for the pipeline helpers. They need no network, GPU, docTR or surya."""
import json
import random
import shutil

import pymupdf
import pytest
from PIL import Image

import step_1_archive_books_bulk_download as step1
import step_2_no_of_pages_filtering as step2
import step_3_extracting_page_from_pdfs as step3
import step_4_bulk_pdf_to_png as step4
import step_5_image_bounding_box_json_creator_using_doctr as step5
import step_6_cropped_image_creator as step6
import step_7_alignment_of_cropped_images as step7


def make_pdf(path, pages):
    doc = pymupdf.open()
    for i in range(pages):
        doc.new_page().insert_text((72, 72), f"page {i + 1}")
    doc.save(path)
    doc.close()


# ---- step 1 -----------------------------------------------------------------
def test_pick_pdf_prefers_text_pdf():
    files = [
        {"name": "a.jpg", "format": "JPEG"},
        {"name": "x_extra.pdf", "format": "Additional Text PDF"},
        {"name": "x.pdf", "format": "Text PDF"},
        {"name": "meta.xml"},  # no format key must not crash
    ]
    assert step1.pick_pdf(files) == "x.pdf"
    assert step1.pick_pdf([{"name": "only.pdf", "format": "Additional Text PDF"}]) == "only.pdf"
    assert step1.pick_pdf([{"name": "a.txt", "format": "Text"}]) is None


def test_extract_pages(tmp_path):
    src, out = tmp_path / "src.pdf", tmp_path / "out.pdf"
    make_pdf(src, 5)
    assert step1.extract_pages(src, out, [1, 2, 99]) == 2
    with pymupdf.open(out) as doc:
        assert doc.page_count == 2
    none_out = tmp_path / "none.pdf"
    assert step1.extract_pages(src, none_out, [50]) == 0
    assert not none_out.exists()


def test_processed_identifiers_and_sampling(tmp_path, monkeypatch):
    log = tmp_path / "log.txt"
    assert step1.load_processed_identifiers(log) == set()
    log.write_text("a\nb\n\n")
    assert step1.load_processed_identifiers(log) == {"a", "b"}

    monkeypatch.setattr(step1.ia, "search_items", lambda q, fields=None: [{"identifier": i} for i in "abcde"])
    picked = step1.collect_identifiers("q", 10, {"a", "b"}, seed=1)
    assert sorted(picked) == ["c", "d", "e"]
    assert step1.collect_identifiers("q", 2, set(), seed=1) == step1.collect_identifiers("q", 2, set(), seed=1)


# ---- steps 2 / 3 / 4 --------------------------------------------------------
def test_step2_finds_short_and_corrupt(tmp_path):
    make_pdf(tmp_path / "short.pdf", 3)
    make_pdf(tmp_path / "ok.pdf", 7)
    (tmp_path / "broken.pdf").write_bytes(b"not a pdf")
    short = {p.name: n for p, n in step2.find_short_pdfs(tmp_path, 7)}
    assert short == {"short.pdf": 3, "broken.pdf": None}


def test_step3_splits_without_touching_input(tmp_path):
    src, out = tmp_path / "book.pdf", tmp_path / "out"
    out.mkdir()
    make_pdf(src, 4)
    before = src.read_bytes()
    written = step3.extract_single_pages(src, out, [1, 2, 9])
    assert [p.name for p in written] == ["book_p1.pdf", "book_p2.pdf"]
    assert src.read_bytes() == before
    with pymupdf.open(out / "book_p2.pdf") as doc:
        assert doc.page_count == 1 and "page 2" in doc[0].get_text()


@pytest.mark.skipif(shutil.which("pdftoppm") is None, reason="poppler not installed")
def test_step4_names(tmp_path):
    make_pdf(tmp_path / "one.pdf", 1)
    make_pdf(tmp_path / "two.pdf", 2)
    assert [p.name for p in step4.convert_pdf(tmp_path / "one.pdf", tmp_path, 50)] == ["one.png"]
    assert [p.name for p in step4.convert_pdf(tmp_path / "two.pdf", tmp_path, 50)] == ["two_page_1.png", "two_page_2.png"]


# ---- step 5 -----------------------------------------------------------------
def original_convert_yolo_to_pix(input, w_img, h_img):
    """Verbatim copy of the function used for the original dataset."""
    x_center, y_center, w, h = ((input[0][0] + input[1][0]) / 2), ((input[0][1] + input[1][1]) / 2), input[1][0] - input[0][0], input[1][1] - input[0][1]
    x_min = max(float(x_center) - float(w) / 2, 0)
    x_max = min(float(x_center) + float(w) / 2, 1)
    y_min = max(float(y_center) - float(h) / 2, 0)
    y_max = min(float(y_center) + float(h) / 2, 1)
    return [[round(w_img * x_min), round(h_img * y_min)], [round(w_img * x_max), round(h_img * y_max)]]


def test_box_conversion_matches_original():
    rng = random.Random(0)
    for _ in range(5000):
        x0, y0 = rng.uniform(-0.05, 1), rng.uniform(-0.05, 1)
        x1, y1 = x0 + rng.uniform(0, 0.3), y0 + rng.uniform(0, 0.3)
        w, h = rng.randint(100, 3000), rng.randint(100, 4000)
        if x1 < 0 or y1 < 0:
            continue  # box entirely outside the image: the original returned negative pixels, we clamp to 0
        geometry = ((x0, y0), (x1, y1))
        mine = step5.relative_to_pixel_box(geometry, w, h)
        theirs = original_convert_yolo_to_pix(geometry, w, h)
        # allow 1px: the original goes through a centre/size round trip with float noise
        assert all(abs(a - b) <= 1 for pa, pb in zip(mine, theirs) for a, b in zip(pa, pb))
        assert 0 <= mine[0][0] <= w and 0 <= mine[1][1] <= h


def test_labelme_dict():
    export = {"pages": [{"blocks": [{"lines": [{"words": [
        {"value": "नमस्ते", "geometry": ((0.1, 0.2), (0.3, 0.4))},
        {"value": "x", "geometry": ((0.5, 0.5), (1.2, 0.6))},
    ]}]}]}]}
    data = step5.build_labelme_dict(export, "p.png", 1000, 500)
    assert data["imageWidth"] == 1000 and data["imageHeight"] == 500 and data["imagePath"] == "p.png"
    assert [s["label"] for s in data["shapes"]] == ["नमस्ते", "x"]
    assert data["shapes"][0]["points"] == [[100, 100], [300, 200]]
    assert data["shapes"][1]["points"][1] == [1000, 300]  # clamped to the image
    assert data["shapes"][0]["shape_type"] == "rectangle"


# ---- step 6 -----------------------------------------------------------------
def test_step6_crops(tmp_path):
    images, jsons, out = tmp_path / "img", tmp_path / "json", tmp_path / "out"
    images.mkdir(), jsons.mkdir()
    Image.new("RGB", (100, 50), "white").save(images / "page.png")
    Image.new("RGB", (10, 10), "white").save(images / "nojson.png")
    shapes = [
        {"points": [[0, 0], [10, 10]]},
        {"points": [[20, 20], [20, 30]]},    # zero width -> skipped
        {"points": [[90, 40], [150, 80]]},   # partly outside -> clamped
    ]
    (jsons / "page.json").write_text(json.dumps({"shapes": shapes}))
    step6.run(images, jsons, out)
    assert sorted(p.name for p in (out / "page").iterdir()) == ["1.png", "3.png"]
    assert Image.open(out / "page" / "3.png").size == (10, 10)
    assert not (out / "nojson").exists()


# ---- step 7 -----------------------------------------------------------------
def test_step7_folder(tmp_path):
    folder = tmp_path / "page"
    folder.mkdir()
    for n in (1, 2, 10):
        Image.new("RGB", (20, 10), "white").save(folder / f"{n}.png")
    (folder / "notes.txt").write_text("ignored")
    sizes = []

    def fake_ocr(img):
        sizes.append(img.size)
        if len(sizes) == 2:
            raise RuntimeError("boom")
        return f"w{len(sizes)}"

    log = tmp_path / "logs.txt"
    assert step7.process_folder(folder, fake_ocr, 5, log) == 2
    assert sizes[0] == (30, 20)  # 20x10 plus 5px padding on each side
    assert (folder / "aligned_text.txt").read_text(encoding="utf-8") == "1.png : w1\n10.png : w3\n"
    assert "2.png" in log.read_text()
