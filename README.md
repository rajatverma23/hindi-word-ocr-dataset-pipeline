# Hindi word-level OCR data pipeline (ICPR)

Scripts for building a word-level OCR dataset of Hindi text from scanned books on the
[Internet Archive](https://archive.org). The pipeline downloads books, cuts out single pages,
detects every word with [docTR](https://github.com/mindee/doctr), crops each word into its own
image and finally re-labels each crop with [surya OCR](https://github.com/VikParuchuri/surya).

```
archive.org ──► 1 download ──► 2 filter ──► 3 split ──► 4 PDF→PNG ──► 5 word boxes ──► 6 crop words ──► 7 re-label
                 PDFs           short PDFs    pages       page images   (docTR, JSON)    word images      (surya, txt)
```

## Steps

| Step | Script | Reads | Writes (default, under `workspace/`) |
|------|--------|-------|--------------------------------------|
| 1 | [`step_1_archive_books_bulk_download.py`](scripts/step_1_archive_books_bulk_download.py) | archive.org | `01_extracted_pdfs/<id>_extracted.pdf` (pages 21–27 of each book) |
| 2 | [`step_2_no_of_pages_filtering.py`](scripts/step_2_no_of_pages_filtering.py) | `01_extracted_pdfs/` | deletes PDFs with fewer than 7 pages (dry run unless `--delete`) |
| 3 | [`step_3_extracting_page_from_pdfs.py`](scripts/step_3_extracting_page_from_pdfs.py) | `01_extracted_pdfs/` | `03_page_pdfs/<stem>_p<N>.pdf` (pages 1–6, one page per PDF) |
| 4 | [`step_4_bulk_pdf_to_png.py`](scripts/step_4_bulk_pdf_to_png.py) | `03_page_pdfs/` | `04_page_images/<stem>.png` (300 dpi) |
| 5 | [`step_5_image_bounding_box_json_creator_using_doctr.py`](scripts/step_5_image_bounding_box_json_creator_using_doctr.py) | `04_page_images/` | `05_bounding_boxes/<stem>.json` (labelme format, one rectangle per word) |
| 6 | [`step_6_cropped_image_creator.py`](scripts/step_6_cropped_image_creator.py) | `04_page_images/`, `05_bounding_boxes/` | `06_cropped_words/<stem>/1.png, 2.png, …` |
| 7 | [`step_7_alignment_of_cropped_images.py`](scripts/step_7_alignment_of_cropped_images.py) | `06_cropped_words/` | `06_cropped_words/<stem>/aligned_text.txt` (`<crop> : <text>` per line) |

Every script has `--help`, and every input/output folder can be changed with a flag.

## Installation

Python 3.9+ and the poppler tools (needed by step 4):

```bash
brew install poppler            # macOS
sudo apt install poppler-utils  # Debian / Ubuntu
```

Steps 5 and 7 depend on large, conflicting ML stacks (TensorFlow vs. PyTorch), so use a
separate virtual environment for each:

| Steps | Requirements file | Notes |
|-------|-------------------|-------|
| 1, 2, 3, 4, 6 | [`requirements.txt`](requirements.txt) | lightweight |
| 5 | [`requirements-doctr.txt`](requirements-doctr.txt) | docTR with TensorFlow, Python 3.9–3.11 |
| 7 | [`requirements-surya.txt`](requirements-surya.txt) | `surya-ocr` 0.4.x (the script uses an API that newer releases removed); GPU recommended |

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run the scripts from the repository root, in order:

```bash
python scripts/step_1_archive_books_bulk_download.py --num-books 100
python scripts/step_2_no_of_pages_filtering.py            # dry run: lists what would be removed
python scripts/step_2_no_of_pages_filtering.py --delete   # actually removes them
python scripts/step_3_extracting_page_from_pdfs.py        # pages 1..6 of every PDF
python scripts/step_4_bulk_pdf_to_png.py

# in the docTR environment
python scripts/step_5_image_bounding_box_json_creator_using_doctr.py

python scripts/step_6_cropped_image_creator.py

# in the surya environment
python scripts/step_7_alignment_of_cropped_images.py --gpu 0
```

### Useful options

- **Step 1**: `--pages 21 22 23` (0-indexed pages to keep), `--seed 42` (reproducible sampling),
  `--log-file` (which identifiers to skip), `--query` (archive.org search query).
- **Step 2**: `--min-pages 7`, `--delete`.
- **Step 3**: `--pages 1 2 3` (1-based).
- **Step 4**: `--dpi 300`.
- **Step 5**: `--gpu-index 0` to pin one GPU.
- **Step 7**: `--langs hi sa`, `--padding 400`, `--gpu 0`, `--overwrite`. Page folders that already
  contain an `aligned_text.txt` are skipped, so an interrupted run can simply be restarted.
  Failed crops are listed in `06_cropped_words/logs.txt`.

## Avoiding duplicate books

[`data/processed_identifiers.txt`](data/processed_identifiers.txt) lists the 8,117 archive.org
identifiers that were already processed for the original dataset. Step 1 reads it by default and
appends every new book, so it never downloads the same book twice. Pass `--log-file` to use a
different list.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests cover the helpers of every step without needing a network, a GPU, docTR or surya.

## Notes on reproducibility

These scripts were cleaned up from the notebooks that produced the original dataset. Behaviour is
the same except for the following deliberate changes:

- Step 3 no longer deletes the extracted page from its input PDF (the old script had to be re-run
  once per page); it now writes pages 1–6 in a single run and leaves the input untouched.
- Step 7 joins multiple text lines found in one crop with a space (the old script silently kept only
  the last line), writes the output sorted by crop number and overwrites `aligned_text.txt`
  instead of appending to it.
- Step 5 writes the Hindi labels as UTF-8 instead of `\uXXXX` escapes and clamps boxes that lie
  outside the page to the page border.
- Step 2 is a dry run unless `--delete` is given.

Step 7 uses `hi` and `sa` (Hindi and Sanskrit) as surya languages, which is what the original run
used in practice.

## Licenses and data

- The code in this repository is released under the [MIT License](LICENSE).
- docTR is licensed under Apache-2.0. surya's code is GPL-3.0 and its model weights have their own
  license terms; check them before redistributing models or using the output commercially.
- The books come from the Internet Archive and can have different copyright statuses. This
  repository only contains code and a list of identifiers, not book content. Check the rights of
  each item before redistributing page images or crops.
