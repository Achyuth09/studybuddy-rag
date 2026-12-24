"""Parse each PDF page into ordered text / table / image blocks.

Page walk (StudyBuddy STEP 1b):
1. Collect layout units (PyMuPDF dict + pdfplumber tables + XObject images)
2. Sort by Y (top → bottom)
3. IMAGE → PNG on disk + caption text (atomic)
4. TABLE → Markdown (atomic)
5. TEXT → stays as text blocks for the text buffer in the chunker
"""

from __future__ import annotations

import gc
import re
from pathlib import Path

import pymupdf as fitz

from rag_pipeline.extract.captioning import caption_image
from rag_pipeline.runtime import low_memory_mode
from rag_pipeline.types import Block, Page

_CAPTION_RE = re.compile(r"^(fig(?:ure)?|table)\s*[\.:]?\s*\d+", re.IGNORECASE)


def extract_pdf_pages(path: Path, images_dir: Path) -> tuple[Page, ...]:
    """Build ordered layout blocks for every page that has content."""
    images_dir.mkdir(parents=True, exist_ok=True)
    pages: list[Page] = []
    low_mem = low_memory_mode()
    with fitz.open(path) as doc:
        plumber = None
        if not low_mem:
            import pdfplumber

            plumber = pdfplumber.open(path)
        try:
            for page_index in range(doc.page_count):
                page_number = page_index + 1
                fitz_page = doc[page_index]
                plumber_page = None if plumber is None else plumber.pages[page_index]
                blocks = _page_blocks(
                    doc=doc,
                    fitz_page=fitz_page,
                    plumber_page=plumber_page,
                    page_number=page_number,
                    doc_stem=path.stem,
                    images_dir=images_dir,
                )
                if blocks:
                    pages.append(Page(number=page_number, blocks=tuple(blocks)))
                if low_mem:
                    gc.collect()
        finally:
            if plumber is not None:
                plumber.close()
    return tuple(pages)


def _page_blocks(
    doc: fitz.Document,
    fitz_page: fitz.Page,
    plumber_page,
    page_number: int,
    doc_stem: str,
    images_dir: Path,
) -> list[Block]:
    # pdfplumber keeps the whole PDF in RAM; skip tables on 512MB hosts.
    table_blocks = [] if plumber_page is None else _table_blocks(plumber_page, page_number)
    occupied = [block.bbox for block in table_blocks if block.bbox]

    # Raw text from dict — used both as TEXT blocks and for caption sniffing.
    text_blocks = _text_blocks(fitz_page, page_number, occupied)
    # OCR + image decode blow past Render free (512MB); text/tables still ingest.
    if low_memory_mode():
        image_blocks: list[Block] = []
    else:
        image_blocks = _image_blocks(
            doc=doc,
            fitz_page=fitz_page,
            page_number=page_number,
            doc_stem=doc_stem,
            images_dir=images_dir,
            text_blocks=text_blocks,
        )

    # Drop text that sits inside an image (often labels already covered by caption).
    image_boxes = [block.bbox for block in image_blocks if block.bbox]
    text_blocks = [
        block
        for block in text_blocks
        if block.bbox is None or not _mostly_inside(block.bbox, image_boxes, threshold=0.5)
    ]

    combined = table_blocks + image_blocks + text_blocks
    combined.sort(
        key=lambda block: (
            block.bbox[1] if block.bbox else 0.0,
            block.bbox[0] if block.bbox else 0.0,
        )
    )
    return [block for block in combined if block.text.strip()]


def _table_blocks(plumber_page, page_number: int) -> list[Block]:
    blocks: list[Block] = []
    try:
        found = plumber_page.find_tables() or []
    except Exception:
        found = []

    for table in found:
        rows = table.extract() or []
        markdown = _rows_to_markdown(rows)
        if not markdown.strip():
            continue
        bbox = tuple(float(v) for v in table.bbox)
        blocks.append(
            Block(
                kind="table",
                page=page_number,
                text=markdown,
                bbox=bbox,
            )
        )
    return blocks


def _rows_to_markdown(rows: list) -> str:
    cleaned: list[list[str]] = []
    for row in rows:
        cells = [("" if cell is None else str(cell).replace("\n", " ").strip()) for cell in row]
        if any(cells):
            cleaned.append(cells)
    if not cleaned:
        return ""

    width = max(len(row) for row in cleaned)
    normalized = [row + [""] * (width - len(row)) for row in cleaned]
    header = normalized[0]
    body = normalized[1:] or [[""] * width]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in body:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _image_blocks(
    doc: fitz.Document,
    fitz_page: fitz.Page,
    page_number: int,
    doc_stem: str,
    images_dir: Path,
    text_blocks: list[Block],
) -> list[Block]:
    blocks: list[Block] = []
    seen_xrefs: set[int] = set()

    for image_info in fitz_page.get_images(full=True):
        xref = image_info[0]
        if xref in seen_xrefs:
            continue
        seen_xrefs.add(xref)

        try:
            rects = fitz_page.get_image_rects(xref)
        except Exception:
            rects = []
        if not rects:
            continue

        png_path = _save_image_png(doc, xref, images_dir, doc_stem, page_number, len(blocks))
        if png_path is None:
            continue

        for rect in rects:
            bbox = (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))
            if (bbox[2] - bbox[0]) < 40 or (bbox[3] - bbox[1]) < 40:
                continue
            pdf_caption = _find_caption_below(bbox, text_blocks)
            caption = caption_image(png_path, pdf_caption)
            blocks.append(
                Block(
                    kind="image",
                    page=page_number,
                    text=caption,
                    bbox=bbox,
                    image_path=str(png_path),
                )
            )
    return blocks


def _save_image_png(
    doc: fitz.Document,
    xref: int,
    images_dir: Path,
    doc_stem: str,
    page_number: int,
    index: int,
) -> Path | None:
    try:
        extracted = doc.extract_image(xref)
    except Exception:
        return None
    image_bytes = extracted.get("image")
    if not image_bytes:
        return None

    out = images_dir / f"{doc_stem}_p{page_number}_{index}.png"
    # Normalize to PNG via pixmap when possible for a stable on-disk format.
    try:
        pix = fitz.Pixmap(doc, xref)
        if pix.n >= 5:  # CMYK etc.
            pix = fitz.Pixmap(fitz.csRGB, pix)
        pix.save(out)
    except Exception:
        out.write_bytes(image_bytes)
    return out


def _find_caption_below(
    image_bbox: tuple[float, float, float, float],
    text_blocks: list[Block],
) -> str | None:
    """Prefer 'Figure/Table N:' lines; else nearest short text under the image."""
    _, _, _, image_bottom = image_bbox
    best: Block | None = None
    best_gap = 90.0
    for text in text_blocks:
        if text.bbox is None:
            continue
        gap = text.bbox[1] - image_bottom
        if gap < -2 or gap > 90:
            continue
        first_line = text.text.splitlines()[0].strip()
        if _CAPTION_RE.match(first_line):
            return text.text.strip()
        if gap < best_gap:
            best = text
            best_gap = gap
    if best is not None and len(best.text) <= 300:
        return best.text.strip()
    return None


def _text_blocks(
    fitz_page: fitz.Page,
    page_number: int,
    occupied: list[tuple[float, float, float, float]],
) -> list[Block]:
    blocks: list[Block] = []
    payload = fitz_page.get_text("dict")
    for raw in payload.get("blocks", []):
        if raw.get("type") != 0:
            continue
        bbox = tuple(float(v) for v in raw["bbox"])
        if _mostly_inside(bbox, occupied):
            continue
        lines: list[str] = []
        for line in raw.get("lines", []):
            spans = [span.get("text", "") for span in line.get("spans", [])]
            line_text = "".join(spans).strip()
            if line_text:
                lines.append(line_text)
        text = "\n".join(lines).strip()
        if text:
            blocks.append(Block(kind="text", page=page_number, text=text, bbox=bbox))
    return blocks


def _mostly_inside(
    bbox: tuple[float, float, float, float],
    regions: list[tuple[float, float, float, float]],
    threshold: float = 0.6,
) -> bool:
    area = _area(bbox)
    if area <= 0 or not regions:
        return False
    for region in regions:
        if _overlap_area(bbox, region) / area >= threshold:
            return True
    return False


def _area(bbox: tuple[float, float, float, float]) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def _overlap_area(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)
