"""Turn an image into text so MiniLM can embed it (not the pixels).

Uses PDF caption text + local OCR. No vision API for now.
"""

from __future__ import annotations

from pathlib import Path

_ocr_engine = None


def caption_image(image_path: Path, pdf_caption: str | None = None) -> str:
    """Build embeddable image text from caption and OCR."""
    parts: list[str] = []
    if pdf_caption and pdf_caption.strip():
        parts.append(pdf_caption.strip())

    ocr_text = _ocr_image(image_path)
    if ocr_text:
        parts.append(f"OCR: {ocr_text}")

    if not parts:
        return f"[Image: {image_path.name}]"
    return "\n".join(parts)


def _ocr_image(image_path: Path) -> str:
    """Local OCR. Prefers RapidOCR (pip-only); falls back to pytesseract."""
    text = _ocr_rapid(image_path)
    if text:
        return text
    return _ocr_tesseract(image_path)


def _ocr_rapid(image_path: Path) -> str:
    global _ocr_engine
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        return ""

    try:
        if _ocr_engine is None:
            _ocr_engine = RapidOCR()
        result, _ = _ocr_engine(str(image_path))
    except Exception:
        return ""

    if not result:
        return ""
    lines = [row[1] for row in result if len(row) > 1 and str(row[1]).strip()]
    return " ".join(lines).strip()


def _ocr_tesseract(image_path: Path) -> str:
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return ""

    try:
        return (pytesseract.image_to_string(Image.open(image_path)) or "").strip()
    except Exception:
        return ""
