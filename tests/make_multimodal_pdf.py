"""Build a tiny PDF with one lined table and one chart image + caption."""

from pathlib import Path

import pymupdf as fitz
from PIL import Image, ImageDraw


def build_multimodal_pdf(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)

    chart_path = path.with_suffix(".chart.png")
    _write_chart(chart_path)

    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 60), "Multimodal Study Notes", fontsize=16)

    # Lined table so pdfplumber can detect it.
    table = [
        ["Fruit", "Count"],
        ["Apple", "3"],
        ["Banana", "5"],
        ["Cherry", "8"],
    ]
    _draw_table(page, origin=(72, 100), col_widths=(150, 100), row_height=24, rows=table)

    page.insert_text((72, 230), "The table lists fruit inventory counts.", fontsize=11)

    image_rect = fitz.Rect(72, 280, 372, 480)
    page.insert_image(image_rect, filename=str(chart_path))
    page.insert_text(
        (72, 500),
        "Figure 1: Fruit counts rising from Apple (3) to Banana (5) to Cherry (8).",
        fontsize=11,
    )

    doc.save(path)
    doc.close()
    chart_path.unlink(missing_ok=True)
    return path


def _write_chart(path: Path) -> None:
    image = Image.new("RGB", (400, 280), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 40, 360, 240), outline="black", width=2)
    # Simple rising bars.
    bars = [(80, 180, 120, 240), (180, 140, 220, 240), (280, 80, 320, 240)]
    for bar in bars:
        draw.rectangle(bar, fill="#4C78A8")
    draw.text((70, 250), "Apple", fill="black")
    draw.text((170, 250), "Banana", fill="black")
    draw.text((270, 250), "Cherry", fill="black")
    image.save(path)


def _draw_table(page, origin, col_widths, row_height, rows) -> None:
    x0, y0 = origin
    cols = len(rows[0])
    table_width = sum(col_widths)
    table_height = row_height * len(rows)

    # Outer border + grid.
    page.draw_rect(fitz.Rect(x0, y0, x0 + table_width, y0 + table_height), color=(0, 0, 0), width=1)
    x = x0
    for width in col_widths[:-1]:
        x += width
        page.draw_line(fitz.Point(x, y0), fitz.Point(x, y0 + table_height), color=(0, 0, 0), width=1)
    for r in range(1, len(rows)):
        y = y0 + r * row_height
        page.draw_line(fitz.Point(x0, y), fitz.Point(x0 + table_width, y), color=(0, 0, 0), width=1)

    for r, row in enumerate(rows):
        x = x0
        for c in range(cols):
            page.insert_text(
                (x + 8, y0 + r * row_height + 16),
                row[c],
                fontsize=11,
            )
            x += col_widths[c]
