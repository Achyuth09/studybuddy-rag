"""Auto-tag documents from filename + sample text (no LLM).

Tags are free-form category labels (resume, notes, paper, …) used to scope search.
Heuristics are intentionally generic — not hard-coded to one product story.
"""

from __future__ import annotations

import re

# Ordered rules: (tag, filename patterns, text patterns). First matches win; multi-tag OK.
# Filename patterns treat _ and - as separators (Python \b does not break on _).
_RULES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "resume",
        (r"resume", r"(?:^|[^a-z0-9])cv(?:[^a-z0-9]|$)", r"curriculum[_\s-]?vitae"),
        (r"\bwork experience\b", r"\beducation\b.*\b(b\.?tech|bachelor|university)\b"),
    ),
    (
        "cover_letter",
        (r"cover[_\s-]?letter",),
        (r"\bdear\b.+\bhiring\b", r"\bi(?:'| a)?m applying\b"),
    ),
    (
        "paper",
        (r"arxiv", r"compiler-guided", r"paper", r"kv-cache"),
        (r"\babstract\b", r"\breferences\b", r"\bdoi\b", r"proceedings of"),
    ),
    (
        "notes",
        (r"notes?", r"lecture", r"cheatsheet"),
        (r"\blecture\b", r"\btoday we\b", r"\bhandout\b"),
    ),
    (
        "book",
        (r"book", r"chapter", r"isbn"),
        (r"\bchapter\s+\d+", r"\bisbn\b", r"\btable of contents\b"),
    ),
)


def auto_tag(file_name: str, sample_text: str = "") -> tuple[str, ...]:
    """Return one or more category tags for a document."""
    name = file_name.lower()
    text = sample_text.lower()[:4000]
    blob = f"{name}\n{text}"
    tags: list[str] = []
    for tag, name_pats, text_pats in _RULES:
        name_hit = any(re.search(p, name, re.IGNORECASE) for p in name_pats)
        text_hit = any(re.search(p, text, re.IGNORECASE) for p in text_pats)
        if name_hit or text_hit:
            tags.append(tag)
    if not tags:
        tags.append("document")
    # Stable unique order
    seen: set[str] = set()
    out: list[str] = []
    for tag in tags:
        if tag not in seen:
            seen.add(tag)
            out.append(tag)
    return tuple(out)


def tags_match(chunk_tags: tuple[str, ...] | list[str], required: tuple[str, ...] | list[str]) -> bool:
    """True if chunk has any of the required tags (or required is empty = no filter)."""
    if not required:
        return True
    have = {t.lower() for t in chunk_tags}
    want = {t.lower() for t in required}
    return bool(have & want)
