"""Chunk layout blocks: tables/images stay whole; text respects headings."""

from __future__ import annotations

import re

from rag_pipeline.types import Block, Chunk, Document, Page

TOKENIZER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_TOKENS = 500
CHUNK_OVERLAP = 50

# Section boundaries — never merge text across these inside a page.
# Includes resume/CV headings so EDUCATION is not stuck under PROJECTS.
_HEADING_RE = re.compile(
    r"^(abstract|references|introduction|conclusion|related work|"
    r"acknowledg(?:e)?ments|appendix|"
    r"education|experience|work experience|employment|projects|"
    r"technical projects|skills|technical skills|summary|objective|"
    r"certifications?|awards|publications|"
    r"\d+(?:\.\d+)*\.?\s+\S+)",
    re.IGNORECASE,
)

_tokenizer = None


def split_documents(documents: list[Document]) -> list[Chunk]:
    """Turn blocks into retrieval chunks without splitting tables/images."""
    chunks: list[Chunk] = []
    for document in documents:
        for page in document.pages:
            chunks.extend(_split_page(document, page, start_index=len(chunks)))
    return chunks


class _OnnxTokenizer:
    """tokenizers.Tokenizer — same MiniLM vocab, no transformers/torch import."""

    def __init__(self) -> None:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        path = hf_hub_download(TOKENIZER_NAME, "tokenizer.json")
        self._tok = Tokenizer.from_file(path)
        self._tok.no_padding()
        self._tok.no_truncation()
        self.model_max_length = 512

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self._tok.encode(text, add_special_tokens=add_special_tokens).ids

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = True,
    ) -> dict[str, list[tuple[int, int]]]:
        encoded = self._tok.encode(text, add_special_tokens=add_special_tokens)
        return {"offset_mapping": list(encoded.offsets)}


def _tokenizer_singleton():
    global _tokenizer
    if _tokenizer is None:
        from rag_pipeline.runtime import low_memory_mode

        if low_memory_mode():
            _tokenizer = _OnnxTokenizer()
        else:
            from transformers import AutoTokenizer

            _tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    return _tokenizer


def _split_page(document: Document, page: Page, start_index: int) -> list[Chunk]:
    pieces: list[Chunk] = []
    local = 0

    def add(kind: str, text: str) -> None:
        nonlocal local
        text = text.strip()
        if not text:
            return
        index = start_index + local
        pieces.append(
            Chunk(
                id=f"{document.id}:{index}",
                document_id=document.id,
                file_name=document.file_name,
                page=page.number,
                text=text,
                index=index,
                kind=kind,
                tags=document.tags,
            )
        )
        local += 1

    # Atomic units first as encountered; plain text is buffered until page end
    # so we never split tables/images and never merge them into text windows.
    text_buffer: list[Block] = []
    for block in page.blocks:
        if block.kind in {"table", "image"}:
            add(block.kind, block.text)
        else:
            text_buffer.append(block)

    if text_buffer:
        for section in _sections_from_text_blocks(text_buffer):
            for part in _pack_section(section):
                add("text", part)
    return pieces


def _sections_from_text_blocks(blocks: list[Block]) -> list[str]:
    """Split plain text on headings; keep heading with the section that follows."""
    sections: list[str] = []
    current: list[str] = []
    for block in blocks:
        lines = block.text.splitlines() or [block.text]
        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
            if _is_heading(stripped) and current:
                sections.append("\n".join(current).strip())
                current = [stripped]
            else:
                current.append(stripped)
    if current:
        sections.append("\n".join(current).strip())
    return [section for section in sections if section]


def _is_heading(line: str) -> bool:
    if len(line) > 120:
        return False
    return bool(_HEADING_RE.match(line))


def _pack_section(section: str) -> list[str]:
    """Pack one section into ~500-token windows with overlap; never leave the section."""
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", section) if part.strip()]
    if not paragraphs:
        paragraphs = [section]

    packed: list[str] = []
    current: list[str] = []

    def join(parts: list[str]) -> str:
        return "\n\n".join(parts).strip()

    for paragraph in paragraphs:
        if _token_count(paragraph) > CHUNK_TOKENS:
            if current:
                packed.append(join(current))
                current = []
            packed.extend(_window_tokens(paragraph))
            continue

        trial_parts = current + [paragraph]
        if current and _token_count(join(trial_parts)) > CHUNK_TOKENS:
            packed.append(join(current))
            overlap = _tail_tokens(packed[-1], CHUNK_OVERLAP)
            current = [overlap, paragraph] if overlap else [paragraph]
            if _token_count(join(current)) > CHUNK_TOKENS:
                current = [paragraph]
        else:
            current.append(paragraph)

    if current:
        packed.append(join(current))
    return packed


def _token_count(text: str) -> int:
    tokenizer = _tokenizer_singleton()
    previous_max = tokenizer.model_max_length
    tokenizer.model_max_length = 10_000_000
    try:
        return len(tokenizer.encode(text, add_special_tokens=False))
    finally:
        tokenizer.model_max_length = previous_max


def _tail_tokens(text: str, n_tokens: int) -> str:
    tokenizer = _tokenizer_singleton()
    previous_max = tokenizer.model_max_length
    tokenizer.model_max_length = 10_000_000
    try:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    finally:
        tokenizer.model_max_length = previous_max
    offsets = encoded["offset_mapping"]
    if not offsets:
        return ""
    start = max(0, len(offsets) - n_tokens)
    return text[offsets[start][0] :].strip()


def _window_tokens(text: str) -> list[str]:
    """Fallback for a single oversized paragraph: token windows inside it only."""
    tokenizer = _tokenizer_singleton()
    previous_max = tokenizer.model_max_length
    tokenizer.model_max_length = 10_000_000
    try:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    finally:
        tokenizer.model_max_length = previous_max
    offsets = encoded["offset_mapping"]
    if not offsets:
        return [text]
    step = max(CHUNK_TOKENS - CHUNK_OVERLAP, 1)
    parts: list[str] = []
    start = 0
    while start < len(offsets):
        end = min(start + CHUNK_TOKENS, len(offsets))
        piece = text[offsets[start][0] : offsets[end - 1][1]].strip()
        if piece:
            parts.append(piece)
        if end >= len(offsets):
            break
        start += step
    return parts
