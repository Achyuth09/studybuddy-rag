"""Package imports and stage entrypoints stay wired."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rag_pipeline.answer.generate import generate_answer
from rag_pipeline.chunk import split_documents
from rag_pipeline.extract import extract_documents
from rag_pipeline.pipeline import format_citation
from rag_pipeline.retrieve import hybrid_search
from rag_pipeline.types import Chunk, Hit


class StructureTest(unittest.TestCase):
    def test_extract_keeps_page_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "note.txt"
            path.write_text("hybrid search mixes dense and sparse scores.", encoding="utf-8")
            docs = extract_documents(path, images_dir=Path(tmp) / "images")
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].file_name, "note.txt")
        self.assertEqual(docs[0].pages[0].number, 1)
        self.assertEqual(docs[0].pages[0].blocks[0].kind, "text")
        self.assertIn("hybrid search", docs[0].text)

    def test_heading_aware_text_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lecture.txt"
            path.write_text(
                "1. Intro\n"
                + ("KV cache stores attention keys and values. " * 40)
                + "\n\n2. Method\n"
                + ("Scheduling keeps reusable heads resident. " * 40),
                encoding="utf-8",
            )
            docs = extract_documents(path, images_dir=Path(tmp) / "images")
        chunks = split_documents(docs)
        self.assertTrue(all(chunk.kind == "text" for chunk in chunks))
        self.assertTrue(any("1. Intro" in chunk.text for chunk in chunks))
        self.assertTrue(any("2. Method" in chunk.text for chunk in chunks))
        self.assertFalse(
            any("1. Intro" in chunk.text and "2. Method" in chunk.text for chunk in chunks)
        )

    def test_citation_includes_kind(self) -> None:
        self.assertEqual(
            format_citation("notes.pdf", 7, "table"),
            "[notes.pdf - p.7 - TABLE]",
        )
        self.assertEqual(
            format_citation("notes.pdf", 7, "image"),
            "[notes.pdf - p.7 - IMAGE]",
        )

    def test_hybrid_search_returns_hits_with_pages(self) -> None:
        index = Path("data/index")
        if not (index / "chunks.json").exists():
            self.skipTest("main index not built yet")
        hits = hybrid_search(index, "What is MORTIS KV-cache management?")
        self.assertGreaterEqual(len(hits), 1)
        self.assertTrue(hits[0].chunk.text)
        self.assertTrue(hits[0].chunk.file_name)
        self.assertGreaterEqual(hits[0].chunk.page, 1)

    def test_answer_stub_without_openai_key(self) -> None:
        hits = [
            Hit(
                chunk=Chunk(
                    id="c0",
                    document_id="doc",
                    file_name="notes.pdf",
                    page=3,
                    text="MORTIS manages KV-cache with compiler guidance.",
                    index=0,
                    kind="text",
                ),
                score=1.0,
            )
        ]
        no_keys = {
            "OPENAI_API_KEY": "",
            "GEMINI_API_KEY": "",
            "OPENROUTER_API_KEY": "",
            "ANTHROPIC_API_KEY": "",
        }
        with patch.dict(os.environ, no_keys, clear=False):
            with patch("rag_pipeline.answer.generate.load_env"):
                answer = generate_answer("What is MORTIS?", hits)
        self.assertIn("Retrieved chunks", answer.text)
        self.assertIn("notes.pdf", answer.text)

    def test_eval_cases_load(self) -> None:
        from rag_pipeline.evals.runner import load_cases

        mortis = load_cases(Path("evals/cases/mortis"))
        self.assertGreaterEqual(len(mortis), 10)
        self.assertTrue(mortis[0].question)
        resume = load_cases(Path("evals/cases/resume"))
        self.assertGreaterEqual(len(resume), 3)


if __name__ == "__main__":
    unittest.main()
