"""Semantic cache returns near-duplicate questions without another RAG pass."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rag_pipeline.cache.semantic import SemanticCache
from rag_pipeline.pipeline import run_query
from rag_pipeline.types import Answer, Chunk, Hit


class SemanticCacheTest(unittest.TestCase):
    def test_lookup_hits_on_similar_question(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = SemanticCache(Path(tmp) / "cache.db")
            hits = [
                Hit(
                    chunk=Chunk(
                        id="c0",
                        document_id="doc",
                        file_name="notes.pdf",
                        page=1,
                        text="MORTIS manages KV-cache.",
                        index=0,
                    ),
                    score=1.0,
                )
            ]
            original = Answer(
                question="What is MORTIS?",
                text="MORTIS is a KV-cache manager.",
                hits=hits,
                source="rag",
            )
            cache.store("What is MORTIS?", original)

            cached = cache.lookup("What is MORTIS?")
            self.assertIsNotNone(cached)
            assert cached is not None
            self.assertEqual(cached.source, "cache")
            self.assertEqual(cached.text, original.text)

            similar = cache.lookup("What is MORTIS exactly?")
            self.assertIsNotNone(similar)
            assert similar is not None
            self.assertEqual(similar.source, "cache")

            # Extra ask appended → must NOT reuse the old answer.
            extended = cache.lookup(
                "What is MORTIS? can you prepare an introduction including this"
            )
            self.assertIsNone(extended)

    def test_run_query_uses_cache_on_second_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "cache.db"
            index_dir = Path("data/index")
            if not (index_dir / "chunks.json").exists():
                self.skipTest("main index not built yet")

            fake = Answer(
                question="q",
                text="cached-body-unique-marker",
                hits=[],
                source="rag",
            )
            with patch("rag_pipeline.pipeline.hybrid_search", return_value=[]):
                with patch("rag_pipeline.pipeline.generate_answer", return_value=fake) as gen:
                    first = run_query(index_dir, "Explain MORTIS briefly", cache_path=cache_path)
                    second = run_query(index_dir, "Explain MORTIS briefly", cache_path=cache_path)

            self.assertEqual(first.source, "rag")
            self.assertEqual(second.source, "cache")
            self.assertEqual(second.text, "cached-body-unique-marker")
            self.assertEqual(gen.call_count, 1)

    def test_does_not_store_abstain_answers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = SemanticCache(Path(tmp) / "cache.db")
            cache.store(
                "What is my education?",
                Answer(
                    question="What is my education?",
                    text="I don't know based on your documents.",
                    hits=[],
                    source="rag",
                ),
            )
            self.assertIsNone(cache.lookup("What is my education?"))

    def test_clear_drops_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = SemanticCache(Path(tmp) / "cache.db")
            cache.store(
                "What is MORTIS?",
                Answer(
                    question="What is MORTIS?",
                    text="A KV-cache system.",
                    hits=[],
                    source="rag",
                ),
            )
            self.assertIsNotNone(cache.lookup("What is MORTIS?"))
            cache.clear()
            self.assertIsNone(cache.lookup("What is MORTIS?"))


if __name__ == "__main__":
    unittest.main()
