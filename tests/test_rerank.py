"""Cross-encoder re-rank keeps the clearly relevant chunk on top."""

import os
import unittest

from rag_pipeline.retrieve.rerank import rerank_hits
from rag_pipeline.types import Chunk, Hit


class RerankTest(unittest.TestCase):
    def test_rerank_prefers_answer_passage(self) -> None:
        previous = os.environ.get("STUDYBUDDY_LOW_MEMORY")
        os.environ["STUDYBUDDY_LOW_MEMORY"] = "0"
        try:
            self._assert_rerank()
        finally:
            if previous is None:
                os.environ.pop("STUDYBUDDY_LOW_MEMORY", None)
            else:
                os.environ["STUDYBUDDY_LOW_MEMORY"] = previous

    def _assert_rerank(self) -> None:
        question = "What is MORTIS used for?"
        hits = [
            Hit(
                chunk=Chunk(
                    id="noise",
                    document_id="doc",
                    file_name="notes.pdf",
                    page=1,
                    text="The weather today is sunny with light winds near the coast.",
                    index=0,
                ),
                score=0.9,
                dense_score=0.9,
                sparse_score=0.1,
            ),
            Hit(
                chunk=Chunk(
                    id="answer",
                    document_id="doc",
                    file_name="notes.pdf",
                    page=2,
                    text="MORTIS is a compiler-guided system for KV-cache management in LLM agent programs.",
                    index=1,
                ),
                score=0.2,
                dense_score=0.2,
                sparse_score=0.2,
            ),
        ]
        ranked = rerank_hits(question, hits, top_k=2)
        self.assertEqual(ranked[0].chunk.id, "answer")
        self.assertIsNotNone(ranked[0].rerank_score)
        self.assertGreater(ranked[0].rerank_score or 0.0, ranked[1].rerank_score or 0.0)


if __name__ == "__main__":
    unittest.main()
