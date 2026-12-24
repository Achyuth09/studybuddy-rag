"""Cloud hybrid query: Pinecone dense + Postgres BM25, mocked stores."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from rag_pipeline.types import Answer


def _row(**kwargs):
    defaults = {
        "document_id": "doc",
        "file_name": "notes.txt",
        "page": 1,
        "kind": "text",
        "tags": ["notes"],
        "chunk_index": 0,
    }
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


class _SessionCM:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class CloudHybridQueryTest(unittest.TestCase):
    def setUp(self) -> None:
        self._prev_low_memory = os.environ.get("STUDYBUDDY_LOW_MEMORY")
        os.environ["STUDYBUDDY_LOW_MEMORY"] = "1"

    def tearDown(self) -> None:
        if self._prev_low_memory is None:
            os.environ.pop("STUDYBUDDY_LOW_MEMORY", None)
        else:
            os.environ["STUDYBUDDY_LOW_MEMORY"] = self._prev_low_memory

    def test_bm25_recovers_keyword_chunk_missed_by_pinecone(self) -> None:
        rows = [
            _row(
                id="dense-hit",
                text="gardening soil sunlight compost " * 12,
                file_name="garden.txt",
            ),
            _row(
                id="keyword-hit",
                text="MORTIS KV-cache retention scheduler " * 12,
                file_name="mortis.txt",
            ),
        ]
        captured: dict = {}

        def fake_generate(question, hits):
            captured["hits"] = hits
            return Answer(question=question, text="from-hits", hits=hits)

        with (
            patch("rag_pipeline.cloud.pipeline.init_db"),
            patch("rag_pipeline.cloud.cache.lookup_cache", return_value=None),
            patch("rag_pipeline.cloud.cache.store_cache"),
            patch(
                "rag_pipeline.cloud.pipeline.embed_query",
                return_value=[0.1] * 384,
            ),
            patch(
                "rag_pipeline.cloud.pipeline.query_user",
                return_value=[{"id": "dense-hit", "score": 0.91}],
            ),
            patch("rag_pipeline.cloud.pipeline.get_session", return_value=_SessionCM()),
            patch("rag_pipeline.cloud.pipeline.list_ready_chunks", return_value=rows),
            patch(
                "rag_pipeline.cloud.pipeline.generate_answer",
                side_effect=fake_generate,
            ),
        ):
            from rag_pipeline.cloud.pipeline import cloud_query

            answer = cloud_query(user_id="user-a", question="MORTIS KV-cache")

        ids = [hit.chunk.id for hit in captured["hits"]]
        self.assertIn("keyword-hit", ids)
        self.assertEqual(answer.source, "rag")
        self.assertEqual(answer.text, "from-hits")

    def test_query_is_scoped_to_the_given_user(self) -> None:
        seen: dict = {}

        def fake_query(user_id, vector, top_k=5, tags=None):
            seen["pinecone_user"] = user_id
            return [{"id": "c1", "score": 0.8}]

        def fake_chunks(session, user_id):
            seen["postgres_user"] = user_id
            return [
                _row(id="c1", text="Amity University B.Tech education section"),
            ]

        with (
            patch("rag_pipeline.cloud.pipeline.init_db"),
            patch("rag_pipeline.cloud.cache.lookup_cache", return_value=None),
            patch("rag_pipeline.cloud.cache.store_cache"),
            patch(
                "rag_pipeline.cloud.pipeline.embed_query",
                return_value=[0.1] * 384,
            ),
            patch("rag_pipeline.cloud.pipeline.query_user", side_effect=fake_query),
            patch("rag_pipeline.cloud.pipeline.get_session", return_value=_SessionCM()),
            patch(
                "rag_pipeline.cloud.pipeline.list_ready_chunks",
                side_effect=fake_chunks,
            ),
            patch(
                "rag_pipeline.cloud.pipeline.generate_answer",
                return_value=Answer(question="q", text="ok", hits=[]),
            ),
        ):
            from rag_pipeline.cloud.pipeline import cloud_query

            cloud_query(user_id="guest_abc", question="education")

        self.assertEqual(seen["pinecone_user"], "guest_abc")
        self.assertEqual(seen["postgres_user"], "guest_abc")

    def test_cache_hit_skips_retrieval(self) -> None:
        cached = Answer(
            question="What is MORTIS?",
            text="cached",
            hits=[],
            source="cache",
        )
        with (
            patch("rag_pipeline.cloud.pipeline.init_db"),
            patch("rag_pipeline.cloud.cache.lookup_cache", return_value=cached),
            patch("rag_pipeline.cloud.pipeline.query_user") as pinecone,
            patch("rag_pipeline.cloud.pipeline.generate_answer") as gen,
        ):
            from rag_pipeline.cloud.pipeline import cloud_query

            answer = cloud_query(user_id="user-a", question="What is MORTIS?")

        self.assertEqual(answer.source, "cache")
        pinecone.assert_not_called()
        gen.assert_not_called()


class CloudLibraryStatusTest(unittest.TestCase):
    def test_library_shows_processing_and_failed_with_original_names(self) -> None:
        docs = [
            SimpleNamespace(
                file_name=".ingesting.11111111-1111-1111-1111-111111111111.resume.pdf",
                tags=[],
                status="processing",
                chunk_count=0,
                id="11111111-1111-1111-1111-111111111111",
            ),
            SimpleNamespace(
                file_name=".ingesting.22222222-2222-2222-2222-222222222222.notes.txt",
                tags=["notes"],
                status="failed",
                chunk_count=0,
                id="22222222-2222-2222-2222-222222222222",
            ),
            SimpleNamespace(
                file_name="ready.pdf",
                tags=["paper"],
                status="ready",
                chunk_count=4,
                id="ready-id",
            ),
        ]
        with (
            patch("rag_pipeline.cloud.pipeline.init_db"),
            patch("rag_pipeline.cloud.pipeline.get_session", return_value=_SessionCM()),
            patch("rag_pipeline.cloud.pipeline.list_documents", return_value=docs),
        ):
            from rag_pipeline.cloud.pipeline import cloud_library

            items = cloud_library("user-a")

        by_name = {item["file_name"]: item["status"] for item in items}
        self.assertEqual(by_name["resume.pdf"], "processing")
        self.assertEqual(by_name["notes.txt"], "failed")
        self.assertEqual(by_name["ready.pdf"], "ready")

    def test_display_file_name_strips_staging_prefix(self) -> None:
        from rag_pipeline.cloud.pipeline import display_file_name

        self.assertEqual(
            display_file_name(
                ".ingesting.aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee.My File.pdf"
            ),
            "My File.pdf",
        )
        self.assertEqual(display_file_name("plain.pdf"), "plain.pdf")


if __name__ == "__main__":
    unittest.main()
