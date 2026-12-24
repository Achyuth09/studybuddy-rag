"""Per-user cloud semantic cache: fingerprint, tags, and invalidation."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from rag_pipeline.types import Answer


class _SessionCM:
    def __init__(self, rows):
        self._rows = rows

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def scalars(self, _stmt):
        return self._rows

    def commit(self):
        return None

    def add(self, _row):
        return None


class CloudCacheTest(unittest.TestCase):
    def test_skips_lookup_when_tags_are_set(self) -> None:
        from rag_pipeline.cloud.cache import lookup_cache

        self.assertIsNone(lookup_cache("user-a", "What is MORTIS?", ["paper"]))

    def test_hit_requires_matching_library_fingerprint(self) -> None:
        embedding = [1.0, 0.0, 0.0]
        row = SimpleNamespace(
            question="What is MORTIS?",
            answer_text="MORTIS is a KV-cache manager.",
            hits_json={
                "fingerprint": "doc-a:3:notes.pdf",
                "embedding": embedding,
                "hits": [
                    {
                        "score": 1.0,
                        "chunk": {
                            "id": "c0",
                            "document_id": "doc",
                            "file_name": "notes.pdf",
                            "page": 1,
                            "text": "MORTIS manages KV-cache.",
                            "index": 0,
                            "kind": "text",
                            "tags": [],
                        },
                    }
                ],
            },
        )
        session = _SessionCM([row])
        with (
            patch(
                "rag_pipeline.cloud.cache.embed_query",
                return_value=embedding,
            ),
            patch("rag_pipeline.cloud.cache.get_session", return_value=session),
            patch(
                "rag_pipeline.cloud.cache.library_fingerprint",
                return_value="doc-a:3:notes.pdf",
            ),
        ):
            from rag_pipeline.cloud.cache import lookup_cache

            hit = lookup_cache("user-a", "What is MORTIS?", None)
            self.assertIsNotNone(hit)
            assert hit is not None
            self.assertEqual(hit.source, "cache")
            self.assertEqual(hit.text, "MORTIS is a KV-cache manager.")

        with (
            patch(
                "rag_pipeline.cloud.cache.embed_query",
                return_value=embedding,
            ),
            patch("rag_pipeline.cloud.cache.get_session", return_value=session),
            patch(
                "rag_pipeline.cloud.cache.library_fingerprint",
                return_value="doc-b:9:other.pdf",
            ),
        ):
            from rag_pipeline.cloud.cache import lookup_cache

            self.assertIsNone(lookup_cache("user-a", "What is MORTIS?", None))

    def test_invalidate_clears_that_user_only(self) -> None:
        cleared: list[str] = []

        def fake_clear(session, user_id):
            cleared.append(user_id)

        with (
            patch("rag_pipeline.cloud.cache.get_session", return_value=_SessionCM([])),
            patch("rag_pipeline.cloud.db.clear_user_cache", side_effect=fake_clear),
        ):
            from rag_pipeline.cloud.cache import invalidate_user_cache

            invalidate_user_cache("user-a")

        self.assertEqual(cleared, ["user-a"])

    def test_store_skips_abstain(self) -> None:
        from rag_pipeline.cloud.cache import store_cache

        with patch("rag_pipeline.cloud.cache.get_session") as session:
            store_cache(
                "user-a",
                "What is my education?",
                Answer(
                    question="What is my education?",
                    text="I don't know based on your documents.",
                    hits=[],
                    source="rag",
                ),
                None,
            )
            session.assert_not_called()


class CloudCacheEmbeddingShapeTest(unittest.TestCase):
    def test_mismatched_embedding_size_is_ignored(self) -> None:
        row = SimpleNamespace(
            question="What is MORTIS?",
            answer_text="cached",
            hits_json={
                "fingerprint": "fp",
                "embedding": [1.0, 0.0],
                "hits": [],
            },
        )
        with (
            patch(
                "rag_pipeline.cloud.cache.embed_query",
                return_value=np.asarray([1.0, 0.0, 0.0], dtype=np.float32).tolist(),
            ),
            patch(
                "rag_pipeline.cloud.cache.get_session",
                return_value=_SessionCM([row]),
            ),
            patch(
                "rag_pipeline.cloud.cache.library_fingerprint",
                return_value="fp",
            ),
        ):
            from rag_pipeline.cloud.cache import lookup_cache

            self.assertIsNone(lookup_cache("user-a", "What is MORTIS?", None))


if __name__ == "__main__":
    unittest.main()
