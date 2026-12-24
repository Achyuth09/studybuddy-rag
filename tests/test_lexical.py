"""Shared BM25 fusion can lift a keyword chunk even when dense score is 0."""

import unittest

import numpy as np

from rag_pipeline.retrieve.lexical import fuse_hybrid
from rag_pipeline.types import Chunk


class LexicalFusionTest(unittest.TestCase):
    def test_bm25_surfaces_keyword_chunk_without_dense_hit(self) -> None:
        chunks = [
            Chunk("a", "d1", "a.txt", 1, "gardening soil sunlight " * 20, 0),
            Chunk("b", "d2", "b.txt", 1, "MORTIS KV-cache retention scheduler " * 20, 0),
            Chunk("c", "d3", "c.txt", 1, "zebra xylophone unrelated filler " * 20, 0),
        ]
        dense = np.asarray([0.9, 0.0, 0.1], dtype=np.float32)
        hits = fuse_hybrid(chunks, dense, "MORTIS KV-cache")
        ids = [hit.chunk.id for hit in hits]
        self.assertIn("b", ids)
        keyword = next(hit for hit in hits if hit.chunk.id == "b")
        self.assertGreater(keyword.sparse_score or 0.0, 0.0)
