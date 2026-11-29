"""BM25 lexical path ranks exact keywords above unrelated text."""

import tempfile
import unittest
from pathlib import Path

from rag_pipeline.pipeline import run_ingest
from rag_pipeline.retrieve import hybrid_search


class Bm25HybridTest(unittest.TestCase):
    def test_keyword_query_prefers_matching_chunk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            # Need 3+ docs: rank_bm25's IDF is 0 when N=2 and df=1.
            (raw / "a.txt").write_text(
                "Zebra xylophone completely unrelated filler text. " * 30,
                encoding="utf-8",
            )
            (raw / "b.txt").write_text(
                "MORTIS schedules KV-cache retention for agent programs. " * 30,
                encoding="utf-8",
            )
            (raw / "c.txt").write_text(
                "Unrelated gardening notes about soil and sunlight. " * 30,
                encoding="utf-8",
            )
            index_dir = root / "index"
            run_ingest(raw, index_dir, images_dir=root / "images")
            hits = hybrid_search(index_dir, "MORTIS KV-cache")
            self.assertGreaterEqual(len(hits), 1)
            self.assertIn("MORTIS", hits[0].chunk.text)
            self.assertGreater(hits[0].sparse_score or 0.0, 0.0)


if __name__ == "__main__":
    unittest.main()
