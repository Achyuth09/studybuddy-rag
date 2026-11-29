"""FAISS HNSW is written as two local shards and used for dense search."""

import json
import tempfile
import unittest
from pathlib import Path

from rag_pipeline.pipeline import run_ingest
from rag_pipeline.retrieve import hybrid_search
from rag_pipeline.store.index import shard_for


class FaissShardTest(unittest.TestCase):
    def test_ingest_writes_two_shards_and_searches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            # Two docs -> can land on different shards via stable hashing.
            (raw / "alpha-notes.txt").write_text(
                "MORTIS improves KV-cache reuse with compiler guidance. " * 20,
                encoding="utf-8",
            )
            (raw / "beta-notes.txt").write_text(
                "Hybrid search mixes dense vectors and sparse keywords. " * 20,
                encoding="utf-8",
            )

            index_dir = root / "index"
            chunks = run_ingest(raw, index_dir, images_dir=root / "images")
            self.assertGreaterEqual(len(chunks), 2)

            meta = json.loads((index_dir / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["index_type"], "IndexHNSWFlat")
            self.assertEqual(meta["shard_count"], 2)

            shard_dirs = [index_dir / "shard_0", index_dir / "shard_1"]
            existing = [path for path in shard_dirs if (path / "index.faiss").exists()]
            self.assertGreaterEqual(len(existing), 1)

            used_shards = {shard_for(chunk.document_id) for chunk in chunks}
            for shard in used_shards:
                self.assertTrue((index_dir / f"shard_{shard}" / "index.faiss").exists())
                self.assertTrue((index_dir / f"shard_{shard}" / "ids.json").exists())

            hits = hybrid_search(index_dir, "How does MORTIS manage KV-cache?")
            self.assertGreaterEqual(len(hits), 1)
            self.assertTrue(hits[0].chunk.text)


if __name__ == "__main__":
    unittest.main()
