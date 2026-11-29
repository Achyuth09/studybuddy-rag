"""Incremental ingest keeps other files' chunks."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rag_pipeline.pipeline import run_ingest


class IncrementalIngestTest(unittest.TestCase):
    def test_second_file_keeps_first(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            uploads = root / "uploads"
            index = root / "index"
            images = root / "images"
            uploads.mkdir()

            a = uploads / "alpha.txt"
            b = uploads / "beta.txt"
            a.write_text("Alpha document mentions zebras only.", encoding="utf-8")
            b.write_text("Beta document mentions orchids only.", encoding="utf-8")

            first = run_ingest(a, index, images_dir=images, incremental=True)
            self.assertTrue(any("zebras" in c.text for c in first))
            self.assertFalse(any("orchids" in c.text for c in first))

            merged = run_ingest(b, index, images_dir=images, incremental=True)
            texts = " ".join(c.text for c in merged)
            self.assertIn("zebras", texts)
            self.assertIn("orchids", texts)
            names = {c.file_name for c in merged}
            self.assertEqual(names, {"alpha.txt", "beta.txt"})


if __name__ == "__main__":
    unittest.main()
