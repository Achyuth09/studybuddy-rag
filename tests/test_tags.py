"""Auto-tag heuristics."""

import unittest

from rag_pipeline.tags import auto_tag, tags_match


class AutoTagTest(unittest.TestCase):
    def test_resume_filename(self) -> None:
        tags = auto_tag("Achyuthananda_Mukkara_Resume_AI_Engineer.pdf", "")
        self.assertIn("resume", tags)

    def test_cover_letter_filename(self) -> None:
        tags = auto_tag("Cover_Letter_JuiceLabs.pdf", "")
        self.assertIn("cover_letter", tags)

    def test_paper_from_text(self) -> None:
        tags = auto_tag(
            "COMPILER-GUIDED KV-CACHE MANAGEMENT.pdf",
            "Abstract\nWe present MORTIS.\nReferences\n",
        )
        self.assertIn("paper", tags)

    def test_default_document(self) -> None:
        tags = auto_tag("misc_file.pdf", "hello world")
        self.assertEqual(tags, ("document",))

    def test_tags_match(self) -> None:
        self.assertTrue(tags_match(("resume",), ("resume", "notes")))
        self.assertFalse(tags_match(("paper",), ("resume",)))
        self.assertTrue(tags_match(("paper",), []))


if __name__ == "__main__":
    unittest.main()
