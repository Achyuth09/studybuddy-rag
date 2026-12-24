"""Request IDs are returned on HTTP responses and reject unsafe inbound values."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from rag_pipeline.obs import set_request_id
from rag_pipeline.web.app import create_app


class RequestIdTest(unittest.TestCase):
    def setUp(self) -> None:
        os.environ["STUDYBUDDY_STORAGE"] = "local"
        os.environ.pop("PORT", None)

    def test_echoes_safe_request_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = TestClient(create_app(users_root=Path(tmp) / "users"))
            res = client.get("/", headers={"X-Request-ID": "abc-123"})
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.headers.get("X-Request-ID"), "abc-123")

    def test_replaces_unsafe_request_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = TestClient(create_app(users_root=Path(tmp) / "users"))
            res = client.get("/", headers={"X-Request-ID": "bad id\nsecret"})
            self.assertEqual(res.status_code, 200)
            rid = res.headers.get("X-Request-ID") or ""
            self.assertNotEqual(rid, "bad id\nsecret")
            self.assertRegex(rid, r"^[A-Za-z0-9._-]{1,64}$")

    def test_set_request_id_generates_when_empty(self) -> None:
        rid = set_request_id("")
        self.assertRegex(rid, r"^[a-f0-9]{12}$")


if __name__ == "__main__":
    unittest.main()
