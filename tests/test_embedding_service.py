"""Optional HTTP route tests with fake encoders; no model loading or network."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load_service():
    spec = importlib.util.spec_from_file_location("reveal_embed_service", ROOT / "scripts/start_embed_server.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ServiceCliTests(unittest.TestCase):
    def test_help_does_not_load_models(self):
        p = subprocess.run([sys.executable, str(ROOT / "scripts/start_embed_server.py"), "--help"],
                           capture_output=True, text=True, timeout=30)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("--image-root", p.stdout)

    def test_remote_bind_requires_explicit_opt_in(self):
        p = subprocess.run([sys.executable, str(ROOT / "scripts/start_embed_server.py"),
                            "--bge-model", "unused", "--host", "0.0.0.0"],
                           capture_output=True, text=True, timeout=30)
        self.assertEqual(p.returncode, 2)
        self.assertIn("--allow-remote", p.stderr)


class ServiceRouteTests(unittest.TestCase):
    def setUp(self):
        try:
            from fastapi.testclient import TestClient
            import httpx
            import numpy as np
        except ImportError:
            self.skipTest("optional route tests require fastapi and httpx (no GPU dependencies)")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.allowed = Path(self.tmp.name) / "images"
        self.allowed.mkdir()
        self.image = self.allowed / "image.jpg"
        self.image.write_bytes(b"fake encoder does not open image bytes")
        class FakeEncoder:
            def __init__(self): self.calls = []
            def encode(self, values):
                self.calls.append(list(values))
                return np.tile([1., 0.], (len(values), 1))
            encode_text = encode
            encode_images = encode
        self.bge = FakeEncoder()
        self.siglip = FakeEncoder()
        self.service = load_service()
        self.client = TestClient(self.service.create_app(self.bge, self.siglip, [self.allowed]))

    def test_text_and_health_protocol(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok", "bge": True, "siglip": True})
        for route in ["/bge/encode", "/siglip/encode_text"]:
            p = self.client.post(route, json={"texts": ["a", "b"]})
            self.assertEqual(p.status_code, 200)
            self.assertEqual(p.json(), {"vectors": [[1., 0.], [1., 0.]]})
            self.assertEqual(self.client.post(route, json={"texts": []}).json(), {"vectors": []})
            self.assertEqual(self.client.post(route, json={"texts": "not a list"}).status_code, 422)

    def test_allowed_image_protocol(self):
        p = self.client.post("/siglip/encode_images", json={"paths": [str(self.image)]})
        self.assertEqual(p.status_code, 200)
        self.assertEqual(p.json(), {"vectors": [[1., 0.]]})

    def test_traversal_and_symlink_escape_rejected(self):
        outside = Path(self.tmp.name) / "outside.jpg"
        outside.write_bytes(b"outside")
        link = self.allowed / "link.jpg"
        link.symlink_to(outside)
        for path in [outside, link, self.allowed / ".." / "outside.jpg"]:
            response = self.client.post("/siglip/encode_images", json={"paths": [str(path)]})
            self.assertEqual(response.status_code, 403)
        self.assertEqual(self.siglip.calls, [])

    def test_bge_only_siglip_unavailable(self):
        from fastapi.testclient import TestClient
        client = TestClient(self.service.create_app(self.bge))
        self.assertEqual(client.post("/siglip/encode_text", json={"texts": ["a"]}).status_code, 503)


if __name__ == "__main__":
    unittest.main(verbosity=2)
