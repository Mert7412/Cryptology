"""Integration tests for the built-in pure-Python Web Dashboard HTTP API."""

from __future__ import annotations

import http.client
import json
import threading
import unittest

from entropylab.web import create_server


class TestWebAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = create_server(host="127.0.0.1", port=0, results_file="results/nonexistent.json")
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=3)

    def _get(self, path: str) -> tuple[int, bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("GET", path)
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    def _post_json(self, path: str, payload: dict) -> tuple[int, dict]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            conn.request(
                "POST",
                path,
                body=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            return resp.status, json.loads(resp.read().decode("utf-8"))
        finally:
            conn.close()

    def test_static_index_and_health(self) -> None:
        code, body = self._get("/")
        self.assertEqual(code, 200)
        self.assertIn(b"EntropyLab", body)
        self.assertIn(b"Group 9", body)

        code, health = self._get("/api/health")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(health)["status"], "ok")

    def test_generators_endpoint(self) -> None:
        code, raw = self._get("/api/generators")
        self.assertEqual(code, 200)
        data = json.loads(raw)
        self.assertEqual(len(data["generators"]), 12)

    def test_live_test_generator_and_custom_bitstring(self) -> None:
        code, res = self._post_json(
            "/api/test",
            {"mode": "generator", "generator_id": "csprng_hash_drbg", "bits": 16384},
        )
        self.assertEqual(code, 200)
        self.assertEqual(len(res["nist_tests"]), 15)
        self.assertIsNotNone(res["entropy_90b"])

        code, res2 = self._post_json("/api/test", {"mode": "bitstring", "bitstring": "10101100" * 20})
        self.assertEqual(code, 200)
        self.assertEqual(res2["n_bits"], 160)

    def test_jitter_ablation_and_demo_endpoints(self) -> None:
        code, jit = self._post_json("/api/jitter-ablation", {"bytes": 1024})
        self.assertEqual(code, 200)
        self.assertEqual(len(jit["stages"]), 3)

        code, demos = self._post_json("/api/demo", {"demo_id": "all"})
        self.assertEqual(code, 200)
        self.assertEqual(len(demos["demos"]), 3)
        self.assertTrue(all(d["succeeded"] for d in demos["demos"]))

    def test_invalid_generator_returns_400(self) -> None:
        code, data = self._post_json("/api/test", {"mode": "generator", "generator_id": "does_not_exist"})
        self.assertEqual(code, 400)
        self.assertIn("error", data)


if __name__ == "__main__":
    unittest.main()
