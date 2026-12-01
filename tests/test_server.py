"""
Integration test for OpenAI-Compatible Server.
Launches server on an ephemeral port and tests all REST endpoints.
"""

import time
import json
import urllib.request
import threading
import unittest

from server import ThreadingSimpleServer, OpenAIHandler, ServerState
import server


class TestOpenAIServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        server.STATE = ServerState()
        # Bind to port 0 (ephemeral OS-chosen free port)
        cls.httpd = ThreadingSimpleServer(("127.0.0.1", 0), OpenAIHandler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        try:
            cls.httpd.shutdown()
        finally:
            cls.httpd.server_close()

    def test_web_gui_dashboard(self):
        url = f"{self.base_url}/"
        req = urllib.request.Request(url, headers={"Accept": "text/html"}, method="GET")
        with urllib.request.urlopen(req, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("text/html", resp.headers.get("Content-Type", ""))
            html = resp.read().decode("utf-8")
            self.assertIn("MyAi Engine", html)
            self.assertIn("Inference Telemetry", html)

    def test_health_endpoint(self):
        url = f"{self.base_url}/health"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data["status"], "healthy")
            self.assertIn("memory_budget", data)
            self.assertTrue(data["memory_budget"]["model_14b"]["fits_in_8gb_laptop"])

    def test_models_endpoint(self):
        url = f"{self.base_url}/v1/models"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data["object"], "list")
            ids = [m["id"] for m in data["data"]]
            self.assertIn("myai-engine:latest", ids)
            self.assertIn("qwen2.5-coder:14b-myai", ids)

    def test_chat_completions_non_streaming(self):
        url = f"{self.base_url}/v1/chat/completions"
        payload = {
            "model": "myai-engine:latest",
            "messages": [{"role": "user", "content": "Write quicksort function in python"}],
            "max_tokens": 8,
            "stream": False
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data["object"], "chat.completion")
            self.assertEqual(len(data["choices"]), 1)
            self.assertIn("myai_engine_telemetry", data)
            self.assertEqual(data["myai_engine_telemetry"]["domain"], "python")
            self.assertGreater(data["myai_engine_telemetry"]["throughput_tokens_per_sec"], 0)

    def test_chat_completions_streaming(self):
        url = f"{self.base_url}/v1/chat/completions"
        payload = {
            "model": "myai-engine:latest",
            "messages": [{"role": "user", "content": "Write quicksort in c++"}],
            "max_tokens": 8,
            "stream": True
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.headers.get("Content-Type"), "text/event-stream; charset=utf-8")
            chunks = []
            while True:
                line = resp.readline().decode("utf-8")
                if not line:
                    break
                line = line.strip()
                if line.startswith("data: "):
                    data_str = line[len("data: "):].strip()
                    chunks.append(data_str)
                    if data_str == "[DONE]":
                        break
            self.assertGreater(len(chunks), 2)
            self.assertEqual(chunks[-1], "[DONE]")

    def test_text_completions_endpoint(self):
        """Tests Plan 4 /v1/completions endpoint for tab autocomplete in Continue.dev / Cline."""
        url = f"{self.base_url}/v1/completions"
        payload = {
            "model": "qwen2.5-coder:0.5b",
            "prompt": "def quicksort(arr):",
            "max_tokens": 8,
            "stream": False
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data["object"], "text_completion")
            self.assertEqual(len(data["choices"]), 1)
            # Verify telemetry headers
            self.assertIsNotNone(resp.headers.get("X-MyAi-TTFT-Ms"))

    def test_ide_model_aliases(self):
        """Tests that models endpoint includes Plan 4 drop-in IDE aliases."""
        url = f"{self.base_url}/v1/models"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))
            ids = [m["id"] for m in data["data"]]
            self.assertIn("myai-14b-speculative", ids)
            self.assertIn("myai-14b-sliced", ids)
            self.assertIn("gpt-4o", ids)
            self.assertIn("gpt-4o-mini", ids)


if __name__ == "__main__":
    unittest.main()
