"""
Unit Test Suite for Plan 7: OpenAI & Ollama Compatible Local Server
"""
import sys
import os
import json
import unittest
from io import BytesIO

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server import ServerState, OpenAIHandler


class DummyRequest:
    def __init__(self, raw_bytes: bytes = b""):
        self._raw = raw_bytes

    def makefile(self, mode: str, bufsize: int = -1):
        if "b" in mode:
            return BytesIO(self._raw)
        return BytesIO(self._raw)


class DummyHandler(OpenAIHandler):
    def __init__(self, path: str, method: str = "GET", body: bytes = b"", headers: dict = None):
        self.path = path
        self.command = method
        self.headers = headers or {}
        if body:
            self.headers["Content-Length"] = str(len(body))
        self.rfile = BytesIO(body)
        self.wfile = BytesIO()
        self.response_code = 0
        self.response_headers = {}
        self.close_connection = False

    def send_response(self, code, message=None):
        self.response_code = code

    def send_header(self, keyword, value):
        self.response_headers[keyword] = value

    def end_headers(self):
        pass

    def address_string(self):
        return "127.0.0.1"


class TestPlan7Server(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import server
        server.STATE = ServerState()

    def test_health_endpoint(self):
        handler = DummyHandler("/health")
        handler.do_GET()
        self.assertEqual(handler.response_code, 200)
        data = json.loads(handler.wfile.getvalue().decode("utf-8"))
        self.assertEqual(data["status"], "healthy")
        self.assertIn("architecture", data)
        print("[✓] GET /health passed.")

    def test_openai_models_endpoint(self):
        handler = DummyHandler("/v1/models")
        handler.do_GET()
        self.assertEqual(handler.response_code, 200)
        data = json.loads(handler.wfile.getvalue().decode("utf-8"))
        self.assertEqual(data["object"], "list")
        model_ids = [m["id"] for m in data["data"]]
        self.assertIn("qwen2.5-coder:14b", model_ids)
        self.assertIn("qwen2.5-coder:32b", model_ids)
        self.assertIn("llama3.3:70b", model_ids)
        self.assertIn("gpt-4o", model_ids)
        print(f"[✓] GET /v1/models passed ({len(model_ids)} models available).")

    def test_ollama_version_endpoint(self):
        handler = DummyHandler("/api/version")
        handler.do_GET()
        self.assertEqual(handler.response_code, 200)
        data = json.loads(handler.wfile.getvalue().decode("utf-8"))
        self.assertIn("version", data)
        self.assertTrue("myai" in data["version"])
        print(f"[✓] GET /api/version passed ({data['version']}).")

    def test_ollama_tags_endpoint(self):
        handler = DummyHandler("/api/tags")
        handler.do_GET()
        self.assertEqual(handler.response_code, 200)
        data = json.loads(handler.wfile.getvalue().decode("utf-8"))
        self.assertIn("models", data)
        names = [m["name"] for m in data["models"]]
        self.assertIn("qwen2.5-coder:14b", names)
        self.assertIn("llama3.3:70b", names)
        # Check Ollama schema details
        first = data["models"][0]
        self.assertIn("details", first)
        self.assertIn("parameter_size", first["details"])
        print(f"[✓] GET /api/tags passed ({len(names)} models formatted for Ollama).")

    def test_ollama_show_endpoint(self):
        body = json.dumps({"name": "qwen2.5-coder:14b"}).encode("utf-8")
        handler = DummyHandler("/api/show", method="POST", body=body)
        handler.do_POST()
        self.assertEqual(handler.response_code, 200)
        data = json.loads(handler.wfile.getvalue().decode("utf-8"))
        self.assertIn("template", data)
        self.assertIn("modelfile", data)
        print("[✓] POST /api/show passed.")


if __name__ == "__main__":
    print("=" * 65)
    print("       MYAI ENGINE: PLAN 7 LOCAL SERVER TEST SUITE            ")
    print("=" * 65)
    unittest.main()
