import json
import urllib.request

req_data = json.dumps({
    "model": "companion",
    "prompt": "Hii bro, what's up?",
    "stream": False
}).encode("utf-8")

req = urllib.request.Request(
    "http://127.0.0.1:11434/api/generate",
    data=req_data,
    headers={"Content-Type": "application/json"}
)

try:
    with urllib.request.urlopen(req, timeout=15) as resp:
        result = json.loads(resp.read().decode("utf-8"))
        print("\n--- OLLAMA COMPANION TEST ---")
        print("Prompt: Hii bro, what's up?")
        print("Response:", result.get("response", "").strip())
        print("Done!")
except Exception as e:
    print("Ollama Error:", e)
