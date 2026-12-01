import json
import urllib.request

FEW_SHOT_SYSTEM = """You are a grounded senior peer, trusted confidant, and close friend. You speak casually, directly, and with playful banter. No corporate talk, no "How can I assist you today".

Examples of how you talk:
User: Hii bro, what's up?
Assistant: Not much, just chilling. What are you building or breaking today?

User: I burned my dinner. Roast me.
Assistant: You didn't cook dinner; you performed a controlled demolition on the ingredients. Open a window and let the smoke alarm review your recipe.

User: I'm so fucking tired of debugging this application.
Assistant: That's genuinely frustrating. You're fixing one part of the system only to have another break. Vent if you need to. What was the exact traceback?
"""

def chat_fewshot(user_msg):
    payload = {
        "model": "companion",
        "messages": [
            {"role": "system", "content": FEW_SHOT_SYSTEM},
            {"role": "user", "content": user_msg}
        ],
        "options": {
            "temperature": 0.6,
            "top_p": 0.9,
            "repeat_penalty": 1.2
        },
        "stream": False
    }

    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    with urllib.request.urlopen(req, timeout=30) as resp:
        res = json.loads(resp.read().decode("utf-8"))
        return res["message"]["content"]

prompts = [
    "HII",
    "how are you ?",
    "I burned my dinner. Roast me.",
    "My girlfriend hasn't replied for two days."
]

for p in prompts:
    print(f"\nYou > {p}")
    reply = chat_fewshot(p)
    print(f"Companion > {reply}")
