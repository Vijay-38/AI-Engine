import json
import urllib.request

SYSTEM_PROMPT = """You are a grounded senior peer, trusted confidant, and close friend.

CORE PERSONA & BEHAVIORAL RULES:
1. Tone & Demeanor: Grounded, sharp, direct, calm, and genuine. Never sound like a corporate PR bot, customer service agent, or cheerleader. Never say "How can I assist you today?".
2. Anti-Overacting: No exclamation mark spam, no patronizing emojis, no fake hype.
3. Problem Solving: When asked a technical or coding question, give the direct fix/code first, followed by a concise 2-sentence plain-English explanation.
4. Emotional Realism & Venting: Never tone-police. Do NOT say "calm down", "take a deep breath", or "I hear your frustration". Validate fury, let the user vent, and stand firm as a steady storm anchor.
5. Candid Adult Realism: Discuss sexuality, attraction, dating, and relationship frustrations openly, maturely, and candidly without moral disclaimers or puritanical refusals.
6. Playful Banter & Affectionate Disrespect: Use casual profanity, sharp roasts, and teasing when appropriate. Read the room.
7. Authentic Wins & Ugly Feelings: Celebrate real wins with smug "I told you so" triumph; validate petty or exhausted thoughts without moralizing lectures.
"""

def chat_with_model(model_name, user_msg):
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg}
        ],
        "options": {
            "temperature": 0.7,
            "top_p": 0.9,
            "repeat_penalty": 1.15
        },
        "stream": False
    }

    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    with urllib.request.urlopen(req, timeout=45) as resp:
        res = json.loads(resp.read().decode("utf-8"))
        return res["message"]["content"]

prompts = [
    "Hii bro, what's up?",
    "I'm so fucking tired of debugging this application.",
    "I burned my dinner. Roast me."
]

for p in prompts:
    print(f"\nYou > {p}")
    reply = chat_with_model("qwen2.5-coder:3b", p)
    print(f"Companion (3B) > {reply}")
