"""
Companion: Live Interactive Terminal Chat
=========================================
Grounded Senior Peer, Trusted Confidant, and Playful Banter.
Powered by Local LLM via Ollama (companion model with built-in Modelfile persona).
"""

import sys
import json
import urllib.request
import urllib.error

OLLAMA_API_URL = "http://127.0.0.1:11434/api/chat"
MODEL_NAME = "companion"

class Color:
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    MAGENTA = "\033[95m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RESET = "\033[0m"


def check_ollama_server() -> bool:
    try:
        req = urllib.request.Request("http://127.0.0.1:11434/api/tags")
        with urllib.request.urlopen(req, timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


def stream_chat_response(messages: list[dict]):
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": True,
        "options": {
            "temperature": 0.68,
            "top_p": 0.9,
            "top_k": 40,
            "repeat_penalty": 1.15
        }
    }
    
    req = urllib.request.Request(
        OLLAMA_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    
    full_content = []
    with urllib.request.urlopen(req, timeout=120) as resp:
        for line in resp:
            if not line:
                continue
            chunk = json.loads(line.decode("utf-8"))
            token = chunk.get("message", {}).get("content", "")
            if token:
                sys.stdout.write(token)
                sys.stdout.flush()
                full_content.append(token)
    return "".join(full_content)


def main():
    print("\n" + "=" * 70)
    print(f"{Color.CYAN}{Color.BOLD}   AI COMPANION: LIVE INTERACTIVE TERMINAL CHAT    {Color.RESET}")
    print("=" * 70)
    print(f"• Persona:        Grounded Senior Peer, Confidant, Playful Banter")
    print(f"• Engine:         Ollama Local Model (`{MODEL_NAME}` - 3B Base)")
    print(f"• Ingested Data:  3,375 Custom Dialogue Pairs")
    print(f"• Commands:       Type 'exit' to quit, '/reset' to clear chat memory.")
    print("-" * 70 + "\n")

    if not check_ollama_server():
        print(f"{Color.YELLOW}[!] Ollama server is not running at http://127.0.0.1:11434.{Color.RESET}")
        print("Please start Ollama by opening your Ollama app or running:")
        print("    ollama serve\n")
        return

    # Clean history relying purely on Ollama companion's built-in Modelfile
    history = []

    while True:
        try:
            user_input = input(f"{Color.BOLD}You > {Color.RESET}").strip()
            if not user_input:
                continue
            
            if user_input.lower() in ("exit", "quit", "q"):
                print(f"\n{Color.YELLOW}Catch you later, bro. Keep building.{Color.RESET}\n")
                break
                
            if user_input.lower() == "/reset":
                history = []
                print(f"{Color.DIM}[Chat memory cleared. Fresh slate.]{Color.RESET}\n")
                continue

            history.append({"role": "user", "content": user_input})
            
            # Sliding window of last 12 turns (6 full exchanges)
            if len(history) > 12:
                history = history[-12:]

            print(f"{Color.GREEN}{Color.BOLD}Companion > {Color.RESET}", end="")
            reply = stream_chat_response(history)
            print("\n")
            
            history.append({"role": "assistant", "content": reply})

        except KeyboardInterrupt:
            print(f"\n{Color.YELLOW}\nExiting. Catch you later!{Color.RESET}\n")
            break
        except Exception as e:
            print(f"\n{Color.YELLOW}[Error: {e}]{Color.RESET}\n")


if __name__ == "__main__":
    main()
