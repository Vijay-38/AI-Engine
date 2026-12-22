"""Models 2 & 3 Runner: Story Generator + Conversation Generator.

Uses ONE compact base LLM (saves RAM/VRAM!) in two roles:
  - Model 2 (Story Generator): premise -> branching Episode JSON + free-text
    action_prompt descriptions for Model 1 (MoMask Text-to-Motion).
  - Model 3 (Conversation Generator): scene beat -> natural Hinglish dialogue,
    emotion tag, and dramatic HUD toast ("Jealousy detected.").

Supports:
  - Any OpenAI-compatible local server (your MyAi engine `server.py`, Ollama, vLLM)
  - --dry-run to validate schema & export motion prompts offline
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from episode_schema import export_motion_prompts, save_episode, validate_episode

STORY_SYSTEM_PROMPT = """You are Model 2 (Story Generator) for Kavana, a vertical 9:16 Hinglish romantic drama interactive story app.
Fixed characters ONLY: aanya (protagonist), rohan (jealous boyfriend), ranbir (campus heartthrob).
Output ONLY valid JSON matching this schema:
{
  "episode_id": "snake_case_id",
  "title": "Short Title",
  "initial_stats": {"rohan_jealousy": 30, "ranbir_interest": 15, "confidence": 50},
  "start_scene": "s1",
  "scenes": [
    {
      "scene_id": "s1",
      "beats": [
        {
          "speaker": "aanya|rohan|ranbir",
          "emotion": "neutral|happy|sad|crying|angry|jealous|defensive|shocked|shy|gentle|confident",
          "line": "Natural short Hinglish line in Roman script",
          "motion_clip_id": "short_snake_id",
          "action_prompt": "Detailed single-person 3D human body action starting with 'a person ...' for Text-to-Motion",
          "camera": "two_shot|closeup_aanya|closeup_rohan|closeup_ranbir",
          "toast": "Optional short dramatic toast or null"
        }
      ],
      "choice": {
        "prompt": "What will you do?",
        "options": [
          {"key": "A", "label": "Short option", "stat_delta": {"rohan_jealousy": 15}, "next_scene": "s2"},
          {"key": "B", "label": "Short option", "stat_delta": {"confidence": 10}, "ending": "Ending text"}
        ]
      }
    }
  ]
}
Keep actions varied and physical so the Text-to-Motion model produces expressive clips."""

DIALOGUE_SYSTEM_PROMPT = """You are Model 3 (Conversation Generator) for Kavana, a Hinglish interactive romance drama.
Rewrite the given scene beat into crisp, emotional, natural Roman-script Hinglish dialogue.
Return ONLY valid JSON:
{
  "line": "natural Hinglish dialogue line",
  "emotion": "neutral|happy|sad|crying|angry|jealous|defensive|shocked|shy|gentle|confident",
  "toast": "optional 2-5 word HUD toast or null",
  "action_prompt": "a person ... (matching body language for Text-to-Motion)"
}"""


def call_chat_api(base_url: str, model: str, system_prompt: str, user_prompt: str, temperature: float = 0.7) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def extract_json(text: str) -> Dict[str, Any]:
    cleaned = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if m:
        cleaned = m.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Kavana Episode JSON + MoMask action prompts")
    parser.add_argument("--premise", type=str, default="Aanya catches Rohan with another girl in the college hallway and Ranbir steps in.")
    parser.add_argument("--api-base", type=str, default="http://localhost:11434/v1", help="OpenAI-compatible endpoint (Ollama / MyAi server.py)")
    parser.add_argument("--model", type=str, default="qwen2.5:3b")
    parser.add_argument("--refine-dialogue", action="store_true", help="Run Model 3 pass over every beat")
    parser.add_argument("--out-episode", type=Path, default=SCRIPT_DIR / "out" / "episode_generated.json")
    parser.add_argument("--out-prompts", type=Path, default=SCRIPT_DIR / "out" / "motion_prompts.txt")
    parser.add_argument("--dry-run", action="store_true", help="Validate sample episode & export prompts without calling an LLM")
    args = parser.parse_args()

    if args.dry_run:
        sample = SCRIPT_DIR.parent / "player" / "episode_sample.json"
        episode = json.loads(sample.read_text(encoding="utf-8"))
    else:
        raw_story = call_chat_api(
            args.api_base,
            args.model,
            STORY_SYSTEM_PROMPT,
            f"Create a 3-scene branching episode from this premise:\n{args.premise}",
            temperature=0.75,
        )
        episode = extract_json(raw_story)

        if args.refine_dialogue:
            for scene in episode.get("scenes", []):
                for beat in scene.get("beats", []):
                    beat_prompt = json.dumps(beat, ensure_ascii=False)
                    raw_line = call_chat_api(args.api_base, args.model, DIALOGUE_SYSTEM_PROMPT, beat_prompt, temperature=0.8)
                    updated = extract_json(raw_line)
                    for key in ("line", "emotion", "toast", "action_prompt"):
                        if updated.get(key):
                            beat[key] = updated[key]

    ok, errors = validate_episode(episode)
    if not ok:
        print("[WARN] Validation issues:")
        for e in errors:
            print("  -", e)
    else:
        print("[OK] Episode JSON passed schema validation.")

    ep_path = save_episode(episode, args.out_episode)
    pr_path = export_motion_prompts(episode, args.out_prompts)
    print(f"[OK] Saved episode -> {ep_path}")
    print(f"[OK] Exported MoMask prompts -> {pr_path}")


if __name__ == "__main__":
    main()
