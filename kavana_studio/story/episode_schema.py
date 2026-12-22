"""Shared schema validator & motion prompt exporter for Kavana Episode JSON."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

VALID_SPEAKERS = {"aanya", "rohan", "ranbir"}
VALID_EMOTIONS = {
    "neutral", "happy", "sad", "crying", "angry",
    "jealous", "defensive", "shocked", "shy", "gentle", "confident",
}
VALID_CAMERAS = {"two_shot", "closeup_aanya", "closeup_rohan", "closeup_ranbir"}


def slugify(text: str, max_len: int = 36) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")
    return (slug[:max_len] or "action").strip("_")


def validate_episode(data: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate an episode JSON dict against the Three.js player contract."""
    errors: List[str] = []
    if not isinstance(data, dict):
        return False, ["Root must be a JSON object"]

    scenes = data.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        errors.append("Missing or empty 'scenes' list")
        return False, errors

    scene_ids = {s.get("scene_id") for s in scenes if isinstance(s, dict)}
    start = data.get("start_scene")
    if start and start not in scene_ids:
        errors.append(f"start_scene '{start}' not found in scenes")

    for s in scenes:
        sid = s.get("scene_id", "<unknown>")
        beats = s.get("beats", [])
        if not isinstance(beats, list) or not beats:
            errors.append(f"Scene '{sid}' has no beats")
            continue
        for i, b in enumerate(beats):
            sp = b.get("speaker")
            if sp not in VALID_SPEAKERS:
                errors.append(f"Scene '{sid}' beat {i}: unknown speaker '{sp}'")
            if not b.get("line"):
                errors.append(f"Scene '{sid}' beat {i}: missing 'line'")
            if not b.get("action_prompt"):
                errors.append(f"Scene '{sid}' beat {i}: missing 'action_prompt' (needed by MoMask)")
            em = b.get("emotion", "neutral")
            if em not in VALID_EMOTIONS:
                errors.append(f"Scene '{sid}' beat {i}: unknown emotion '{em}'")
            cam = b.get("camera", "two_shot")
            if cam not in VALID_CAMERAS:
                errors.append(f"Scene '{sid}' beat {i}: unknown camera '{cam}'")

        choice = s.get("choice")
        if choice:
            opts = choice.get("options", [])
            if len(opts) < 2:
                errors.append(f"Scene '{sid}': choice should have at least 2 options")
            for opt in opts:
                nxt = opt.get("next_scene")
                if nxt and nxt not in scene_ids:
                    errors.append(f"Scene '{sid}': choice target '{nxt}' not found")

    return len(errors) == 0, errors


def export_motion_prompts(episode: Dict[str, Any], out_txt: str | Path) -> Path:
    """Write 'clip_id|action_prompt' lines consumed by kaggle_t2m_momask.py."""
    seen: Dict[str, str] = {}
    for s in episode.get("scenes", []):
        for b in s.get("beats", []):
            prompt = (b.get("action_prompt") or "").strip()
            if not prompt:
                continue
            cid = (b.get("motion_clip_id") or "").strip() or slugify(prompt)
            b["motion_clip_id"] = cid
            seen.setdefault(cid, prompt)

    out = Path(out_txt)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{cid}|{prompt}" for cid, prompt in seen.items()]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def save_episode(episode: Dict[str, Any], out_json: str | Path) -> Path:
    out = Path(out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(episode, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
