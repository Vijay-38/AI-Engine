"""Generate realistic sample 22-joint Kavana motion clips (.json + .bvh) on CPU.

These use the exact same HumanML3D 22-joint schema exported by MoMask
(`kaggle_t2m_momask.py`), so you can test the 9:16 Three.js player right now
and drop in MoMask-generated files later with zero code changes.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Callable, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from motion_schema import (
    MotionClip,
    fk_from_joint_rotations,
    make_rest_pose_rotations,
    save_manifest,
)

FPS = 20.0


def _build_clip(
    clip_id: str,
    prompt: str,
    duration_s: float,
    pose_fn: Callable[[float, float], Tuple[Tuple[float, float, float], List[Tuple[float, float, float]]]],
) -> MotionClip:
    num_frames = int(round(duration_s * FPS))
    frames: List[List[List[float]]] = []
    for i in range(num_frames):
        t = i / FPS
        u = i / max(1, num_frames - 1)
        root_pos, rots = pose_fn(t, u)
        frames.append(fk_from_joint_rotations(root_pos, rots))
    return MotionClip(
        clip_id=clip_id,
        prompt=prompt,
        fps=FPS,
        frames=frames,
        source="procedural_preview",
    )


def _pose_idle_talk(t: float, u: float):
    r = make_rest_pose_rotations()
    sway = 0.04 * math.sin(t * 2.1)
    r[0] = (0.0, 0.05 * math.sin(t * 1.4), 0.0)
    r[6] = (0.03 * math.sin(t * 2.5), 0.06 * math.sin(t * 1.6), 0.0)
    r[15] = (0.05 * math.sin(t * 3.2), 0.08 * math.sin(t * 1.8), 0.02 * math.sin(t * 2.2))
    # Arms relaxed, right arm gesturing while talking
    r[16] = (0.0, 0.0, -1.25 + 0.05 * math.sin(t * 2.0))
    r[18] = (0.35 + 0.12 * math.sin(t * 3.1), 0.0, 0.0)
    r[17] = (0.15 + 0.18 * math.sin(t * 4.2), 0.0, 1.05 - 0.18 * abs(math.sin(t * 3.4)))
    r[19] = (0.55 + 0.35 * math.sin(t * 4.8), 0.0, 0.0)
    return (sway, 0.94 + 0.01 * math.sin(t * 4.2), 0.0), r


def _pose_confront_angry(t: float, u: float):
    r = make_rest_pose_rotations()
    step = math.sin(min(1.0, u * 1.6) * math.pi * 0.5)
    stride = math.sin(t * 6.5) * (1.0 - min(1.0, max(0.0, (u - 0.45) * 2.5)))
    r[1] = (0.35 * stride, 0.0, 0.0)
    r[2] = (-0.35 * stride, 0.0, 0.0)
    r[4] = (-max(0.0, -stride) * 0.45, 0.0, 0.0)
    r[5] = (-max(0.0, stride) * 0.45, 0.0, 0.0)
    r[6] = (0.14 * step, 0.08 * math.sin(t * 5.0), 0.0)
    r[15] = (-0.06, 0.12 * math.sin(t * 7.0), 0.0)
    # Expressive pointing / gesturing arms
    r[16] = (0.25 + 0.20 * math.sin(t * 6.0), 0.0, -0.85)
    r[18] = (0.75 + 0.25 * math.sin(t * 6.5), 0.0, 0.0)
    r[17] = (0.65 + 0.25 * math.sin(t * 7.2), 0.0, 0.35)
    r[19] = (0.45 + 0.35 * math.sin(t * 8.0), 0.0, 0.0)
    return (0.0, 0.94 + 0.025 * abs(stride), 0.42 * step), r


def _pose_cry_and_leave(t: float, u: float):
    r = make_rest_pose_rotations()
    turn = max(0.0, min(1.0, (u - 0.45) / 0.25))
    walk = max(0.0, (u - 0.55) / 0.45)
    sob = math.sin(t * 10.0) * (1.0 - turn)
    r[0] = (0.0, math.pi * turn, 0.0)
    r[6] = (0.22 * (1.0 - 0.4 * turn) + 0.04 * sob, 0.0, 0.0)
    r[15] = (0.30 * (1.0 - 0.5 * turn) + 0.05 * sob, 0.0, 0.0)
    # Hands rise to face while crying, drop while walking away
    cry_amt = 1.0 - turn
    r[16] = (0.95 * cry_amt, 0.0, -0.45 - 0.80 * turn)
    r[18] = (1.55 * cry_amt + 0.25 * turn, 0.0, -0.40 * cry_amt)
    r[17] = (0.95 * cry_amt, 0.0, 0.45 + 0.80 * turn)
    r[19] = (1.55 * cry_amt + 0.25 * turn, 0.0, 0.40 * cry_amt)
    stride = math.sin(t * 5.2) * (1.0 if walk > 0 else 0.0)
    r[1] = (0.40 * stride, 0.0, 0.0)
    r[2] = (-0.40 * stride, 0.0, 0.0)
    r[4] = (-max(0.0, -stride) * 0.50, 0.0, 0.0)
    r[5] = (-max(0.0, stride) * 0.50, 0.0, 0.0)
    return (0.0, 0.92 + 0.02 * abs(stride), -0.65 * walk), r


def _pose_hand_notebook_shy(t: float, u: float):
    r = make_rest_pose_rotations()
    reach = math.sin(min(1.0, u * 1.15) * math.pi)
    nod = 0.14 * math.sin(t * 3.8)
    r[6] = (0.08 * reach, -0.10, 0.0)
    r[15] = (0.12 + nod, -0.12 * math.sin(t * 1.6), 0.05)
    # Both hands extend forward gently offering a notebook
    r[16] = (0.55 + 0.45 * reach, 0.0, -0.95 + 0.35 * reach)
    r[18] = (0.85 + 0.25 * reach, 0.0, -0.25 * reach)
    r[17] = (0.55 + 0.45 * reach, 0.0, 0.95 - 0.35 * reach)
    r[19] = (0.85 + 0.25 * reach, 0.0, 0.25 * reach)
    return (0.0, 0.94, 0.18 * reach), r


def _pose_turn_away_jealous(t: float, u: float):
    r = make_rest_pose_rotations()
    turn = min(1.0, u * 1.8)
    r[0] = (0.0, -0.78 * turn, 0.0)
    r[6] = (-0.06, -0.25 * turn, 0.0)
    r[15] = (0.04, 0.42 * turn, -0.04)
    # Cross arms tightly across chest
    r[16] = (0.55 * turn, 0.0, -1.05 + 0.40 * turn)
    r[18] = (1.10 * turn, 0.0, -0.65 * turn)
    r[17] = (0.55 * turn, 0.0, 1.05 - 0.40 * turn)
    r[19] = (1.10 * turn, 0.0, 0.65 * turn)
    return (-0.12 * turn, 0.94, -0.12 * turn), r


def _pose_hold_hands_happy(t: float, u: float):
    r = make_rest_pose_rotations()
    reach = min(1.0, u * 2.0)
    bounce = math.sin(t * 4.5)
    r[0] = (0.0, 0.08 * math.sin(t * 1.5), 0.0)
    r[6] = (-0.04 + 0.03 * bounce, 0.0, 0.0)
    r[15] = (-0.05 + 0.06 * math.sin(t * 2.8), 0.05 * math.sin(t * 1.7), 0.06)
    r[16] = (0.10, 0.0, -1.25)
    r[18] = (0.25, 0.0, 0.0)
    # Right arm extends warmly forward to hold hands
    r[17] = (0.75 * reach, 0.0, 0.85 - 0.35 * reach)
    r[19] = (0.35 + 0.12 * math.sin(t * 3.0), 0.0, 0.0)
    return (0.0, 0.94 + 0.015 * abs(bounce), 0.15 * reach), r


def _pose_grab_wrist_stop(t: float, u: float):
    r = make_rest_pose_rotations()
    lunge = math.sin(min(1.0, u * 1.8) * math.pi * 0.5)
    r[1] = (0.30 * lunge, 0.0, 0.0)
    r[2] = (-0.28 * lunge, 0.0, 0.0)
    r[4] = (-0.20 * lunge, 0.0, 0.0)
    r[6] = (0.20 * lunge, -0.15 * lunge, 0.0)
    r[15] = (-0.08, 0.0, 0.0)
    # Urgent forward reach with right arm
    r[16] = (-0.15 * lunge, 0.0, -1.15)
    r[18] = (0.30, 0.0, 0.0)
    r[17] = (1.15 * lunge, 0.0, 0.70 - 0.55 * lunge)
    r[19] = (0.22, 0.0, 0.0)
    return (0.0, 0.92, 0.36 * lunge), r


SAMPLES = [
    ("idle_talk", "a person stands casually shifting weight and gesturing gently while talking", 3.5, _pose_idle_talk),
    ("confront_angry", "a person walks forward quickly and gestures angrily while confronting someone", 3.0, _pose_confront_angry),
    ("cry_and_leave", "a person covers their face crying, then turns around and walks away sadly", 4.0, _pose_cry_and_leave),
    ("hand_notebook_shy", "a person steps forward and holds out a notebook shyly while nodding", 3.0, _pose_hand_notebook_shy),
    ("turn_away_jealous", "a person crosses their arms, looks aside angrily, and steps back defensively", 3.0, _pose_turn_away_jealous),
    ("hold_hands_happy", "a person extends their right hand warmly, smiles, and steps forward to hold hands", 3.0, _pose_hold_hands_happy),
    ("grab_wrist_stop", "a person reaches forward urgently with their right hand to stop someone", 2.5, _pose_grab_wrist_stop),
]


def main() -> None:
    out_dir = SCRIPT_DIR / "sample_motions"
    clips: List[MotionClip] = []
    for clip_id, prompt, duration_s, fn in SAMPLES:
        clip = _build_clip(clip_id, prompt, duration_s, fn)
        clip.save_json(out_dir / f"{clip_id}.json")
        clip.save_bvh(out_dir / f"{clip_id}.bvh")
        clips.append(clip)
        print(f"[OK] {clip_id}: {len(clip.frames)} frames -> .json & .bvh")
    manifest = save_manifest(clips, out_dir / "manifest.json")
    print(f"[OK] Manifest written to {manifest}")


if __name__ == "__main__":
    main()
