"""Unified 3D skeleton motion schema & BVH <-> Kavana JSON converters.

Uses the standard 22-joint HumanML3D / SMPL skeleton layout shared by
MoMask, T2M-GPT, and MDM so any text-to-motion model output can plug
straight into the 9:16 Three.js character player.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

# Standard 22-joint HumanML3D / SMPL topology
JOINT_NAMES: List[str] = [
    "pelvis",         # 0
    "left_hip",       # 1
    "right_hip",      # 2
    "spine1",         # 3
    "left_knee",      # 4
    "right_knee",     # 5
    "spine2",         # 6
    "left_ankle",     # 7
    "right_ankle",    # 8
    "spine3",         # 9
    "left_foot",      # 10
    "right_foot",     # 11
    "neck",           # 12
    "left_collar",    # 13
    "right_collar",   # 14
    "head",           # 15
    "left_shoulder",  # 16
    "right_shoulder", # 17
    "left_elbow",     # 18
    "right_elbow",    # 19
    "left_wrist",     # 20
    "right_wrist",    # 21
]

PARENT_INDICES: List[int] = [
    -1,  # 0  pelvis (root)
    0,   # 1  left_hip
    0,   # 2  right_hip
    0,   # 3  spine1
    1,   # 4  left_knee
    2,   # 5  right_knee
    3,   # 6  spine2
    4,   # 7  left_ankle
    5,   # 8  right_ankle
    6,   # 9  spine3
    7,   # 10 left_foot
    8,   # 11 right_foot
    9,   # 12 neck
    9,   # 13 left_collar
    9,   # 14 right_collar
    12,  # 15 head
    13,  # 16 left_shoulder
    14,  # 17 right_shoulder
    16,  # 18 left_elbow
    17,  # 19 right_elbow
    18,  # 20 left_wrist
    19,  # 21 right_wrist
]

# Bone edges as [parent_idx, child_idx]
SKELETON_EDGES: List[List[int]] = [
    [p, i] for i, p in enumerate(PARENT_INDICES) if p >= 0
]

# Default rest-pose offsets in meters (approx 1.72m tall character, Y-up)
REST_OFFSETS: List[Tuple[float, float, float]] = [
    (0.00, 0.94, 0.00),   # 0 pelvis
    (0.10, -0.04, 0.00),  # 1 left_hip
    (-0.10, -0.04, 0.00), # 2 right_hip
    (0.00, 0.12, 0.00),   # 3 spine1
    (0.00, -0.42, 0.00),  # 4 left_knee
    (0.00, -0.42, 0.00),  # 5 right_knee
    (0.00, 0.15, 0.00),   # 6 spine2
    (0.00, -0.40, 0.00),  # 7 left_ankle
    (0.00, -0.40, 0.00),  # 8 right_ankle
    (0.00, 0.15, 0.00),   # 9 spine3
    (0.00, -0.08, 0.14),  # 10 left_foot
    (0.00, -0.08, 0.14),  # 11 right_foot
    (0.00, 0.14, 0.00),   # 12 neck
    (0.08, 0.08, 0.00),   # 13 left_collar
    (-0.08, 0.08, 0.00),  # 14 right_collar
    (0.00, 0.13, 0.00),   # 15 head
    (0.11, -0.01, 0.00),  # 16 left_shoulder
    (-0.11, -0.01, 0.00), # 17 right_shoulder
    (0.26, -0.02, 0.00),  # 18 left_elbow
    (-0.26, -0.02, 0.00), # 19 right_elbow
    (0.24, -0.02, 0.00),  # 20 left_wrist
    (-0.24, -0.02, 0.00), # 21 right_wrist
]

# Children lookup for BVH writer
_CHILDREN: List[List[int]] = [[] for _ in JOINT_NAMES]
for _idx, _parent in enumerate(PARENT_INDICES):
    if _parent >= 0:
        _CHILDREN[_parent].append(_idx)


@dataclass
class MotionClip:
    clip_id: str
    prompt: str
    fps: float
    frames: List[List[List[float]]]  # [num_frames][22][3] XYZ world positions (meters, Y-up)
    source: str = "unknown"

    def to_dict(self) -> dict:
        num_frames = len(self.frames)
        return {
            "schema_version": "1.0",
            "clip_id": self.clip_id,
            "prompt": self.prompt,
            "source": self.source,
            "fps": self.fps,
            "num_frames": num_frames,
            "duration_s": round(num_frames / self.fps, 3) if self.fps > 0 else 0.0,
            "joint_names": JOINT_NAMES,
            "parent_indices": PARENT_INDICES,
            "skeleton_edges": SKELETON_EDGES,
            "frames": self.frames,
        }

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), separators=(",", ":")), encoding="utf-8")
        return out

    def save_bvh(self, path: str | Path, scale: float = 100.0) -> Path:
        """Export a clean BVH file (meters -> cm when scale=100) using joint offsets."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        lines: List[str] = ["HIERARCHY"]

        def write_joint(idx: int, indent: int) -> None:
            pad = "  " * indent
            name = JOINT_NAMES[idx]
            ox, oy, oz = (c * scale for c in REST_OFFSETS[idx])
            if idx == 0:
                lines.append(f"{pad}ROOT {name}")
                lines.append(f"{pad}{{")
                lines.append(f"{pad}  OFFSET 0.000 0.000 0.000")
                lines.append(f"{pad}  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation")
            else:
                lines.append(f"{pad}JOINT {name}")
                lines.append(f"{pad}{{")
                lines.append(f"{pad}  OFFSET {ox:.4f} {oy:.4f} {oz:.4f}")
                lines.append(f"{pad}  CHANNELS 3 Zrotation Xrotation Yrotation")

            children = _CHILDREN[idx]
            if not children:
                lines.append(f"{pad}  End Site")
                lines.append(f"{pad}  {{")
                lines.append(f"{pad}    OFFSET 0.0000 0.0000 0.0000")
                lines.append(f"{pad}  }}")
            else:
                for child in children:
                    write_joint(child, indent + 1)
            lines.append(f"{pad}}}")

        write_joint(0, 0)
        lines.append("MOTION")
        lines.append(f"Frames: {len(self.frames)}")
        lines.append(f"Frame Time: {1.0 / self.fps:.6f}")

        # Convert bone directions into approximate local Euler angles (Z, X, Y deg)
        for frame in self.frames:
            vals: List[float] = [
                frame[0][0] * scale,
                frame[0][1] * scale,
                frame[0][2] * scale,
                0.0,
                0.0,
                0.0,
            ]
            for j in range(1, len(JOINT_NAMES)):
                parent = PARENT_INDICES[j]
                dx = frame[j][0] - frame[parent][0]
                dy = frame[j][1] - frame[parent][1]
                dz = frame[j][2] - frame[parent][2]
                rx, ry, rz = _direction_to_euler_deg((dx, dy, dz), REST_OFFSETS[j])
                vals.extend((rz, rx, ry))
            lines.append(" ".join(f"{v:.3f}" for v in vals))

        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out


def _vec_norm(v: Tuple[float, float, float]) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _direction_to_euler_deg(
    vec: Tuple[float, float, float], rest: Tuple[float, float, float]
) -> Tuple[float, float, float]:
    """Minimal pitch/yaw/roll estimate from rest vector to target bone vector."""
    lv = _vec_norm(vec)
    lr = _vec_norm(rest)
    if lv < 1e-6 or lr < 1e-6:
        return (0.0, 0.0, 0.0)
    vx, vy, vz = (c / lv for c in vec)
    rx, ry, rz = (c / lr for c in rest)
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, vz))) - math.asin(max(-1.0, min(1.0, rz))))
    yaw = math.degrees(math.atan2(vx, max(1e-5, abs(vy))) - math.atan2(rx, max(1e-5, abs(ry))))
    roll = math.degrees(math.atan2(vx, -vy if vy < 0 else max(1e-5, vy)) - math.atan2(rx, -ry if ry < 0 else max(1e-5, ry)))
    return (max(-120.0, min(120.0, pitch)), max(-120.0, min(120.0, yaw)), max(-120.0, min(120.0, roll)))


def _rot_xyz(v: Tuple[float, float, float], rx: float, ry: float, rz: float) -> Tuple[float, float, float]:
    """Rotate vector v by Euler angles (radians) in X -> Y -> Z order."""
    x, y, z = v
    if rx:
        c, s = math.cos(rx), math.sin(rx)
        y, z = y * c - z * s, y * s + z * c
    if ry:
        c, s = math.cos(ry), math.sin(ry)
        x, z = x * c + z * s, -x * s + z * c
    if rz:
        c, s = math.cos(rz), math.sin(rz)
        x, y = x * c - y * s, x * s + y * c
    return (x, y, z)


def fk_from_joint_rotations(
    root_pos: Tuple[float, float, float],
    local_rots: Sequence[Tuple[float, float, float]],
) -> List[List[float]]:
    """Compute world-space 22-joint XYZ positions from local Euler rotations (radians)."""
    world_pos: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * len(JOINT_NAMES)
    world_rot: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * len(JOINT_NAMES)
    world_pos[0] = root_pos
    world_rot[0] = local_rots[0]

    for j in range(1, len(JOINT_NAMES)):
        p = PARENT_INDICES[j]
        prx, pry, prz = world_rot[p]
        offset = _rot_xyz(REST_OFFSETS[j], prx, pry, prz)
        px, py, pz = world_pos[p]
        world_pos[j] = (px + offset[0], py + offset[1], pz + offset[2])
        lrx, lry, lrz = local_rots[j]
        world_rot[j] = (prx + lrx, pry + lry, prz + lrz)

    return [[round(c, 4) for c in pos] for pos in world_pos]


def make_rest_pose_rotations() -> List[Tuple[float, float, float]]:
    return [(0.0, 0.0, 0.0) for _ in JOINT_NAMES]


def npy_to_motion_clip(
    clip_id: str,
    prompt: str,
    positions_npy_path: str | Path,
    fps: float = 20.0,
    source: str = "momask",
) -> MotionClip:
    """Convert a MoMask / T2M-GPT / MDM [T, 22, 3] .npy joint file to MotionClip."""
    import numpy as np  # lazy import so schema works without numpy

    arr = np.load(str(positions_npy_path))
    if arr.ndim == 4:
        arr = arr[0]
    if arr.shape[1] != 22 or arr.shape[2] != 3:
        raise ValueError(f"Expected shape [T, 22, 3], got {arr.shape}")
    frames = [[[round(float(c), 4) for c in j] for j in frame] for frame in arr]
    return MotionClip(clip_id=clip_id, prompt=prompt, fps=fps, frames=frames, source=source)


def save_manifest(clips: Iterable[MotionClip], manifest_path: str | Path) -> Path:
    """Save an index manifest consumed by the 9:16 Three.js player."""
    out = Path(manifest_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    items = [
        {
            "clip_id": c.clip_id,
            "prompt": c.prompt,
            "source": c.source,
            "fps": c.fps,
            "duration_s": round(len(c.frames) / c.fps, 3) if c.fps > 0 else 0.0,
            "json_file": f"{c.clip_id}.json",
            "bvh_file": f"{c.clip_id}.bvh",
        }
        for c in clips
    ]
    out.write_text(json.dumps({"clips": items}, indent=2), encoding="utf-8")
    return out
