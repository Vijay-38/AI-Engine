"""
Early-Exit Bridge for Two-Part 14B Execution (Part 1: 0..23 | Part 2 Backup: 24..47)
====================================================================================
Maps the Layer-23 residual hidden state (`d_model=5120`) directly into the normalized
Layer-47 output space so the existing 48L `lm_head` can evaluate tokens at Layer 23
and escalate to Layers 24..47 (batched KV catch-up) whenever calibrated confidence < 0.90.
"""

import os
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EARLY_EXIT_MODEL_PATH = os.path.join(ROOT_DIR, "models", "early_exit_part1_24l.pt")


class RMSNormTorch(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        var = x_f.pow(2).mean(dim=-1, keepdim=True)
        return (x_f * torch.rsqrt(var + self.eps) * self.weight.float()).to(x.dtype)


class Part1EarlyExitBridge(nn.Module):
    """
    Lightweight residual SwiGLU bridge (~15.7M params / ~31.5 MB FP16) projecting
    Part 1 (Layer 23) hidden states into full 48L `out_norm` space.
    """

    def __init__(
        self,
        d_model: int = 5120,
        d_inner: int = 1024,
        exit_layer: int = 24,
        eps: float = 1e-6,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_inner = int(d_inner)
        self.exit_layer = int(exit_layer)
        self.eps = float(eps)

        self.norm_in = RMSNormTorch(self.d_model, eps=self.eps)
        self.w_gate_up = nn.Linear(self.d_model, self.d_inner * 2, bias=False)
        self.w_down = nn.Linear(self.d_inner, self.d_model, bias=False)
        self.drop = nn.Dropout(float(dropout)) if dropout > 0.0 else nn.Identity()
        self.norm_out = RMSNormTorch(self.d_model, eps=self.eps)

        # Calibrated softmax temperature so conf >= 0.90 matches true >= 90% 48L agreement
        self.register_buffer("calib_temperature", torch.tensor(1.0, dtype=torch.float32))

    def forward(self, h_part1: torch.Tensor) -> torch.Tensor:
        x_n = self.norm_in(h_part1)
        gu = self.w_gate_up(x_n)
        gate, up = gu.chunk(2, dim=-1)
        act = self.drop(F.silu(gate) * up)
        delta = self.w_down(act)
        # Skip-connect normalized Layer-23 state + learned residual bridge, then normalize to out_norm space
        return self.norm_out(x_n + delta)

    def save_checkpoint(self, path: str = EARLY_EXIT_MODEL_PATH, meta: Optional[Dict[str, Any]] = None) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "d_model": self.d_model,
            "d_inner": self.d_inner,
            "exit_layer": self.exit_layer,
            "eps": self.eps,
            "calib_temperature": float(self.calib_temperature.item()),
            "meta": dict(meta or {}),
            "state_dict": {k: v.detach().half().cpu() for k, v in self.state_dict().items()},
        }
        tmp = path + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, path)
        return path

    @classmethod
    def load_checkpoint(cls, path: str = EARLY_EXIT_MODEL_PATH) -> Optional["Part1EarlyExitBridge"]:
        if not path or not os.path.isfile(path):
            return None
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
        bridge = cls(
            d_model=int(payload.get("d_model", 5120)),
            d_inner=int(payload.get("d_inner", 1024)),
            exit_layer=int(payload.get("exit_layer", 24)),
            eps=float(payload.get("eps", 1e-6)),
            dropout=0.0,
        )
        sd = {k: v.float() for k, v in payload["state_dict"].items()}
        bridge.load_state_dict(sd, strict=True)
        if "calib_temperature" in payload:
            bridge.calib_temperature.fill_(float(payload["calib_temperature"]))
        bridge.meta = dict(payload.get("meta", {}))
        bridge.eval()
        return bridge
