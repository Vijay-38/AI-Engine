"""
3D Dynamic FFN Particle Core Router & Co-Activation Clustering
================================================================
Navigates FFN width (`d_ffn=13824` across all `48` layers) using tiny L3-resident
low-rank predictors (`d_model -> rank -> n_clusters`):
  - Computes active particle clusters BEFORE reading heavy FFN weights from RAM.
  - Supports co-activation clustering (`perm[l]`) so firing neurons sit in contiguous
    memory blocks (`64` or `256` neurons per block aligned with GGML `QK_K=256`).
  - Integrates zero-copy directly with C++ `unified_forward_layers_particle_avx2`.
"""

import ctypes
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.quantization import ParticleLayerDescC

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARTICLE_CORE_PATH = os.path.join(ROOT_DIR, "models", "particle_core_14b.pt")


class LayerParticleRouter(nn.Module):
    """Tiny low-rank cluster energy predictor (`5120 -> rank -> n_clusters`)."""

    def __init__(self, d_model: int = 5120, rank: int = 64, n_clusters: int = 216):
        super().__init__()
        self.d_model = int(d_model)
        self.rank = int(rank)
        self.n_clusters = int(n_clusters)
        self.u_proj = nn.Linear(self.d_model, self.rank, bias=False)
        self.v_proj = nn.Linear(self.rank, self.n_clusters, bias=True)

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        return F.relu(self.v_proj(self.u_proj(x_norm.float())))


def cluster_neurons_coactivation(
    act_samples: torch.Tensor,
    cluster_size: int = 64,
    num_iters: int = 8,
) -> Tuple[torch.Tensor, int]:
    """
    Reorders `d_ffn` neurons (`perm` index tensor) so neurons that co-fire together
    across multi-language tokens sit physically adjacent inside contiguous clusters.

    Uses spherical balanced k-means over normalized L2 neuron firing profiles
    `(d_ffn, N_samples)`, returning exact permutation `perm` of `0..d_ffn-1`.
    """
    # act_samples: (N_samples, d_ffn)
    prof = act_samples.detach().float().abs().t().contiguous()  # (d_ffn, N)
    d_ffn = int(prof.size(0))
    n_clusters = max(1, d_ffn // cluster_size)
    if n_clusters * cluster_size != d_ffn:
        raise ValueError(f"d_ffn={d_ffn} must be divisible by cluster_size={cluster_size}")

    prof = F.normalize(prof, dim=-1)
    # Seed centroids using evenly spaced high-variance neurons
    row_energy = act_samples.detach().float().pow(2).sum(dim=0)
    sorted_seed = torch.argsort(row_energy, descending=True)
    step = max(1, d_ffn // n_clusters)
    c_idx = sorted_seed[::step][:n_clusters]
    if c_idx.numel() < n_clusters:
        extra = torch.randperm(d_ffn)[: n_clusters - c_idx.numel()]
        c_idx = torch.cat([c_idx, extra], dim=0)
    centroids = F.normalize(prof[c_idx].clone(), dim=-1)

    for _ in range(num_iters):
        sims = prof @ centroids.t()  # (d_ffn, n_clusters)
        # Balanced assignment: greedy fill in descending peak confidence
        best_val, best_c = sims.max(dim=-1)
        order = torch.argsort(best_val, descending=True)
        counts = [0] * n_clusters
        assign = torch.empty(d_ffn, dtype=torch.long)

        # Two-pass balanced assignment: preferred first if slot available, else highest available
        overflow = []
        for idx in order.tolist():
            c = int(best_c[idx].item())
            if counts[c] < cluster_size:
                assign[idx] = c
                counts[c] += 1
            else:
                overflow.append(idx)

        if overflow:
            avail = [c for c in range(n_clusters) if counts[c] < cluster_size]
            for idx in overflow:
                row_sims = sims[idx, avail]
                pick_pos = int(torch.argmax(row_sims).item())
                c = avail[pick_pos]
                assign[idx] = c
                counts[c] += 1
                if counts[c] >= cluster_size:
                    avail.pop(pick_pos)

        for c in range(n_clusters):
            members = (assign == c)
            if members.any():
                centroids[c] = F.normalize(prof[members].mean(dim=0, keepdim=True), dim=-1).squeeze(0)

    # Sort clusters by total energy descending so hottest clusters stay contiguous at index 0
    cluster_energies = torch.zeros(n_clusters, dtype=torch.float32)
    for c in range(n_clusters):
        cluster_energies[c] = row_energy[assign == c].sum()
    c_order = torch.argsort(cluster_energies, descending=True).tolist()

    perm_parts = [torch.nonzero(assign == c, as_tuple=False).squeeze(-1) for c in c_order]
    perm = torch.cat(perm_parts, dim=0).to(torch.int32)
    return perm, n_clusters


class ParticleCore14B(nn.Module):
    """Full 48-layer Core Particle Router collection + C descriptor builder."""

    def __init__(
        self,
        num_layers: int = 48,
        d_model: int = 5120,
        d_ffn: int = 13824,
        rank: int = 64,
        cluster_size: int = 64,
        clustered: bool = False,
    ):
        super().__init__()
        self.num_layers = int(num_layers)
        self.d_model = int(d_model)
        self.d_ffn = int(d_ffn)
        self.rank = int(rank)
        self.cluster_size = int(cluster_size)
        self.n_clusters = max(1, self.d_ffn // self.cluster_size)
        self.clustered = bool(clustered)
        self.routers = nn.ModuleList(
            [LayerParticleRouter(self.d_model, self.rank, self.n_clusters) for _ in range(self.num_layers)]
        )
        self.register_buffer("perm", torch.arange(self.d_ffn, dtype=torch.int32).unsqueeze(0).repeat(self.num_layers, 1))
        self._c_buffers: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def set_layer_perm(self, layer_idx: int, perm_vec: torch.Tensor) -> None:
        self.perm[layer_idx].copy_(perm_vec.to(torch.int32))
        self.clustered = True

    def save_checkpoint(self, path: str = PARTICLE_CORE_PATH, meta: Optional[Dict[str, Any]] = None) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        state = {}
        for k, v in self.state_dict().items():
            state[k] = v.detach().cpu() if k == "perm" else v.detach().half().cpu()
        payload = {
            "num_layers": self.num_layers,
            "d_model": self.d_model,
            "d_ffn": self.d_ffn,
            "rank": self.rank,
            "cluster_size": self.cluster_size,
            "n_clusters": self.n_clusters,
            "clustered": self.clustered,
            "meta": dict(meta or {}),
            "state_dict": state,
        }
        tmp = path + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, path)
        return path

    @classmethod
    def load_checkpoint(cls, path: str = PARTICLE_CORE_PATH) -> Optional["ParticleCore14B"]:
        if not path or not os.path.isfile(path):
            return None
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
        core = cls(
            num_layers=int(payload.get("num_layers", 48)),
            d_model=int(payload.get("d_model", 5120)),
            d_ffn=int(payload.get("d_ffn", 13824)),
            rank=int(payload.get("rank", 64)),
            cluster_size=int(payload.get("cluster_size", 64)),
            clustered=bool(payload.get("clustered", False)),
        )
        sd = payload.get("state_dict", {})
        cast_sd = {
            k: (v.to(torch.int32) if k == "perm" else v.float())
            for k, v in sd.items()
        }
        core.load_state_dict(cast_sd)
        core.eval()
        return core

    def build_c_descriptors(
        self,
        min_keep_frac: float = 0.25,
        max_keep_frac: float = 0.50,
        energy_keep: float = 0.90,
        active_layers: Optional[List[bool]] = None,
        apply_perm: bool = True,
    ):
        """Returns persistent ctypes array `(ParticleLayerDescC * num_layers)` + keeps tensors pinned."""
        descs = (ParticleLayerDescC * self.num_layers)()
        self._c_buffers.clear()
        for l in range(self.num_layers):
            router = self.routers[l]
            u_t = router.u_proj.weight.detach().float().contiguous()   # (rank, d_model)
            v_t = router.v_proj.weight.detach().float().contiguous()   # (n_clusters, rank)
            b_t = router.v_proj.bias.detach().float().contiguous()     # (n_clusters,)
            p_t = self.perm[l].detach().to(torch.int32).contiguous() if (self.clustered and apply_perm) else None
            self._c_buffers.append((u_t, v_t, b_t, p_t))

            is_on = True if active_layers is None else bool(active_layers[l])
            descs[l] = ParticleLayerDescC(
                u_proj=u_t.data_ptr(),
                v_proj=v_t.data_ptr(),
                v_bias=b_t.data_ptr(),
                perm=(p_t.data_ptr() if p_t is not None else 0),
                rank=self.rank,
                n_clusters=self.n_clusters,
                cluster_size=self.cluster_size,
                min_keep_frac=float(min_keep_frac),
                max_keep_frac=float(max_keep_frac),
                energy_keep=float(energy_keep),
                active=1 if is_on else 0,
            )
        return descs
