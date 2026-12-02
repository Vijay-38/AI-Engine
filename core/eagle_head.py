"""
EAGLE / Medusa Hidden-State Multi-Token Predictor Head for 14B
================================================================
Attaches to `UnifiedForwardEngine`'s final RMS-normalized 48-layer hidden state
h_t (d_model=5120) and the newly sampled token t_{i+1} to predict the next K
tokens (t_{i+2} .. t_{i+5}) in < 3 ms on CPU using a compact active vocabulary
learned from empirical 14B generations (`data/tiers/learned_14b_common.json`).
"""

import json
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.usage_tiers import LEARNED_14B_FILE

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT_DIR, "models")
EAGLE_MODEL_PATH = os.path.join(MODELS_DIR, "eagle_14b_head.pt")
CORPUS_14B_FILE = os.path.join(ROOT_DIR, "data", "tiers", "corpus_14b.jsonl")
EAGLE_STATES_FILE = os.path.join(ROOT_DIR, "data", "tiers", "eagle_states.pt")


class EagleVocabMapper:
    """
    Bijective mapper between full 151,936 14B token IDs and a compact
    empirical output vocabulary (slot 0 reserved for <unk>).
    """

    def __init__(self, idx_to_id: List[int]):
        self.idx_to_id: List[int] = list(idx_to_id)
        if not self.idx_to_id or self.idx_to_id[0] != -1:
            self.idx_to_id = [-1] + [tid for tid in self.idx_to_id if tid >= 0]
        self.id_to_idx: Dict[int, int] = {
            tid: idx for idx, tid in enumerate(self.idx_to_id) if idx > 0 and tid >= 0
        }

    @property
    def size(self) -> int:
        return len(self.idx_to_id)

    def encode_id(self, token_id: int) -> int:
        return self.id_to_idx.get(int(token_id), 0)

    def encode_tensor(self, token_ids: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(token_ids, dtype=torch.long)
        flat_in = token_ids.view(-1).tolist()
        flat_out = [self.id_to_idx.get(int(t), 0) for t in flat_in]
        out.view(-1).copy_(torch.tensor(flat_out, dtype=torch.long))
        return out

    def decode_idx(self, compact_idx: int) -> int:
        if 0 < compact_idx < len(self.idx_to_id):
            return self.idx_to_id[compact_idx]
        return -1

    @classmethod
    def build_from_empirical(
        cls,
        max_vocab: int = 20000,
        extra_counts: Optional[Dict[int, int]] = None,
    ) -> "EagleVocabMapper":
        merged_counts: Dict[int, int] = {}
        if os.path.isfile(LEARNED_14B_FILE):
            try:
                with open(LEARNED_14B_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for k, v in data.get("token_counts", {}).items():
                    tid = int(k)
                    if tid >= 0:
                        merged_counts[tid] = merged_counts.get(tid, 0) + int(v)
            except Exception:
                pass
        if extra_counts:
            for tid, cnt in extra_counts.items():
                if tid >= 0:
                    merged_counts[tid] = merged_counts.get(tid, 0) + int(cnt)

        sorted_tids = [
            tid for tid, _ in sorted(merged_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
        if max_vocab > 1:
            sorted_tids = sorted_tids[: max_vocab - 1]
        return cls([-1] + sorted_tids)


class EagleStepBlock(nn.Module):
    """Compact residual SwiGLU step refinement block at d_draft width."""

    def __init__(self, d_draft: int, dropout: float = 0.0):
        super().__init__()
        self.dropout = float(dropout)
        self.norm = nn.LayerNorm(d_draft)
        self.w_gate_up = nn.Linear(d_draft, d_draft * 2, bias=False)
        self.w_down = nn.Linear(d_draft, d_draft, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        g, u = self.w_gate_up(h).chunk(2, dim=-1)
        act = F.silu(g) * u
        if self.dropout > 0.0 and self.training:
            act = F.dropout(act, p=self.dropout, training=True)
        out = self.w_down(act)
        if self.dropout > 0.0 and self.training:
            out = F.dropout(out, p=self.dropout, training=True)
        return x + out


class EagleMultiTokenHead(nn.Module):
    """
    Lightweight autoregressive EAGLE predictor trained on real 14B hidden states.

    Given normalized 14B hidden state h_t (at position i) and next_tok (t_{i+1}),
    unrolls K future predictions (t_{i+2}, ..., t_{i+K+1}) sharing weight-tied
    compact token embeddings for < 5 ms CPU draft latency.
    """

    def __init__(
        self,
        vocab_mapper: EagleVocabMapper,
        d_model: int = 5120,
        d_draft: int = 512,
        dropout: float = 0.0,
        num_blocks: int = 1,
        enable_feat_proj: bool = False,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_draft = int(d_draft)
        self.dropout = float(dropout)
        self.num_blocks = max(1, int(num_blocks))
        self.vocab_mapper = vocab_mapper
        v_size = vocab_mapper.size

        self.proj_h = nn.Linear(self.d_model, self.d_draft, bias=False)
        self.h_norm = nn.LayerNorm(self.d_draft)
        self.tok_emb = nn.Embedding(v_size, self.d_draft)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=self.d_draft ** -0.5)
        self.fuse = nn.Linear(self.d_draft * 2, self.d_draft, bias=False)
        self.fuse_norm = nn.LayerNorm(self.d_draft)
        self.step_blocks = nn.ModuleList(
            [EagleStepBlock(self.d_draft, dropout=self.dropout) for _ in range(self.num_blocks)]
        )
        self.out_norm = nn.LayerNorm(self.d_draft)
        self.lm_head = nn.Linear(self.d_draft, v_size, bias=False)
        # Weight tying halves parameter footprint & stabilizes training
        self.lm_head.weight = self.tok_emb.weight
        # Training-only auxiliary head to align predicted states with 14B h_{t+k}
        self.feat_proj: Optional[nn.Linear] = (
            nn.Linear(self.d_draft, self.d_model, bias=False) if enable_feat_proj else None
        )
        self.meta: Dict[str, object] = {}

    def init_state(self, h_norm_14b: torch.Tensor) -> torch.Tensor:
        """Project 14B normalized hidden state (..., d_model) into d_draft space."""
        h = self.h_norm(self.proj_h(h_norm_14b))
        if self.dropout > 0.0 and self.training:
            h = F.dropout(h, p=self.dropout, training=True)
        return h

    def _step_internal(
        self,
        state: torch.Tensor,
        prev_tok_compact: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one draft step and return (next_state, logits, normalized out_feat)."""
        e = self.tok_emb(prev_tok_compact)
        if self.dropout > 0.0 and self.training:
            e = F.dropout(e, p=self.dropout, training=True)
        mixed = self.fuse_norm(F.silu(self.fuse(torch.cat([state, e], dim=-1))))
        if self.dropout > 0.0 and self.training:
            mixed = F.dropout(mixed, p=self.dropout, training=True)
        next_state = state + mixed
        for blk in self.step_blocks:
            next_state = blk(next_state)
        out_feat = self.out_norm(next_state)
        if self.dropout > 0.0 and self.training:
            out_feat_drop = F.dropout(out_feat, p=self.dropout, training=True)
        else:
            out_feat_drop = out_feat
        logits = self.lm_head(out_feat_drop)
        return next_state, logits, out_feat

    def step(
        self,
        state: torch.Tensor,
        prev_tok_compact: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Advance one autoregressive draft step and emit compact vocab logits."""
        next_state, logits, _ = self._step_internal(state, prev_tok_compact)
        return next_state, logits

    def forward_unrolled(
        self,
        h_norm_batch: torch.Tensor,
        tok_seq_compact: torch.Tensor,
        scheduled_sample_prob: float = 0.0,
        return_features: bool = False,
    ):
        """
        Training forward across H = tok_seq_compact.size(1) - 1 steps.
        tok_seq_compact[:, 0] is input token t_{i+1}, and tok_seq_compact[:, k]
        is ground-truth target t_{i+1+k} for k = 1..H.
        """
        state = self.init_state(h_norm_batch)
        horizon = tok_seq_compact.size(1) - 1
        step_logits: List[torch.Tensor] = []
        step_feats: List[torch.Tensor] = []

        curr_in = tok_seq_compact[:, 0]
        for k in range(horizon):
            state, logits, out_feat = self._step_internal(state, curr_in)
            step_logits.append(logits)
            if return_features:
                step_feats.append(out_feat)
            if k + 1 < horizon:
                gt_next = tok_seq_compact[:, k + 1]
                if scheduled_sample_prob > 0.0:
                    pred_next = logits.argmax(dim=-1)
                    use_pred = torch.rand_like(gt_next.float()) < scheduled_sample_prob
                    # Never feed <unk> if argmax picked 0
                    use_pred = use_pred & (pred_next > 0)
                    curr_in = torch.where(use_pred, pred_next, gt_next)
                else:
                    curr_in = gt_next
        if return_features:
            return step_logits, step_feats
        return step_logits

    @torch.no_grad()
    def warm_start_from_14b(
        self,
        lm_head_weight: torch.Tensor,
        embed_weight: Optional[torch.Tensor] = None,
        blend_embed: float = 0.25,
    ) -> None:
        """
        Initialize `proj_h`, `tok_emb`/`lm_head`, and optional `feat_proj` from
        truncated SVD of Qwen-14B's real output/embedding geometry so training
        starts inside the true 14B token manifold instead of random Gaussian noise.
        """
        valid_ids = [tid for tid in self.vocab_mapper.idx_to_id[1:] if 0 <= tid < lm_head_weight.size(0)]
        if len(valid_ids) <= self.d_draft:
            return

        dev = self.proj_h.weight.device
        id_t = torch.tensor(valid_ids, dtype=torch.long, device=lm_head_weight.device)
        w_lm = lm_head_weight.index_select(0, id_t).to(device=dev, dtype=torch.float32)

        q = min(self.d_draft, w_lm.size(0) - 1, w_lm.size(1))
        u_mat, s_vals, v_mat = torch.svd_lowrank(w_lm, q=q, niter=4)

        # Initialize proj_h: (d_draft, d_model) <- V^T
        proj_w = torch.zeros_like(self.proj_h.weight, dtype=torch.float32)
        proj_w[:q, : v_mat.size(0)].copy_(v_mat.T)
        self.proj_h.weight.copy_(proj_w)

        if self.feat_proj is not None:
            fp_w = torch.zeros_like(self.feat_proj.weight, dtype=torch.float32)
            fp_w[: v_mat.size(0), :q].copy_(v_mat)
            self.feat_proj.weight.copy_(fp_w)

        # Initialize compact tok_emb / weight-tied lm_head from U * sqrt(S)
        target_std = self.d_draft ** -0.5
        emb_lm = u_mat * torch.sqrt(s_vals.clamp(min=1e-6)).unsqueeze(0)
        emb_lm = emb_lm * (target_std / emb_lm.std().clamp(min=1e-6))

        if embed_weight is not None and blend_embed > 0.0:
            emb_id_t = torch.tensor(valid_ids, dtype=torch.long, device=embed_weight.device)
            w_emb = embed_weight.index_select(0, emb_id_t).to(device=dev, dtype=torch.float32)
            emb_proj = w_emb @ v_mat
            emb_proj = emb_proj * (target_std / emb_proj.std().clamp(min=1e-6))
            emb_init = (1.0 - blend_embed) * emb_lm + blend_embed * emb_proj
        else:
            emb_init = emb_lm

        self.tok_emb.weight.zero_()
        self.tok_emb.weight[1 : 1 + len(valid_ids), :q].copy_(emb_init)

    @torch.no_grad()
    def predict_draft(
        self,
        h_norm_14b: torch.Tensor,
        next_tok_id: int,
        max_draft: int = 4,
        min_prob: float = 0.35,
        step_thresholds: Optional[Tuple[float, ...]] = None,
    ) -> List[Tuple[int, float]]:
        """
        Predict up to `max_draft` future 14B tokens (t_{i+2} ..) from the latest
        14B hidden state and accepted token. Stops early if probability drops below
        `step_thresholds[step_idx]` (when provided) or `min_prob`, or if <unk>
        (index 0) is top choice.
        """
        self.eval()
        h_in = h_norm_14b.float()
        if h_in.dim() == 1:
            h_in = h_in.unsqueeze(0)
        state = self.init_state(h_in)
        curr_idx = self.vocab_mapper.encode_id(next_tok_id)
        curr_t = torch.tensor([curr_idx], dtype=torch.long, device=state.device)

        drafts: List[Tuple[int, float]] = []
        for step_idx in range(max_draft):
            state, logits = self.step(state, curr_t)
            # Suppress slot 0 (<unk>) during drafting
            logits_valid = logits[0]
            probs = F.softmax(logits_valid, dim=-1)
            probs_masked = probs.clone()
            probs_masked[0] = 0.0
            best_prob, best_idx_t = probs_masked.max(dim=-1)
            best_idx = int(best_idx_t.item())
            prob_val = float(best_prob.item())
            real_tid = self.vocab_mapper.decode_idx(best_idx)
            thresh = (
                step_thresholds[step_idx]
                if (step_thresholds is not None and step_idx < len(step_thresholds))
                else min_prob
            )
            if real_tid < 0 or prob_val < thresh:
                break
            drafts.append((real_tid, prob_val))
            curr_t = torch.tensor([best_idx], dtype=torch.long, device=state.device)
        return drafts

    @torch.no_grad()
    def predict_branches(
        self,
        h_norm_14b: torch.Tensor,
        next_tok_id: int,
        top_k: int = 2,
        min_prob: float = 0.08,
    ) -> List[int]:
        """Return top-k next-token branch candidates for multi-branch verification."""
        self.eval()
        h_in = h_norm_14b.float()
        if h_in.dim() == 1:
            h_in = h_in.unsqueeze(0)
        state = self.init_state(h_in)
        curr_t = torch.tensor([self.vocab_mapper.encode_id(next_tok_id)], dtype=torch.long, device=state.device)
        _, logits = self.step(state, curr_t)
        probs = F.softmax(logits[0], dim=-1)
        probs[0] = 0.0
        vals, idxs = torch.topk(probs, k=min(top_k + 2, probs.size(-1)))
        out: List[int] = []
        for val, idx in zip(vals.tolist(), idxs.tolist()):
            if val < min_prob:
                continue
            tid = self.vocab_mapper.decode_idx(idx)
            if tid >= 0 and tid not in out:
                out.append(tid)
                if len(out) >= top_k:
                    break
        return out

    def save_checkpoint(self, path: str = EAGLE_MODEL_PATH, meta: Optional[Dict[str, object]] = None) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "arch_version": 2,
            "d_model": self.d_model,
            "d_draft": self.d_draft,
            "num_blocks": self.num_blocks,
            "dropout": self.dropout,
            "idx_to_id": self.vocab_mapper.idx_to_id,
            "state_dict": {
                k: v.half().cpu()
                for k, v in self.state_dict().items()
                if not k.startswith("feat_proj.")
            },
            "meta": meta if meta is not None else self.meta,
        }
        tmp_path = path + ".tmp"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)

    @classmethod
    def load_checkpoint(cls, path: str = EAGLE_MODEL_PATH) -> "EagleMultiTokenHead":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        mapper = EagleVocabMapper(payload["idx_to_id"])
        num_blocks = int(payload.get("num_blocks", 1))
        model = cls(
            vocab_mapper=mapper,
            d_model=int(payload["d_model"]),
            d_draft=int(payload["d_draft"]),
            dropout=float(payload.get("dropout", 0.0)),
            num_blocks=num_blocks,
            enable_feat_proj=False,
        )
        fp32_state: Dict[str, torch.Tensor] = {}
        for k, v in payload["state_dict"].items():
            if k.startswith("feat_proj."):
                continue
            new_k = k.replace("step_block.", "step_blocks.0.", 1) if k.startswith("step_block.") else k
            fp32_state[new_k] = v.float()
        model.load_state_dict(fp32_state, strict=True)
        model.meta = dict(payload.get("meta", {}))
        model.eval()
        return model

    @classmethod
    def try_load_default(cls, path: str = EAGLE_MODEL_PATH) -> Optional["EagleMultiTokenHead"]:
        if not os.path.isfile(path):
            return None
        try:
            return cls.load_checkpoint(path)
        except Exception:
            return None
