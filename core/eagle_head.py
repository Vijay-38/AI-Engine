"""
EAGLE / Medusa Hidden-State Multi-Token Predictor Head for 14B
================================================================
Attaches to `UnifiedForwardEngine`'s final RMS-normalized 48-layer hidden state
h_t (d_model=5120) and the newly sampled token t_{i+1} to predict the next K
tokens (t_{i+2} .. t_{i+5}) in < 3 ms on CPU using a compact active vocabulary
learned from empirical 14B generations (`data/tiers/learned_14b_common.json`).
"""

import ctypes
import json
import os
import platform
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


class EagleContextAttention(nn.Module):
    """
    Lightweight multi-head cross-attention from the draft state over the recent
    causal token window (up to `max_ctx_len` tokens ending at the current token).
    Adds ~0.05 ms on CPU while giving explicit visibility into syntax/context.
    """

    def __init__(self, d_draft: int, max_ctx_len: int = 8, dropout: float = 0.0):
        super().__init__()
        self.d_draft = int(d_draft)
        self.max_ctx_len = max(1, int(max_ctx_len))
        self.dropout = float(dropout)
        # Pick largest divisor <= 8 so any d_draft works cleanly
        n_heads = 1
        for h in (8, 4, 2):
            if self.d_draft % h == 0:
                n_heads = h
                break
        self.n_heads = n_heads
        self.head_dim = self.d_draft // self.n_heads

        self.pos_emb = nn.Embedding(self.max_ctx_len, self.d_draft)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
        self.q_norm = nn.LayerNorm(self.d_draft)
        self.kv_norm = nn.LayerNorm(self.d_draft)
        self.q_proj = nn.Linear(self.d_draft, self.d_draft, bias=False)
        self.k_proj = nn.Linear(self.d_draft, self.d_draft, bias=False)
        self.v_proj = nn.Linear(self.d_draft, self.d_draft, bias=False)
        self.out_proj = nn.Linear(self.d_draft, self.d_draft, bias=False)

    def forward(
        self,
        query_state: torch.Tensor,
        ctx_tokens: torch.Tensor,
        tok_emb: nn.Embedding,
    ) -> torch.Tensor:
        bsz, seq_len = ctx_tokens.shape
        seq_len = min(seq_len, self.max_ctx_len)
        ctx_slice = ctx_tokens[:, -seq_len:]

        e_ctx = tok_emb(ctx_slice)
        start_pos = self.max_ctx_len - seq_len
        pos_ids = torch.arange(start_pos, self.max_ctx_len, device=ctx_slice.device, dtype=torch.long)
        kv_in = self.kv_norm(e_ctx + self.pos_emb(pos_ids).unsqueeze(0))

        q = self.q_proj(self.q_norm(query_state)).view(bsz, 1, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        pad_mask = (ctx_slice == 0).view(bsz, 1, 1, seq_len)
        has_valid = (ctx_slice != 0).any(dim=-1)
        scores = scores.masked_fill(pad_mask & has_valid.view(bsz, 1, 1, 1), -1e4)

        attn = F.softmax(scores, dim=-1)
        if self.dropout > 0.0 and self.training:
            attn = F.dropout(attn, p=self.dropout, training=True)

        ctx_vec = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, self.d_draft)
        ctx_vec = ctx_vec * has_valid.to(ctx_vec.dtype).unsqueeze(-1)
        out = self.out_proj(ctx_vec)
        if self.dropout > 0.0 and self.training:
            out = F.dropout(out, p=self.dropout, training=True)
        return query_state + out


class EagleMultiTokenHead(nn.Module):
    """
    Lightweight autoregressive EAGLE predictor trained on real 14B hidden states.

    Given normalized 14B hidden state h_t (at position i) and next_tok (t_{i+1}),
    optionally conditioned via causal cross-attention over recent tokens, unrolls
    K future predictions (t_{i+2}, ..., t_{i+K+1}) in < 5 ms on CPU.
    """

    def __init__(
        self,
        vocab_mapper: EagleVocabMapper,
        d_model: int = 5120,
        d_draft: int = 512,
        dropout: float = 0.0,
        num_blocks: int = 1,
        enable_feat_proj: bool = False,
        use_ctx_attn: bool = False,
        max_ctx_len: int = 8,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_draft = int(d_draft)
        self.dropout = float(dropout)
        self.num_blocks = max(1, int(num_blocks))
        self.use_ctx_attn = bool(use_ctx_attn)
        self.max_ctx_len = max(1, int(max_ctx_len))
        self.vocab_mapper = vocab_mapper
        v_size = vocab_mapper.size

        self.proj_h = nn.Linear(self.d_model, self.d_draft, bias=False)
        self.h_norm = nn.LayerNorm(self.d_draft)
        self.tok_emb = nn.Embedding(v_size, self.d_draft)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=self.d_draft ** -0.5)
        self.ctx_attn: Optional[EagleContextAttention] = (
            EagleContextAttention(self.d_draft, max_ctx_len=self.max_ctx_len, dropout=self.dropout)
            if self.use_ctx_attn
            else None
        )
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
        self._cpp_lib = None
        self._cpp_struct = None
        self._cpp_keepalive: List[object] = []

    def init_state(
        self,
        h_norm_14b: torch.Tensor,
        h_noise_std: float = 0.0,
        h_input_drop: float = 0.0,
    ) -> torch.Tensor:
        """Project 14B normalized hidden state (..., d_model) into d_draft space."""
        h_in = h_norm_14b
        if self.training:
            if h_noise_std > 0.0:
                h_rms = h_in.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)
                h_in = h_in + h_noise_std * h_rms * torch.randn_like(h_in)
            if h_input_drop > 0.0:
                h_in = F.dropout(h_in, p=h_input_drop, training=True)
        h = self.h_norm(self.proj_h(h_in))
        if self.dropout > 0.0 and self.training:
            h = F.dropout(h, p=self.dropout, training=True)
        return h

    def _step_internal(
        self,
        state: torch.Tensor,
        prev_tok_compact: torch.Tensor,
        ctx_window: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one draft step and return (next_state, logits, normalized out_feat)."""
        if self.ctx_attn is not None and ctx_window is not None:
            state = self.ctx_attn(state, ctx_window, self.tok_emb)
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
        ctx_window: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Advance one autoregressive draft step and emit compact vocab logits."""
        next_state, logits, _ = self._step_internal(state, prev_tok_compact, ctx_window=ctx_window)
        return next_state, logits

    def _encode_recent_tokens(
        self,
        recent_tokens: Optional[List[int]],
        next_tok_id: int,
        device: torch.device,
    ) -> torch.Tensor:
        raw = list(recent_tokens) if recent_tokens else [next_tok_id]
        if not raw or raw[-1] != next_tok_id:
            raw = raw + [next_tok_id]
        raw = raw[-self.max_ctx_len :]
        encoded = [self.vocab_mapper.encode_id(t) for t in raw]
        pad_len = self.max_ctx_len - len(encoded)
        if pad_len > 0:
            encoded = [0] * pad_len + encoded
        return torch.tensor([encoded], dtype=torch.long, device=device)

    def forward_unrolled(
        self,
        h_norm_batch: torch.Tensor,
        tok_seq_compact: torch.Tensor,
        scheduled_sample_prob: float = 0.0,
        return_features: bool = False,
        ctx_tokens: Optional[torch.Tensor] = None,
        h_noise_std: float = 0.0,
        h_input_drop: float = 0.0,
    ):
        """
        Training forward across H = tok_seq_compact.size(1) - 1 steps.
        tok_seq_compact[:, 0] is input token t_{i+1}, and tok_seq_compact[:, k]
        is ground-truth target t_{i+1+k} for k = 1..H.
        """
        state = self.init_state(h_norm_batch, h_noise_std=h_noise_std, h_input_drop=h_input_drop)
        horizon = tok_seq_compact.size(1) - 1
        step_logits: List[torch.Tensor] = []
        step_feats: List[torch.Tensor] = []

        curr_in = tok_seq_compact[:, 0]
        ctx_win = ctx_tokens
        for k in range(horizon):
            state, logits, out_feat = self._step_internal(state, curr_in, ctx_window=ctx_win)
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
                if ctx_win is not None:
                    ctx_win = torch.cat([ctx_win[:, 1:], curr_in.unsqueeze(1)], dim=1)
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
        recent_tokens: Optional[List[int]] = None,
    ) -> List[Tuple[int, float]]:
        """
        Predict up to `max_draft` future 14B tokens (t_{i+2} ..) from the latest
        14B hidden state, accepted token, and optional recent context window.
        """
        self.eval()
        if not self.training and self._cpp_struct is None and h_norm_14b.device.type == "cpu":
            self.init_cpp_backend()
        if (
            not self.training
            and self._cpp_struct is not None
            and self._cpp_lib is not None
            and h_norm_14b.device.type == "cpu"
        ):
            h_vec = h_norm_14b.detach().float().view(-1)
            if not h_vec.is_contiguous():
                h_vec = h_vec.contiguous()
            curr_idx = self.vocab_mapper.encode_id(next_tok_id)
            ctx_arr = (ctypes.c_int32 * self.max_ctx_len)()
            ctx_len = 0
            if self.ctx_attn is not None:
                raw = list(recent_tokens) if recent_tokens else [next_tok_id]
                if not raw or raw[-1] != next_tok_id:
                    raw = raw + [next_tok_id]
                raw = raw[-self.max_ctx_len :]
                encoded = [self.vocab_mapper.encode_id(t) for t in raw]
                pad_len = self.max_ctx_len - len(encoded)
                if pad_len > 0:
                    encoded = [0] * pad_len + encoded
                for i, v in enumerate(encoded):
                    ctx_arr[i] = int(v)
                ctx_len = self.max_ctx_len
            n_thresh = len(step_thresholds) if step_thresholds else 0
            thresh_arr = (ctypes.c_float * max(1, n_thresh))()
            if step_thresholds:
                for i, v in enumerate(step_thresholds):
                    thresh_arr[i] = float(v)
            out_ids = (ctypes.c_int32 * max(1, max_draft))()
            out_probs = (ctypes.c_float * max(1, max_draft))()
            cnt = self._cpp_lib.eagle_predict_draft_i8(
                ctypes.byref(self._cpp_struct),
                h_vec.data_ptr(),
                int(curr_idx),
                ctx_arr if ctx_len > 0 else None,
                int(ctx_len),
                int(max_draft),
                thresh_arr if n_thresh > 0 else None,
                int(n_thresh),
                ctypes.c_float(float(min_prob)),
                out_ids,
                out_probs,
            )
            drafts_cpp: List[Tuple[int, float]] = []
            for i in range(int(cnt)):
                real_tid = self.vocab_mapper.decode_idx(int(out_ids[i]))
                if real_tid < 0:
                    break
                drafts_cpp.append((real_tid, float(out_probs[i])))
            return drafts_cpp

        h_in = h_norm_14b.float()
        if h_in.dim() == 1:
            h_in = h_in.unsqueeze(0)
        state = self.init_state(h_in)
        curr_idx = self.vocab_mapper.encode_id(next_tok_id)
        curr_t = torch.tensor([curr_idx], dtype=torch.long, device=state.device)
        ctx_win = (
            self._encode_recent_tokens(recent_tokens, next_tok_id, state.device)
            if self.ctx_attn is not None
            else None
        )

        drafts: List[Tuple[int, float]] = []
        for step_idx in range(max_draft):
            state, logits = self.step(state, curr_t, ctx_window=ctx_win)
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
            if ctx_win is not None:
                ctx_win = torch.cat([ctx_win[:, 1:], curr_t.unsqueeze(1)], dim=1)
        return drafts

    @torch.no_grad()
    def predict_branches(
        self,
        h_norm_14b: torch.Tensor,
        next_tok_id: int,
        top_k: int = 2,
        min_prob: float = 0.08,
        recent_tokens: Optional[List[int]] = None,
    ) -> List[int]:
        """Return top-k next-token branch candidates for multi-branch verification."""
        self.eval()
        if not self.training and self._cpp_struct is None and h_norm_14b.device.type == "cpu":
            self.init_cpp_backend()
        if (
            not self.training
            and self._cpp_struct is not None
            and self._cpp_lib is not None
            and h_norm_14b.device.type == "cpu"
        ):
            h_vec = h_norm_14b.detach().float().view(-1)
            if not h_vec.is_contiguous():
                h_vec = h_vec.contiguous()
            curr_idx = self.vocab_mapper.encode_id(next_tok_id)
            ctx_arr = (ctypes.c_int32 * self.max_ctx_len)()
            ctx_len = 0
            if self.ctx_attn is not None:
                raw = list(recent_tokens) if recent_tokens else [next_tok_id]
                if not raw or raw[-1] != next_tok_id:
                    raw = raw + [next_tok_id]
                raw = raw[-self.max_ctx_len :]
                encoded = [self.vocab_mapper.encode_id(t) for t in raw]
                pad_len = self.max_ctx_len - len(encoded)
                if pad_len > 0:
                    encoded = [0] * pad_len + encoded
                for i, v in enumerate(encoded):
                    ctx_arr[i] = int(v)
                ctx_len = self.max_ctx_len
            out_ids = (ctypes.c_int32 * max(1, top_k))()
            cnt = self._cpp_lib.eagle_predict_branches_i8(
                ctypes.byref(self._cpp_struct),
                h_vec.data_ptr(),
                int(curr_idx),
                ctx_arr if ctx_len > 0 else None,
                int(ctx_len),
                int(top_k),
                ctypes.c_float(float(min_prob)),
                out_ids,
            )
            out_cpp: List[int] = []
            for i in range(int(cnt)):
                tid = self.vocab_mapper.decode_idx(int(out_ids[i]))
                if tid >= 0 and tid not in out_cpp:
                    out_cpp.append(tid)
            return out_cpp

        h_in = h_norm_14b.float()
        if h_in.dim() == 1:
            h_in = h_in.unsqueeze(0)
        state = self.init_state(h_in)
        curr_t = torch.tensor([self.vocab_mapper.encode_id(next_tok_id)], dtype=torch.long, device=state.device)
        ctx_win = (
            self._encode_recent_tokens(recent_tokens, next_tok_id, state.device)
            if self.ctx_attn is not None
            else None
        )
        _, logits = self.step(state, curr_t, ctx_window=ctx_win)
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
        # Skip training-only feat_proj and duplicate weight-tied lm_head.weight (~37 MB saved)
        state_clean = {
            k: v.half().cpu()
            for k, v in self.state_dict().items()
            if not k.startswith("feat_proj.") and k != "lm_head.weight"
        }
        payload = {
            "arch_version": 3 if self.use_ctx_attn else 2,
            "d_model": self.d_model,
            "d_draft": self.d_draft,
            "num_blocks": self.num_blocks,
            "use_ctx_attn": self.use_ctx_attn,
            "max_ctx_len": self.max_ctx_len,
            "dropout": self.dropout,
            "idx_to_id": self.vocab_mapper.idx_to_id,
            "state_dict": state_clean,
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
        use_ctx_attn = bool(payload.get("use_ctx_attn", False))
        max_ctx_len = int(payload.get("max_ctx_len", 8))
        model = cls(
            vocab_mapper=mapper,
            d_model=int(payload["d_model"]),
            d_draft=int(payload["d_draft"]),
            dropout=float(payload.get("dropout", 0.0)),
            num_blocks=num_blocks,
            enable_feat_proj=False,
            use_ctx_attn=use_ctx_attn,
            max_ctx_len=max_ctx_len,
        )
        fp32_state: Dict[str, torch.Tensor] = {}
        for k, v in payload["state_dict"].items():
            if k.startswith("feat_proj."):
                continue
            new_k = k.replace("step_block.", "step_blocks.0.", 1) if k.startswith("step_block.") else k
            fp32_state[new_k] = v.float()
        if "lm_head.weight" not in fp32_state and "tok_emb.weight" in fp32_state:
            fp32_state["lm_head.weight"] = fp32_state["tok_emb.weight"]
        model.load_state_dict(fp32_state, strict=True)
        model.lm_head.weight = model.tok_emb.weight
        model.meta = dict(payload.get("meta", {}))
        model.eval()
        model.init_cpp_backend()
        return model

    def init_cpp_backend(self) -> bool:
        """Quantize linear weights to per-row symmetric INT8 and bind C++ AVX2 kernel."""
        if self._cpp_struct is not None:
            return True
        lib_name = "libquant_gemv.dll" if platform.system() == "Windows" else "libquant_gemv.so"
        lib_path = os.path.join(ROOT_DIR, "csrc", lib_name)
        if not os.path.isfile(lib_path):
            return False
        try:
            lib = ctypes.CDLL(lib_path)
            if not hasattr(lib, "eagle_predict_draft_i8") or not hasattr(lib, "eagle_predict_branches_i8"):
                return False
        except Exception:
            return False

        class _EagleCppWeights(ctypes.Structure):
            _fields_ = [
                ("d_model", ctypes.c_int),
                ("d_draft", ctypes.c_int),
                ("vocab_size", ctypes.c_int),
                ("num_blocks", ctypes.c_int),
                ("use_ctx_attn", ctypes.c_int),
                ("max_ctx_len", ctypes.c_int),
                ("n_heads", ctypes.c_int),
                ("proj_h_q", ctypes.c_void_p),
                ("proj_h_s", ctypes.c_void_p),
                ("h_norm_w", ctypes.c_void_p),
                ("h_norm_b", ctypes.c_void_p),
                ("ctx_pos_emb", ctypes.c_void_p),
                ("ctx_q_norm_w", ctypes.c_void_p),
                ("ctx_q_norm_b", ctypes.c_void_p),
                ("ctx_kv_norm_w", ctypes.c_void_p),
                ("ctx_kv_norm_b", ctypes.c_void_p),
                ("ctx_q_q", ctypes.c_void_p),
                ("ctx_q_s", ctypes.c_void_p),
                ("ctx_k_q", ctypes.c_void_p),
                ("ctx_k_s", ctypes.c_void_p),
                ("ctx_v_q", ctypes.c_void_p),
                ("ctx_v_s", ctypes.c_void_p),
                ("ctx_o_q", ctypes.c_void_p),
                ("ctx_o_s", ctypes.c_void_p),
                ("fuse_q", ctypes.c_void_p),
                ("fuse_s", ctypes.c_void_p),
                ("fuse_norm_w", ctypes.c_void_p),
                ("fuse_norm_b", ctypes.c_void_p),
                ("blk_norm_w", ctypes.c_void_p),
                ("blk_norm_b", ctypes.c_void_p),
                ("blk_gu_q", ctypes.c_void_p),
                ("blk_gu_s", ctypes.c_void_p),
                ("blk_down_q", ctypes.c_void_p),
                ("blk_down_s", ctypes.c_void_p),
                ("out_norm_w", ctypes.c_void_p),
                ("out_norm_b", ctypes.c_void_p),
                ("tok_emb_f32", ctypes.c_void_p),
                ("lm_head_q", ctypes.c_void_p),
                ("lm_head_s", ctypes.c_void_p),
            ]

        lib.eagle_predict_draft_i8.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.eagle_predict_draft_i8.restype = ctypes.c_int

        lib.eagle_predict_branches_i8.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_void_p,
        ]
        lib.eagle_predict_branches_i8.restype = ctypes.c_int

        keep: List[object] = []

        def _f32(t: torch.Tensor) -> int:
            c = t.detach().to(device="cpu", dtype=torch.float32).contiguous()
            keep.append(c)
            return c.data_ptr()

        def _q_i8(t: torch.Tensor) -> Tuple[int, int]:
            w = t.detach().to(device="cpu", dtype=torch.float32).contiguous()
            max_abs = w.abs().amax(dim=1).clamp(min=1e-8)
            sc = (max_abs / 127.0).contiguous()
            wq = torch.clamp(torch.round(w / sc.unsqueeze(1)), -127, 127).to(torch.int8).contiguous()
            keep.append(wq)
            keep.append(sc)
            return wq.data_ptr(), sc.data_ptr()

        ew = _EagleCppWeights()
        ew.d_model = int(self.d_model)
        ew.d_draft = int(self.d_draft)
        ew.vocab_size = int(self.vocab_mapper.size)
        ew.num_blocks = int(self.num_blocks)
        ew.use_ctx_attn = 1 if self.ctx_attn is not None else 0
        ew.max_ctx_len = int(self.max_ctx_len)
        ew.n_heads = int(self.ctx_attn.n_heads) if self.ctx_attn is not None else 1

        ew.proj_h_q, ew.proj_h_s = _q_i8(self.proj_h.weight)
        ew.h_norm_w = _f32(self.h_norm.weight)
        ew.h_norm_b = _f32(self.h_norm.bias)

        if self.ctx_attn is not None:
            ew.ctx_pos_emb = _f32(self.ctx_attn.pos_emb.weight)
            ew.ctx_q_norm_w = _f32(self.ctx_attn.q_norm.weight)
            ew.ctx_q_norm_b = _f32(self.ctx_attn.q_norm.bias)
            ew.ctx_kv_norm_w = _f32(self.ctx_attn.kv_norm.weight)
            ew.ctx_kv_norm_b = _f32(self.ctx_attn.kv_norm.bias)
            ew.ctx_q_q, ew.ctx_q_s = _q_i8(self.ctx_attn.q_proj.weight)
            ew.ctx_k_q, ew.ctx_k_s = _q_i8(self.ctx_attn.k_proj.weight)
            ew.ctx_v_q, ew.ctx_v_s = _q_i8(self.ctx_attn.v_proj.weight)
            ew.ctx_o_q, ew.ctx_o_s = _q_i8(self.ctx_attn.out_proj.weight)

        ew.fuse_q, ew.fuse_s = _q_i8(self.fuse.weight)
        ew.fuse_norm_w = _f32(self.fuse_norm.weight)
        ew.fuse_norm_b = _f32(self.fuse_norm.bias)

        nb = len(self.step_blocks)
        blk_nw_arr = (ctypes.c_void_p * nb)()
        blk_nb_arr = (ctypes.c_void_p * nb)()
        blk_guq_arr = (ctypes.c_void_p * nb)()
        blk_gus_arr = (ctypes.c_void_p * nb)()
        blk_dq_arr = (ctypes.c_void_p * nb)()
        blk_ds_arr = (ctypes.c_void_p * nb)()
        for bi, blk in enumerate(self.step_blocks):
            blk_nw_arr[bi] = _f32(blk.norm.weight)
            blk_nb_arr[bi] = _f32(blk.norm.bias)
            blk_guq_arr[bi], blk_gus_arr[bi] = _q_i8(blk.w_gate_up.weight)
            blk_dq_arr[bi], blk_ds_arr[bi] = _q_i8(blk.w_down.weight)
        keep.extend([blk_nw_arr, blk_nb_arr, blk_guq_arr, blk_gus_arr, blk_dq_arr, blk_ds_arr])
        ew.blk_norm_w = ctypes.cast(blk_nw_arr, ctypes.c_void_p)
        ew.blk_norm_b = ctypes.cast(blk_nb_arr, ctypes.c_void_p)
        ew.blk_gu_q = ctypes.cast(blk_guq_arr, ctypes.c_void_p)
        ew.blk_gu_s = ctypes.cast(blk_gus_arr, ctypes.c_void_p)
        ew.blk_down_q = ctypes.cast(blk_dq_arr, ctypes.c_void_p)
        ew.blk_down_s = ctypes.cast(blk_ds_arr, ctypes.c_void_p)

        ew.out_norm_w = _f32(self.out_norm.weight)
        ew.out_norm_b = _f32(self.out_norm.bias)
        ew.tok_emb_f32 = _f32(self.tok_emb.weight)
        ew.lm_head_q, ew.lm_head_s = _q_i8(self.tok_emb.weight)

        self._cpp_lib = lib
        self._cpp_struct = ew
        self._cpp_keepalive = keep
        return True

    @classmethod
    def try_load_default(cls, path: str = EAGLE_MODEL_PATH) -> Optional["EagleMultiTokenHead"]:
        if not os.path.isfile(path):
            return None
        try:
            return cls.load_checkpoint(path)
        except Exception:
            return None
