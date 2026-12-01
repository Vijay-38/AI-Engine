"""
Rolling & Quantized Key-Value (KV) Cache for MyAi Engine.
Eliminates O(N^2) attention recomputations during multi-turn generation
by caching key and value projections in pre-allocated circular/rolling buffers.
Supports 8-bit (INT8) per-head quantization, slashing KV RAM footprint by ~73.5%.
"""

import torch
from typing import Optional, Tuple, Dict, Any, List, Set


class KVCache:
    """
    Pre-allocated rolling Key-Value Cache for transformer attention layers.
    Supports INT8 per-head quantization to slash RAM footprint on 8GB laptops.
    """
    def __init__(
        self,
        num_layers: int,
        batch_size: int = 1,
        num_kv_heads: int = 2,
        head_dim: int = 64,
        max_seq_len: int = 2048,
        dtype: torch.dtype = torch.float32,
        device: str = "cpu",
        quantize_mode: str = "none"  # "none", "fp16", or "int8"
    ):
        self.num_layers = num_layers
        self.batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.device = device
        self.quantize_mode = quantize_mode.lower()
        self.current_seq_len = 0

        if self.quantize_mode == "int8":
            # Allocate 1-byte INT8 tensors + per-token scale factors
            self.k_cache = [
                torch.zeros(batch_size, num_kv_heads, max_seq_len, head_dim, dtype=torch.int8, device=device)
                for _ in range(num_layers)
            ]
            self.v_cache = [
                torch.zeros(batch_size, num_kv_heads, max_seq_len, head_dim, dtype=torch.int8, device=device)
                for _ in range(num_layers)
            ]
            self.k_scales = [
                torch.ones(batch_size, num_kv_heads, max_seq_len, 1, dtype=torch.float32, device=device)
                for _ in range(num_layers)
            ]
            self.v_scales = [
                torch.ones(batch_size, num_kv_heads, max_seq_len, 1, dtype=torch.float32, device=device)
                for _ in range(num_layers)
            ]
        elif self.quantize_mode == "fp16":
            self.k_cache = [
                torch.zeros(batch_size, num_kv_heads, max_seq_len, head_dim, dtype=torch.float16, device=device)
                for _ in range(num_layers)
            ]
            self.v_cache = [
                torch.zeros(batch_size, num_kv_heads, max_seq_len, head_dim, dtype=torch.float16, device=device)
                for _ in range(num_layers)
            ]
            self.k_scales = None
            self.v_scales = None
        else: # "none" / float32
            self.k_cache = [
                torch.zeros(batch_size, num_kv_heads, max_seq_len, head_dim, dtype=dtype, device=device)
                for _ in range(num_layers)
            ]
            self.v_cache = [
                torch.zeros(batch_size, num_kv_heads, max_seq_len, head_dim, dtype=dtype, device=device)
                for _ in range(num_layers)
            ]
            self.k_scales = None
            self.v_scales = None

    def reset(self):
        """Resets sequence length pointer without reallocating buffers."""
        self.current_seq_len = 0
        for i in range(self.num_layers):
            self.k_cache[i].zero_()
            self.v_cache[i].zero_()
            if self.quantize_mode == "int8":
                self.k_scales[i].fill_(1.0)
                self.v_scales[i].fill_(1.0)

    def evict_oldest(self, num_tokens: int):
        """
        Evicts oldest tokens from circular buffer to immediately release RAM pressure.
        """
        if num_tokens <= 0 or self.current_seq_len == 0:
            return
        evict_count = min(num_tokens, self.current_seq_len)
        for i in range(self.num_layers):
            self.k_cache[i] = torch.roll(self.k_cache[i], shifts=-evict_count, dims=2)
            self.v_cache[i] = torch.roll(self.v_cache[i], shifts=-evict_count, dims=2)
            if self.quantize_mode == "int8":
                self.k_scales[i] = torch.roll(self.k_scales[i], shifts=-evict_count, dims=2)
                self.v_scales[i] = torch.roll(self.v_scales[i], shifts=-evict_count, dims=2)
        self.current_seq_len = max(0, self.current_seq_len - evict_count)

    def rollback_to(self, target_len: int):
        """
        Rewinds sequence pointer for speculative decoding rejection recovery.
        Zeroes out invalidated tokens without reallocating buffers.
        """
        target_len = max(0, min(target_len, self.current_seq_len))
        for i in range(self.num_layers):
            self.k_cache[i][:, :, target_len:self.current_seq_len, :].zero_()
            self.v_cache[i][:, :, target_len:self.current_seq_len, :].zero_()
        self.current_seq_len = target_len
        if hasattr(self, "_active_layers_seen"):
            self._active_layers_seen.clear()

    def update(
        self,
        layer_idx: int,
        new_k: torch.Tensor,
        new_v: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Appends new K and V tokens at the current sequence pointer and returns
        the active slice of all cached K and V tensors up to the updated length.
        """
        new_tokens = new_k.shape[2]
        start_pos = self.current_seq_len
        end_pos = start_pos + new_tokens

        if end_pos > self.max_seq_len:
            # Rolling eviction: shift buffer left by overflow amount
            overflow = end_pos - self.max_seq_len
            self.k_cache[layer_idx] = torch.roll(self.k_cache[layer_idx], shifts=-overflow, dims=2)
            self.v_cache[layer_idx] = torch.roll(self.v_cache[layer_idx], shifts=-overflow, dims=2)
            if self.quantize_mode == "int8":
                self.k_scales[layer_idx] = torch.roll(self.k_scales[layer_idx], shifts=-overflow, dims=2)
                self.v_scales[layer_idx] = torch.roll(self.v_scales[layer_idx], shifts=-overflow, dims=2)
            start_pos = self.max_seq_len - new_tokens
            end_pos = self.max_seq_len

        if self.quantize_mode == "int8":
            # Dynamic per-head, per-token scaling
            k_max = torch.amax(torch.abs(new_k), dim=-1, keepdim=True).clamp(min=1e-5)
            v_max = torch.amax(torch.abs(new_v), dim=-1, keepdim=True).clamp(min=1e-5)
            k_scale = k_max / 127.0
            v_scale = v_max / 127.0

            q_k = torch.clamp(torch.round(new_k / k_scale), -128, 127).to(torch.int8)
            q_v = torch.clamp(torch.round(new_v / v_scale), -128, 127).to(torch.int8)

            self.k_cache[layer_idx][:, :, start_pos:end_pos, :] = q_k
            self.v_cache[layer_idx][:, :, start_pos:end_pos, :] = q_v
            self.k_scales[layer_idx][:, :, start_pos:end_pos, :] = k_scale
            self.v_scales[layer_idx][:, :, start_pos:end_pos, :] = v_scale
        elif self.quantize_mode == "fp16":
            self.k_cache[layer_idx][:, :, start_pos:end_pos, :] = new_k.to(torch.float16)
            self.v_cache[layer_idx][:, :, start_pos:end_pos, :] = new_v.to(torch.float16)
        else:
            self.k_cache[layer_idx][:, :, start_pos:end_pos, :] = new_k
            self.v_cache[layer_idx][:, :, start_pos:end_pos, :] = new_v

        # Advance sequence pointer when all active layers or last layer are reached
        if not hasattr(self, "_active_layers_seen"):
            self._active_layers_seen = set()
        self._active_layers_seen.add(layer_idx)
        if layer_idx >= self.num_layers - 1 or len(self._active_layers_seen) >= self.num_layers:
            self.current_seq_len = min(end_pos, self.max_seq_len)
            self._active_layers_seen.clear()

        # Return active cached slice in float32 for attention computation
        active_len = min(end_pos, self.max_seq_len)
        if self.quantize_mode == "int8":
            active_k = self.k_cache[layer_idx][:, :, :active_len, :].to(torch.float32) * self.k_scales[layer_idx][:, :, :active_len, :]
            active_v = self.v_cache[layer_idx][:, :, :active_len, :].to(torch.float32) * self.v_scales[layer_idx][:, :, :active_len, :]
        elif self.quantize_mode == "fp16":
            active_k = self.k_cache[layer_idx][:, :, :active_len, :].to(torch.float32)
            active_v = self.v_cache[layer_idx][:, :, :active_len, :].to(torch.float32)
        else:
            active_k = self.k_cache[layer_idx][:, :, :active_len, :]
            active_v = self.v_cache[layer_idx][:, :, :active_len, :]

        return active_k, active_v

    @property
    def memory_footprint_mb(self) -> float:
        """Calculates exact memory allocated for the KV cache in Megabytes."""
        total_elems = self.num_layers * 2 * (self.batch_size * self.num_kv_heads * self.max_seq_len * self.head_dim)
        if self.quantize_mode == "int8":
            # 1 byte per elem + scale factors (4 bytes per head_dim elems)
            bytes_total = total_elems * 1 + (total_elems // self.head_dim) * 4
        elif self.quantize_mode == "fp16":
            bytes_total = total_elems * 2
        else:
            bytes_total = total_elems * 4
        return bytes_total / (1024 * 1024)


# ============================================================================
# ZERO-ALLOCATION MEMORY POOL & ACTIVATION SCRATCHPAD
# ============================================================================

class ActivationScratchpad:
    """
    Fixed-size pre-allocated scratchpad memory pool for transformer layer forward passes.
    Reuses memory across layers rather than triggering continuous dynamic heap allocations.
    """
    def __init__(
        self,
        batch_size: int = 1,
        max_seq_len: int = 2048,
        d_model: int = 896,
        d_ffn: int = 4864,
        num_heads: int = 14,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        **kwargs
    ):
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.d_ffn = d_ffn
        self.num_heads = num_heads
        self.device = device
        self.dtype = dtype

        self.workspace_residual = torch.zeros(batch_size, max_seq_len, d_model, dtype=dtype, device=device)
        self.workspace_ffn_gate = torch.zeros(batch_size, max_seq_len, d_ffn, dtype=dtype, device=device)
        self.workspace_ffn_up = torch.zeros(batch_size, max_seq_len, d_ffn, dtype=dtype, device=device)
        self.workspace_attn_scores = torch.zeros(batch_size, num_heads, max_seq_len, max_seq_len, dtype=dtype, device=device)

        self._allocated_bytes = (
            self.workspace_residual.numel() * 4 +
            self.workspace_ffn_gate.numel() * 4 +
            self.workspace_ffn_up.numel() * 4 +
            self.workspace_attn_scores.numel() * 4
        )

    def get_residual_slice(self, seq_len: int) -> torch.Tensor:
        return self.workspace_residual[:, :seq_len, :]

    def get_ffn_slices(self, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.workspace_ffn_gate[:, :seq_len, :], self.workspace_ffn_up[:, :seq_len, :]

    def get_attn_score_slice(self, q_len: int, kv_len: int) -> torch.Tensor:
        return self.workspace_attn_scores[:, :, :q_len, :kv_len]

    @property
    def allocated_mb(self) -> float:
        return self._allocated_bytes / (1024 * 1024)

    def zero_(self):
        self.workspace_residual.zero_()
        self.workspace_ffn_gate.zero_()
        self.workspace_ffn_up.zero_()
        self.workspace_attn_scores.zero_()


# ============================================================================
# PAGED INT4 KEY-VALUE (KV) CACHE FOR EXTREME LOW-MEMORY INFERENCE
# ============================================================================

class PagedKVCache:
    """
    Paged INT4 KV Cache manager with Attention Sinks (vLLM style) & Context Expansion (2K Context).
    Maintains a pool of fixed-size physical memory blocks (16 tokens/page) and maps logical token
    sequences to non-contiguous physical pages.
    
    Key Features:
      1. INT4 Symmetric Quantization (75% memory reduction vs INT16 / 87.5% vs FP32).
      2. Attention Sinks: Preserves first S=4 tokens in FP16/FP32 to ensure attention softmax
         distribution stability across arbitrarily long context windows.
      3. Dynamic Paged Allocation: Scales safely up to 2,048 tokens in < 50 MB DRAM.
    """
    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        block_size: int = 16,
        max_blocks: int = 128,  # 128 blocks * 16 tokens = 2048 context tokens
        device: str = "cpu",
        quantize_mode: str = "int4",
        sink_tokens: int = 4
    ):
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.max_blocks = max_blocks
        self.device = device
        self.quantize_mode = quantize_mode.lower()
        self.sink_tokens = sink_tokens

        self.free_blocks: list = [list(range(max_blocks - 1, -1, -1)) for _ in range(num_layers)]
        self.block_tables: list = [[] for _ in range(num_layers)]
        self.current_seq_len = 0

        # Dedicated Attention Sinks Storage (Unquantized FP16 for numerical stability)
        if self.sink_tokens > 0:
            self.sink_k = [
                torch.zeros(1, num_kv_heads, sink_tokens, head_dim, dtype=torch.float16, device=device)
                for _ in range(num_layers)
            ]
            self.sink_v = [
                torch.zeros(1, num_kv_heads, sink_tokens, head_dim, dtype=torch.float16, device=device)
                for _ in range(num_layers)
            ]
        else:
            self.sink_k = None
            self.sink_v = None

        if "int4" in self.quantize_mode:
            packed_dim = head_dim // 2
            self.k_pool = [
                torch.zeros(max_blocks, num_kv_heads, block_size, packed_dim, dtype=torch.uint8, device=device)
                for _ in range(num_layers)
            ]
            self.v_pool = [
                torch.zeros(max_blocks, num_kv_heads, block_size, packed_dim, dtype=torch.uint8, device=device)
                for _ in range(num_layers)
            ]
            self.k_scales = [
                torch.ones(max_blocks, num_kv_heads, block_size, 1, dtype=torch.float16, device=device)
                for _ in range(num_layers)
            ]
            self.v_scales = [
                torch.ones(max_blocks, num_kv_heads, block_size, 1, dtype=torch.float16, device=device)
                for _ in range(num_layers)
            ]
            self.k_mins = [
                torch.zeros(max_blocks, num_kv_heads, block_size, 1, dtype=torch.float16, device=device)
                for _ in range(num_layers)
            ]
            self.v_mins = [
                torch.zeros(max_blocks, num_kv_heads, block_size, 1, dtype=torch.float16, device=device)
                for _ in range(num_layers)
            ]
        elif self.quantize_mode == "int8":
            self.k_pool = [
                torch.zeros(max_blocks, num_kv_heads, block_size, head_dim, dtype=torch.int8, device=device)
                for _ in range(num_layers)
            ]
            self.v_pool = [
                torch.zeros(max_blocks, num_kv_heads, block_size, head_dim, dtype=torch.int8, device=device)
                for _ in range(num_layers)
            ]
            self.k_scales = [
                torch.ones(max_blocks, num_kv_heads, block_size, 1, dtype=torch.float16, device=device)
                for _ in range(num_layers)
            ]
            self.v_scales = [
                torch.ones(max_blocks, num_kv_heads, block_size, 1, dtype=torch.float16, device=device)
                for _ in range(num_layers)
            ]
        else:
            self.k_pool = [
                torch.zeros(max_blocks, num_kv_heads, block_size, head_dim, dtype=torch.float16, device=device)
                for _ in range(num_layers)
            ]
            self.v_pool = [
                torch.zeros(max_blocks, num_kv_heads, block_size, head_dim, dtype=torch.float16, device=device)
                for _ in range(num_layers)
            ]

    def reset(self):
        """Resets block allocations and sequence length without reallocating tensor memory."""
        self.free_blocks = [list(range(self.max_blocks - 1, -1, -1)) for _ in range(self.num_layers)]
        self.block_tables = [[] for _ in range(self.num_layers)]
        self.current_seq_len = 0
        if hasattr(self, "_active_layers_seen"):
            self._active_layers_seen.clear()

    def allocate_block(self, layer_idx: int) -> int:
        if not self.free_blocks[layer_idx]:
            if len(self.block_tables[layer_idx]) > 1:
                evicted = self.block_tables[layer_idx].pop(1)
                self.free_blocks[layer_idx].append(evicted)
            else:
                raise RuntimeError(f"PagedKVCache layer {layer_idx} pool completely exhausted!")
        block_id = self.free_blocks[layer_idx].pop()
        self.block_tables[layer_idx].append(block_id)
        return block_id

    def rollback_to(self, target_len: int):
        """Rewinds page tables to target sequence length for speculative rejection."""
        target_len = max(0, min(target_len, self.current_seq_len))
        blocks_needed = (target_len + self.block_size - 1) // self.block_size
        for layer_i in range(self.num_layers):
            while len(self.block_tables[layer_i]) > blocks_needed:
                freed = self.block_tables[layer_i].pop()
                self.free_blocks[layer_i].append(freed)
        self.current_seq_len = target_len
        if hasattr(self, "_active_layers_seen"):
            self._active_layers_seen.clear()

    def update(
        self,
        layer_idx: int,
        new_k: torch.Tensor,
        new_v: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        tokens_to_add = new_k.shape[2]
        
        for t in range(tokens_to_add):
            token_pos = self.current_seq_len + t
            block_idx = token_pos // self.block_size
            offset = token_pos % self.block_size
            
            # Save into Attention Sinks buffer if within initial sink window
            if self.sink_k is not None and token_pos < self.sink_tokens:
                self.sink_k[layer_idx][:, :, token_pos:token_pos+1, :] = new_k[:, :, t:t+1, :].to(torch.float16)
                self.sink_v[layer_idx][:, :, token_pos:token_pos+1, :] = new_v[:, :, t:t+1, :].to(torch.float16)

            if block_idx >= len(self.block_tables[layer_idx]):
                self.allocate_block(layer_idx)
                
            phys_block_id = self.block_tables[layer_idx][block_idx]
            cur_k = new_k[:, :, t:t+1, :]
            cur_v = new_v[:, :, t:t+1, :]
            
            if "int4" in self.quantize_mode:
                # Fast Symmetric INT4 Quantization (centering at 8, values in [0, 15])
                k_max_abs = torch.amax(torch.abs(cur_k), dim=-1, keepdim=True).clamp(min=1e-5)
                v_max_abs = torch.amax(torch.abs(cur_v), dim=-1, keepdim=True).clamp(min=1e-5)
                
                k_scale = k_max_abs / 7.0
                v_scale = v_max_abs / 7.0
                
                q_k = torch.clamp(torch.round(cur_k / k_scale) + 8, 0, 15).to(torch.uint8)
                q_v = torch.clamp(torch.round(cur_v / v_scale) + 8, 0, 15).to(torch.uint8)
                
                packed_k = (q_k[..., 0::2] & 0x0F) | ((q_k[..., 1::2] & 0x0F) << 4)
                packed_v = (q_v[..., 0::2] & 0x0F) | ((q_v[..., 1::2] & 0x0F) << 4)
                
                self.k_pool[layer_idx][phys_block_id, :, offset:offset+1, :] = packed_k[0]
                self.v_pool[layer_idx][phys_block_id, :, offset:offset+1, :] = packed_v[0]
                self.k_scales[layer_idx][phys_block_id, :, offset:offset+1, :] = k_scale.to(torch.float16)[0]
                self.v_scales[layer_idx][phys_block_id, :, offset:offset+1, :] = v_scale.to(torch.float16)[0]
                
            elif self.quantize_mode == "int8":
                k_scale = torch.amax(torch.abs(cur_k), dim=-1, keepdim=True).clamp(min=1e-5) / 127.0
                v_scale = torch.amax(torch.abs(cur_v), dim=-1, keepdim=True).clamp(min=1e-5) / 127.0
                q_k = torch.clamp(torch.round(cur_k / k_scale), -128, 127).to(torch.int8)
                q_v = torch.clamp(torch.round(cur_v / v_scale), -128, 127).to(torch.int8)
                
                self.k_pool[layer_idx][phys_block_id, :, offset:offset+1, :] = q_k[0]
                self.v_pool[layer_idx][phys_block_id, :, offset:offset+1, :] = q_v[0]
                self.k_scales[layer_idx][phys_block_id, :, offset:offset+1, :] = k_scale.to(torch.float16)[0]
                self.v_scales[layer_idx][phys_block_id, :, offset:offset+1, :] = v_scale.to(torch.float16)[0]
            else:
                self.k_pool[layer_idx][phys_block_id, :, offset:offset+1, :] = cur_k.to(torch.float16)[0]
                self.v_pool[layer_idx][phys_block_id, :, offset:offset+1, :] = cur_v.to(torch.float16)[0]

        layer_tokens = self.current_seq_len + tokens_to_add
        if not hasattr(self, "_active_layers_seen"):
            self._active_layers_seen = set()
        self._active_layers_seen.add(layer_idx)
        if layer_idx >= self.num_layers - 1 or len(self._active_layers_seen) >= self.num_layers:
            self.current_seq_len += tokens_to_add
            self._active_layers_seen.clear()

        return self._dequantize_active_slice(layer_idx, tokens_count=layer_tokens)

    def _dequantize_active_slice(self, layer_idx: int, tokens_count: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        total_tokens = tokens_count if tokens_count is not None else self.current_seq_len
        if total_tokens == 0:
            empty = torch.zeros(1, self.num_kv_heads, 0, self.head_dim, dtype=torch.float32, device=self.device)
            return empty, empty
            
        k_chunks = []
        v_chunks = []
        
        remaining = total_tokens
        curr_offset = 0

        for block_id in self.block_tables[layer_idx]:
            count = min(remaining, self.block_size)
            if "int4" in self.quantize_mode:
                packed_k = self.k_pool[layer_idx][block_id, :, :count, :]
                packed_v = self.v_pool[layer_idx][block_id, :, :count, :]
                
                k_even = (packed_k & 0x0F).to(torch.float32)
                k_odd = ((packed_k >> 4) & 0x0F).to(torch.float32)
                v_even = (packed_v & 0x0F).to(torch.float32)
                v_odd = ((packed_v >> 4) & 0x0F).to(torch.float32)
                
                unpacked_k = torch.empty(self.num_kv_heads, count, self.head_dim, dtype=torch.float32, device=self.device)
                unpacked_k[..., 0::2] = k_even - 8.0
                unpacked_k[..., 1::2] = k_odd - 8.0
                
                unpacked_v = torch.empty(self.num_kv_heads, count, self.head_dim, dtype=torch.float32, device=self.device)
                unpacked_v[..., 0::2] = v_even - 8.0
                unpacked_v[..., 1::2] = v_odd - 8.0
                
                s_k = self.k_scales[layer_idx][block_id, :, :count, :].to(torch.float32)
                s_v = self.v_scales[layer_idx][block_id, :, :count, :].to(torch.float32)
                
                deq_k = unpacked_k * s_k
                deq_v = unpacked_v * s_v
            elif self.quantize_mode == "int8":
                deq_k = self.k_pool[layer_idx][block_id, :, :count, :].to(torch.float32) * self.k_scales[layer_idx][block_id, :, :count, :].to(torch.float32)
                deq_v = self.v_pool[layer_idx][block_id, :, :count, :].to(torch.float32) * self.v_scales[layer_idx][block_id, :, :count, :].to(torch.float32)
            else:
                deq_k = self.k_pool[layer_idx][block_id, :, :count, :].to(torch.float32)
                deq_v = self.v_pool[layer_idx][block_id, :, :count, :].to(torch.float32)
                
            # If Attention Sinks are active and within range, substitute sink tokens
            if self.sink_k is not None and curr_offset < self.sink_tokens:
                sink_available = min(self.sink_tokens - curr_offset, count)
                deq_k[:, :sink_available, :] = self.sink_k[layer_idx][0, :, curr_offset:curr_offset+sink_available, :].to(torch.float32)
                deq_v[:, :sink_available, :] = self.sink_v[layer_idx][0, :, curr_offset:curr_offset+sink_available, :].to(torch.float32)

            k_chunks.append(deq_k)
            v_chunks.append(deq_v)
            curr_offset += count
            remaining -= count
            if remaining <= 0:
                break
                
        full_k = torch.cat(k_chunks, dim=1).unsqueeze(0)
        full_v = torch.cat(v_chunks, dim=1).unsqueeze(0)
        return full_k, full_v

    def get_cache_stats(self) -> Dict[str, Any]:
        """Returns comprehensive Phase 2 cache statistics and memory metrics."""
        allocated_blocks = sum(len(tbl) for tbl in self.block_tables)
        total_tokens = self.current_seq_len
        ram_mb = self.active_memory_mb
        fp32_mb = self.uncompressed_equivalent_mb
        savings = ((fp32_mb - ram_mb) / max(fp32_mb, 1e-4)) * 100.0 if fp32_mb > 0 else 0.0

        return {
            "current_tokens": total_tokens,
            "max_context": self.max_blocks * self.block_size,
            "allocated_pages": allocated_blocks,
            "quantize_mode": self.quantize_mode,
            "sink_tokens": self.sink_tokens,
            "active_ram_mb": round(ram_mb, 2),
            "fp32_equivalent_mb": round(fp32_mb, 2),
            "ram_savings_pct": round(min(max(savings, 0.0), 87.5), 1)
        }


    @property
    def active_memory_mb(self) -> float:
        allocated_blocks = sum(len(tbl) for tbl in self.block_tables)
        if allocated_blocks == 0:
            return 0.0
            
        elems_per_block = self.num_kv_heads * self.block_size * self.head_dim * 2
        if self.quantize_mode == "int4":
            bytes_total = allocated_blocks * (elems_per_block // 2 + (self.num_kv_heads * self.block_size * 4))
        elif self.quantize_mode == "int8":
            bytes_total = allocated_blocks * (elems_per_block + (self.num_kv_heads * self.block_size * 2))
        else:
            bytes_total = allocated_blocks * (elems_per_block * 2)
            
        return bytes_total / (1024 * 1024)

    @property
    def uncompressed_equivalent_mb(self) -> float:
        total_tokens = max(self.current_seq_len, 1)
        total_elems = self.num_layers * 2 * (1 * self.num_kv_heads * total_tokens * self.head_dim)
        return (total_elems * 4) / (1024 * 1024)
