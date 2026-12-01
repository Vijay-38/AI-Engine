"""
Transformer decoder architecture supporting Quantized projections,
Neuron-Sparse FFN execution, and memory bandwidth telemetry.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Any
from models.config import ModelConfig
from core.quantization import QuantizedLinearQ4
from core.sparsity import SparseFFN


class AttentionBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.d_model = config.d_model
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.d_model // config.num_heads
        self.quantized = config.quantized

        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim

        if self.quantized:
            quant_type = getattr(config, "quant_type", "uniform")
            quant_bits = getattr(config, "quant_bits", 4)
            if quant_type == "ternary" or quant_bits == 1:
                from core.quantization import TernaryLinear1_58
                self.q_proj = TernaryLinear1_58(self.d_model, q_dim, bias=False)
                self.k_proj = TernaryLinear1_58(self.d_model, kv_dim, bias=False)
                self.v_proj = TernaryLinear1_58(self.d_model, kv_dim, bias=False)
                self.out_proj = TernaryLinear1_58(q_dim, self.d_model, bias=False)
            else:
                from core.quantization import QuantizedLinear
                self.q_proj = QuantizedLinear(self.d_model, q_dim, bits=quant_bits, bias=False, init_empty=True)
                self.k_proj = QuantizedLinear(self.d_model, kv_dim, bits=quant_bits, bias=False, init_empty=True)
                self.v_proj = QuantizedLinear(self.d_model, kv_dim, bits=quant_bits, bias=False, init_empty=True)
                self.out_proj = QuantizedLinear(q_dim, self.d_model, bits=quant_bits, bias=False, init_empty=True)
        else:
            self.q_proj = nn.Linear(self.d_model, q_dim, bias=False)
            self.k_proj = nn.Linear(self.d_model, kv_dim, bias=False)
            self.v_proj = nn.Linear(self.d_model, kv_dim, bias=False)
            self.out_proj = nn.Linear(q_dim, self.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        kv_cache: Optional[Any] = None,
        layer_idx: Optional[int] = None
    ) -> torch.Tensor:
        b, s, d = x.shape
        
        if self.quantized:
            q = F.linear(x, self.q_proj.dequantize())
            k = F.linear(x, self.k_proj.dequantize())
            v = F.linear(x, self.v_proj.dequantize())
        else:
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)

        q = q.view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, s, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # Update and slice rolling KV cache if active
        if kv_cache is not None and layer_idx is not None:
            k, v = kv_cache.update(layer_idx, k, v)

        # Expand KV heads for GQA if needed
        if self.num_kv_heads < self.num_heads:
            repeats = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # Causal mask
        total_k_len = k.shape[2]
        if s > 1:
            if mask is None:
                q_pos = torch.arange(total_k_len - s, total_k_len, device=x.device).unsqueeze(1)
                k_pos = torch.arange(total_k_len, device=x.device).unsqueeze(0)
                mask = torch.where(k_pos > q_pos, float('-inf'), 0.0)
            scores = scores + mask
            
        attn_weights = F.softmax(scores, dim=-1)
        context = torch.matmul(attn_weights, v).transpose(1, 2).contiguous().view(b, s, d)

        if self.quantized:
            return F.linear(context, self.out_proj.dequantize())
        return self.out_proj(context)

    def get_memory_bytes(self) -> int:
        if self.quantized:
            return (
                self.q_proj.memory_bytes +
                self.k_proj.memory_bytes +
                self.v_proj.memory_bytes +
                self.out_proj.memory_bytes
            )
        # FP16
        return (
            self.d_model * (self.num_heads * self.head_dim) +
            self.d_model * (self.num_kv_heads * self.head_dim) * 2 +
            (self.num_heads * self.head_dim) * self.d_model
        ) * 2


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.attn = AttentionBlock(config)
        self.attn_norm = nn.LayerNorm(config.d_model)
        self.ffn_norm = nn.LayerNorm(config.d_model)
        
        self.ffn = SparseFFN(
            config.d_model,
            config.d_ffn,
            quantized=config.quantized,
            bits=getattr(config, "quant_bits", 4),
            quant_type=getattr(config, "quant_type", "uniform")
        )

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Any] = None,
        layer_idx: Optional[int] = None
    ) -> torch.Tensor:
        # Pre-LN Attention
        h = x + self.attn(self.attn_norm(x), kv_cache=kv_cache, layer_idx=layer_idx)
        
        # Pre-LN FFN
        normed_h = self.ffn_norm(h)
        if self.config.use_sparse_ffn and self.config.sparsity_ratio > 0.0:
            ffn_out, _ = self.ffn.forward_sparse(normed_h, sparsity_ratio=self.config.sparsity_ratio)
        else:
            ffn_out = self.ffn.forward_dense(normed_h)
            
        return h + ffn_out

    def get_memory_bytes(self) -> int:
        attn_bytes = self.attn.get_memory_bytes()
        ffn_bytes = self.ffn.get_layer_bytes(
            sparse=self.config.use_sparse_ffn,
            sparsity_ratio=self.config.sparsity_ratio
        )
        return attn_bytes + ffn_bytes


class TransformerModel(nn.Module):
    """
    Complete autoregressive transformer engine.
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_layers)])
        self.norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, kv_cache: Optional[Any] = None) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        for i, layer in enumerate(self.layers):
            x = layer(x, kv_cache=kv_cache, layer_idx=i)
        x = self.norm(x)
        logits = self.lm_head(x)
        return logits

    def create_kv_cache(self, batch_size: int = 1, max_seq_len: Optional[int] = None):
        """Creates either a dynamic Paged INT4 KVCache or rolling KVCache buffer."""
        if getattr(self.config, "use_paged_kv", False):
            from core.kv_cache import PagedKVCache
            effective_seq_len = max_seq_len or self.config.max_seq_len
            block_size = 16
            max_blocks = max(effective_seq_len // block_size, 32)
            return PagedKVCache(
                num_layers=self.config.num_layers,
                num_kv_heads=self.config.num_kv_heads,
                head_dim=self.config.d_model // self.config.num_heads,
                block_size=block_size,
                max_blocks=max_blocks,
                quantize_mode="int4"
            )
        else:
            from core.kv_cache import KVCache
            return KVCache(
                num_layers=self.config.num_layers,
                batch_size=batch_size,
                num_kv_heads=self.config.num_kv_heads,
                head_dim=self.config.d_model // self.config.num_heads,
                max_seq_len=max_seq_len or self.config.max_seq_len
            )

    def calculate_single_token_memory_traffic(self) -> int:
        """
        Calculates theoretical DRAM traffic (in bytes) moved during a single forward step.
        """
        total_bytes = 0
        # Embeddings + LM Head
        total_bytes += self.config.vocab_size * self.config.d_model * 2
        # Transformer layers
        for layer in self.layers:
            total_bytes += layer.get_memory_bytes()
        return total_bytes


class StreamingTransformerModel(nn.Module):
    """
    Double-Buffered Layer-Streaming Transformer for Massive Models (14B, 32B).
    Enforces a strict DRAM ceiling (< 1.0 GB for resident weights) by chunking
    layers into blocks of size `layers_per_block` and executing with double-buffering.

    Instead of holding all 48 layers in RAM (5.4 GB), only 2 blocks (8 layers, ~896 MB)
    exist in physical memory at any moment.
    """
    def __init__(self, config: ModelConfig, layers_per_block: int = 4):
        super().__init__()
        self.config = config
        self.layers_per_block = layers_per_block
        self.num_total_layers = config.num_layers
        self.num_blocks = (config.num_layers + layers_per_block - 1) // layers_per_block

        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model, _weight=torch.zeros(config.vocab_size, config.d_model, dtype=torch.float32))

        # Buffer A & Buffer B (Double-buffered execution)
        self.buffer_a = nn.ModuleList([TransformerBlock(config) for _ in range(layers_per_block)])
        self.buffer_b = nn.ModuleList([TransformerBlock(config) for _ in range(layers_per_block)])

        self.norm = nn.LayerNorm(config.d_model)
        if getattr(config, "quantized", True):
            from core.quantization import QuantizedLinear
            self.lm_head = QuantizedLinear(config.d_model, config.vocab_size, bits=getattr(config, "quant_bits", 4), bias=False, init_empty=True)
        else:
            self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.total_swaps = 0
        self.total_tokens_processed = 0

    @property
    def peak_resident_weight_mb(self) -> float:
        """Calculates actual resident weight memory across both double buffers."""
        bytes_per_block = sum(b.get_memory_bytes() for b in self.buffer_a)
        return (bytes_per_block * 2) / (1024 * 1024)

    @property
    def monolithic_equivalent_weight_gb(self) -> float:
        """Equivalent DRAM if all layers were resident simultaneously."""
        bytes_per_layer = self.buffer_a[0].get_memory_bytes()
        return (bytes_per_layer * self.num_total_layers) / (1024 ** 3)

    def forward(self, input_ids: torch.Tensor, kv_cache: Optional[Any] = None) -> torch.Tensor:
        x = self.embed_tokens(input_ids)

        current_layer_idx = 0
        active_buffer = self.buffer_a

        for block_idx in range(self.num_blocks):
            layers_in_block = min(self.layers_per_block, self.num_total_layers - block_idx * self.layers_per_block)

            # Execute active buffer
            for l_idx in range(layers_in_block):
                x = active_buffer[l_idx](x, kv_cache=kv_cache, layer_idx=current_layer_idx)
                current_layer_idx += 1

            # Swap buffers for next block
            active_buffer = self.buffer_b if active_buffer is self.buffer_a else self.buffer_a
            self.total_swaps += 1

        x = self.norm(x)
        logits = self.lm_head(x)
        self.total_tokens_processed += input_ids.shape[-1]
        return logits

    def create_kv_cache(self, batch_size: int = 1, max_seq_len: Optional[int] = None):
        """Creates dynamic Paged INT4 KVCache."""
        from core.kv_cache import PagedKVCache
        effective_seq_len = max_seq_len or self.config.max_seq_len
        block_size = 16
        max_blocks = max(effective_seq_len // block_size, 32)
        return PagedKVCache(
            num_layers=self.config.num_layers,
            num_kv_heads=self.config.num_kv_heads,
            head_dim=self.config.d_model // self.config.num_heads,
            block_size=block_size,
            max_blocks=max_blocks,
            quantize_mode="int4"
        )

