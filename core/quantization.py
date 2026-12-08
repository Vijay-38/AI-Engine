"""
Trick 1 & Core Engine: Multi-Precision Block-wise Quantization Suite.
Supports Q1 (1-bit), Q2 (2-bit), Q3 (3-bit), Q4 (4-bit), Q5 (5-bit), and Q6 (6-bit).

Enables running large architectures (7B, 14B, 32B) on consumer 8 GB laptops by:
  - Q1: Extreme 1-bit Ternary/Binary (16x compression vs FP16)
  - Q2: 2-bit Quad-state packing (8x compression vs FP16, enables 14B in ~5.2 GB)
  - Q3: 3-bit Octal-state packing (5.33x compression vs FP16)
  - Q4: 4-bit Nibble-state packing (4x compression vs FP16, standard sweet spot)
  - Q5: 5-bit High-Fidelity packing (3.2x compression vs FP16)
  - Q6: 6-bit Near-Lossless packing (2.67x compression vs FP16)
"""

import ctypes
import math
import torch
import torch.nn as nn
from typing import Tuple, Optional, Dict, Any
from core.gguf_parser import GGMLType


# =============================================================================
# Q1: 1-BIT BINARY QUANTIZATION (BitNet / XNOR style)
# =============================================================================
def quantize_to_q1(weights: torch.Tensor, block_size: int = 32) -> Tuple[torch.Tensor, torch.Tensor, torch.Size]:
    """
    Quantizes float weights to 1-bit {-1, +1} with per-block mean-absolute scale (BitNet style).
    8 weights are bit-packed into 1 uint8 byte (16x compression vs FP16).
    """
    orig_shape = weights.shape
    flattened = weights.reshape(-1)
    
    pad_len = (block_size - (flattened.numel() % block_size)) % block_size
    if pad_len > 0:
        flattened = torch.cat([flattened, torch.zeros(pad_len, dtype=weights.dtype, device=weights.device)])
        
    num_blocks = flattened.numel() // block_size
    blocks = flattened.view(num_blocks, block_size)
    
    # Scale per block = mean absolute value
    scales = torch.mean(torch.abs(blocks), dim=1, keepdim=True).clamp(min=1e-6)
    
    # Binary sign: 1 if >= 0, else 0
    bits = (blocks >= 0).to(torch.uint8)
    
    # Bit-pack 8 boolean bits into 1 uint8 byte
    bits_flat = bits.view(-1)
    num_bytes = bits_flat.numel() // 8
    packed = torch.zeros(num_bytes, dtype=torch.uint8, device=weights.device)
    for bit_i in range(8):
        packed |= (bits_flat[bit_i::8] << bit_i)
        
    return packed, scales.squeeze(1).to(torch.float16), orig_shape


def dequantize_q1(packed: torch.Tensor, scales: torch.Tensor, orig_shape: torch.Size, block_size: int = 32) -> torch.Tensor:
    """Dequantizes 1-bit packed tensor back to float."""
    num_blocks = scales.numel()
    num_elements = num_blocks * block_size
    
    unpacked = torch.empty(num_elements, dtype=torch.float32, device=packed.device)
    for bit_i in range(8):
        bit_val = ((packed >> bit_i) & 0x01).to(torch.float32)
        # 1 -> +1.0, 0 -> -1.0
        sign_val = bit_val * 2.0 - 1.0
        unpacked[bit_i::8] = sign_val
        
    blocks = unpacked.view(num_blocks, block_size)
    s = scales.unsqueeze(1).to(torch.float32)
    dequant = blocks * s
    return dequant.view(-1)[:orig_shape.numel()].view(orig_shape)


# =============================================================================
# Q2: 2-BIT QUAD-STATE QUANTIZATION (4 states: 0, 1, 2, 3)
# =============================================================================
def quantize_to_q2(weights: torch.Tensor, block_size: int = 32) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Size]:
    """
    Quantizes float weights to 2-bit (0..3). Packs 4 weights per uint8 byte (8x compression vs FP16).
    Enables a 14B model to fit within 5.1 GB DRAM!
    """
    orig_shape = weights.shape
    flattened = weights.reshape(-1)
    
    pad_len = (block_size - (flattened.numel() % block_size)) % block_size
    if pad_len > 0:
        flattened = torch.cat([flattened, torch.zeros(pad_len, dtype=weights.dtype, device=weights.device)])
        
    num_blocks = flattened.numel() // block_size
    blocks = flattened.view(num_blocks, block_size)
    
    mins = blocks.min(dim=1, keepdim=True).values
    maxs = blocks.max(dim=1, keepdim=True).values
    scales = torch.clamp(maxs - mins, min=1e-6) / 3.0
    
    # 2-bit integer: 0, 1, 2, 3
    q_vals = torch.round((blocks - mins) / scales).clamp(0, 3).to(torch.uint8)
    q_flat = q_vals.view(-1)
    
    # Pack 4 2-bit values into one uint8: [w0 | w1<<2 | w2<<4 | w3<<6]
    w0 = q_flat[0::4]
    w1 = q_flat[1::4]
    w2 = q_flat[2::4]
    w3 = q_flat[3::4]
    packed = (w0 & 0x03) | ((w1 & 0x03) << 2) | ((w2 & 0x03) << 4) | ((w3 & 0x03) << 6)
    
    return packed, scales.squeeze(1).to(torch.float16), mins.squeeze(1).to(torch.float16), orig_shape


def dequantize_q2(packed: torch.Tensor, scales: torch.Tensor, mins: torch.Tensor, orig_shape: torch.Size, block_size: int = 32) -> torch.Tensor:
    """Dequantizes 2-bit packed tensor back to float."""
    num_blocks = scales.numel()
    unpacked = torch.empty(packed.numel() * 4, dtype=torch.uint8, device=packed.device)
    unpacked[0::4] = packed & 0x03
    unpacked[1::4] = (packed >> 2) & 0x03
    unpacked[2::4] = (packed >> 4) & 0x03
    unpacked[3::4] = (packed >> 6) & 0x03
    
    blocks = unpacked.view(num_blocks, block_size).to(torch.float32)
    s = scales.unsqueeze(1).to(torch.float32)
    m = mins.unsqueeze(1).to(torch.float32)
    dequant = blocks * s + m
    return dequant.view(-1)[:orig_shape.numel()].view(orig_shape)


# =============================================================================
# Q3: 3-BIT QUANTIZATION (8 states: 0..7)
# =============================================================================
def quantize_to_q3(weights: torch.Tensor, block_size: int = 32) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Size]:
    """
    Quantizes float weights to 3-bit (0..7). Packs 8 3-bit values into 3 bytes (24 bits).
    5.33x compression vs FP16.
    """
    orig_shape = weights.shape
    flattened = weights.reshape(-1)
    
    # Needs block_size multiple of 8
    pad_len = (block_size - (flattened.numel() % block_size)) % block_size
    if pad_len > 0:
        flattened = torch.cat([flattened, torch.zeros(pad_len, dtype=weights.dtype, device=weights.device)])
        
    num_blocks = flattened.numel() // block_size
    blocks = flattened.view(num_blocks, block_size)
    
    mins = blocks.min(dim=1, keepdim=True).values
    maxs = blocks.max(dim=1, keepdim=True).values
    scales = torch.clamp(maxs - mins, min=1e-6) / 7.0
    
    q_vals = torch.round((blocks - mins) / scales).clamp(0, 7).to(torch.uint8)
    q_flat = q_vals.view(-1)
    
    # Pack 8 3-bit values into 3 bytes
    # Byte 0: v0[0..2] | v1[0..2]<<3 | (v2[0..1]<<6)
    # Byte 1: (v2[2]) | v3[0..2]<<1 | v4[0..2]<<4 | (v5[0]<<7)
    # Byte 2: (v5[1..2]) | v6[0..2]<<2 | v7[0..2]<<5
    v0, v1, v2, v3 = q_flat[0::8], q_flat[1::8], q_flat[2::8], q_flat[3::8]
    v4, v5, v6, v7 = q_flat[4::8], q_flat[5::8], q_flat[6::8], q_flat[7::8]
    
    b0 = (v0 & 7) | ((v1 & 7) << 3) | ((v2 & 3) << 6)
    b1 = ((v2 >> 2) & 1) | ((v3 & 7) << 1) | ((v4 & 7) << 4) | ((v5 & 1) << 7)
    b2 = ((v5 >> 1) & 3) | ((v6 & 7) << 2) | ((v7 & 7) << 5)
    
    packed = torch.stack([b0, b1, b2], dim=1).reshape(-1).to(torch.uint8)
    return packed, scales.squeeze(1).to(torch.float16), mins.squeeze(1).to(torch.float16), orig_shape


def dequantize_q3(packed: torch.Tensor, scales: torch.Tensor, mins: torch.Tensor, orig_shape: torch.Size, block_size: int = 32) -> torch.Tensor:
    """Dequantizes 3-bit packed tensor back to float."""
    num_blocks = scales.numel()
    groups = packed.view(-1, 3)
    b0, b1, b2 = groups[:, 0], groups[:, 1], groups[:, 2]
    
    v0 = b0 & 7
    v1 = (b0 >> 3) & 7
    v2 = ((b0 >> 6) & 3) | ((b1 & 1) << 2)
    v3 = (b1 >> 1) & 7
    v4 = (b1 >> 4) & 7
    v5 = ((b1 >> 7) & 1) | ((b2 & 3) << 1)
    v6 = (b2 >> 2) & 7
    v7 = (b2 >> 5) & 7
    
    unpacked = torch.stack([v0, v1, v2, v3, v4, v5, v6, v7], dim=1).reshape(-1)
    blocks = unpacked.view(num_blocks, block_size).to(torch.float32)
    s = scales.unsqueeze(1).to(torch.float32)
    m = mins.unsqueeze(1).to(torch.float32)
    dequant = blocks * s + m
    return dequant.view(-1)[:orig_shape.numel()].view(orig_shape)


# =============================================================================
# Q4: 4-BIT QUANTIZATION (16 states: 0..15)
# =============================================================================
def quantize_to_q4(weights: torch.Tensor, block_size: int = 32) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Size]:
    """Quantizes float weights to 4-bit (0..15). 2 values per byte (4x compression vs FP16)."""
    orig_shape = weights.shape
    flattened = weights.reshape(-1)
    
    pad_len = (block_size - (flattened.numel() % block_size)) % block_size
    if pad_len > 0:
        flattened = torch.cat([flattened, torch.zeros(pad_len, dtype=weights.dtype, device=weights.device)])
        
    num_blocks = flattened.numel() // block_size
    blocks = flattened.view(num_blocks, block_size)
    
    mins = blocks.min(dim=1, keepdim=True).values
    maxs = blocks.max(dim=1, keepdim=True).values
    scales = torch.clamp(maxs - mins, min=1e-6) / 15.0
    
    q_vals = torch.round((blocks - mins) / scales).clamp(0, 15).to(torch.uint8)
    q_flat = q_vals.view(-1)
    even_vals = q_flat[0::2]
    odd_vals = q_flat[1::2]
    packed = (even_vals & 0x0F) | ((odd_vals & 0x0F) << 4)
    
    return packed, scales.squeeze(1).to(torch.float16), mins.squeeze(1).to(torch.float16), orig_shape


def dequantize_q4(packed_q4: torch.Tensor, scales: torch.Tensor, mins: torch.Tensor, orig_shape: torch.Size, block_size: int = 32) -> torch.Tensor:
    """Dequantizes 4-bit packed tensor back to float."""
    num_blocks = scales.numel()
    val0 = packed_q4 & 0x0F
    val1 = (packed_q4 >> 4) & 0x0F
    
    unpacked = torch.empty(packed_q4.numel() * 2, dtype=torch.uint8, device=packed_q4.device)
    unpacked[0::2] = val0
    unpacked[1::2] = val1
    
    blocks = unpacked.view(num_blocks, block_size).to(torch.float32)
    s = scales.unsqueeze(1).to(torch.float32)
    m = mins.unsqueeze(1).to(torch.float32)
    dequant = blocks * s + m
    return dequant.view(-1)[:orig_shape.numel()].view(orig_shape)


# =============================================================================
# Q5: 5-BIT QUANTIZATION (32 states: 0..31)
# =============================================================================
def quantize_to_q5(weights: torch.Tensor, block_size: int = 32) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Size]:
    """Quantizes float weights to 5-bit (0..31). Packs 8 values into 5 bytes (3.2x compression vs FP16)."""
    orig_shape = weights.shape
    flattened = weights.reshape(-1)
    
    pad_len = (block_size - (flattened.numel() % block_size)) % block_size
    if pad_len > 0:
        flattened = torch.cat([flattened, torch.zeros(pad_len, dtype=weights.dtype, device=weights.device)])
        
    num_blocks = flattened.numel() // block_size
    blocks = flattened.view(num_blocks, block_size)
    
    mins = blocks.min(dim=1, keepdim=True).values
    maxs = blocks.max(dim=1, keepdim=True).values
    scales = torch.clamp(maxs - mins, min=1e-6) / 31.0
    
    q_vals = torch.round((blocks - mins) / scales).clamp(0, 31).to(torch.uint8)
    q_flat = q_vals.view(-1)
    
    # Store lower 4 bits in packed nibbles, high 5th bit in packed bitmask
    low4_even = q_flat[0::2] & 0x0F
    low4_odd = (q_flat[1::2] & 0x0F) << 4
    low4_packed = low4_even | low4_odd
    
    high1 = (q_flat >> 4) & 0x01
    high1_packed = torch.zeros(q_flat.numel() // 8, dtype=torch.uint8, device=weights.device)
    for i in range(8):
        high1_packed |= (high1[i::8] << i)
        
    packed = torch.cat([low4_packed, high1_packed])
    return packed, scales.squeeze(1).to(torch.float16), mins.squeeze(1).to(torch.float16), orig_shape


def dequantize_q5(packed: torch.Tensor, scales: torch.Tensor, mins: torch.Tensor, orig_shape: torch.Size, block_size: int = 32) -> torch.Tensor:
    """Dequantizes 5-bit packed tensor back to float."""
    num_blocks = scales.numel()
    num_elements = num_blocks * block_size
    low_bytes = num_elements // 2
    
    low4_packed = packed[:low_bytes]
    high1_packed = packed[low_bytes:]
    
    unpacked_low = torch.empty(num_elements, dtype=torch.uint8, device=packed.device)
    unpacked_low[0::2] = low4_packed & 0x0F
    unpacked_low[1::2] = (low4_packed >> 4) & 0x0F
    
    unpacked_high = torch.empty(num_elements, dtype=torch.uint8, device=packed.device)
    for i in range(8):
        unpacked_high[i::8] = (high1_packed >> i) & 0x01
        
    q_vals = (unpacked_low | (unpacked_high << 4)).to(torch.float32)
    blocks = q_vals.view(num_blocks, block_size)
    s = scales.unsqueeze(1).to(torch.float32)
    m = mins.unsqueeze(1).to(torch.float32)
    dequant = blocks * s + m
    return dequant.view(-1)[:orig_shape.numel()].view(orig_shape)


# =============================================================================
# Q6: 6-BIT QUANTIZATION (64 states: 0..63)
# =============================================================================
def quantize_to_q6(weights: torch.Tensor, block_size: int = 32) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Size]:
    """Quantizes float weights to 6-bit (0..63). Packs 4 values into 3 bytes (2.67x compression vs FP16)."""
    orig_shape = weights.shape
    flattened = weights.reshape(-1)
    
    pad_len = (block_size - (flattened.numel() % block_size)) % block_size
    if pad_len > 0:
        flattened = torch.cat([flattened, torch.zeros(pad_len, dtype=weights.dtype, device=weights.device)])
        
    num_blocks = flattened.numel() // block_size
    blocks = flattened.view(num_blocks, block_size)
    
    mins = blocks.min(dim=1, keepdim=True).values
    maxs = blocks.max(dim=1, keepdim=True).values
    scales = torch.clamp(maxs - mins, min=1e-6) / 63.0
    
    q_vals = torch.round((blocks - mins) / scales).clamp(0, 63).to(torch.uint8)
    q_flat = q_vals.view(-1)
    
    v0 = q_flat[0::4] & 0x3F
    v1 = q_flat[1::4] & 0x3F
    v2 = q_flat[2::4] & 0x3F
    v3 = q_flat[3::4] & 0x3F
    
    b0 = v0 | ((v1 & 0x03) << 6)
    b1 = ((v1 >> 2) & 0x0F) | ((v2 & 0x0F) << 4)
    b2 = ((v2 >> 4) & 0x03) | (v3 << 2)
    
    packed = torch.stack([b0, b1, b2], dim=1).reshape(-1).to(torch.uint8)
    return packed, scales.squeeze(1).to(torch.float16), mins.squeeze(1).to(torch.float16), orig_shape


def dequantize_q6(packed: torch.Tensor, scales: torch.Tensor, mins: torch.Tensor, orig_shape: torch.Size, block_size: int = 32) -> torch.Tensor:
    """Dequantizes 6-bit packed tensor back to float."""
    num_blocks = scales.numel()
    groups = packed.view(-1, 3)
    b0, b1, b2 = groups[:, 0], groups[:, 1], groups[:, 2]
    
    v0 = b0 & 0x3F
    v1 = ((b0 >> 6) & 0x03) | ((b1 & 0x0F) << 2)
    v2 = ((b1 >> 4) & 0x0F) | ((b2 & 0x03) << 4)
    v3 = (b2 >> 2) & 0x3F
    
    unpacked = torch.stack([v0, v1, v2, v3], dim=1).reshape(-1).to(torch.float32)
    blocks = unpacked.view(num_blocks, block_size)
    s = scales.unsqueeze(1).to(torch.float32)
    m = mins.unsqueeze(1).to(torch.float32)
    dequant = blocks * s + m
    return dequant.view(-1)[:orig_shape.numel()].view(orig_shape)


# =============================================================================
# UNIVERSAL QUANTIZED LINEAR LAYER (Q1 .. Q6)
# =============================================================================
class QuantizedLinear(nn.Module):
    """
    Universal multi-bit Quantized Linear Layer.
    Supports bits = 1, 2, 3, 4, 5, 6 with PowerInfer neuron sparsity.
    Optimized for zero-allocation initialization: avoids allocating massive FP32
    weights during model setup, preventing RAM spikes and swap thrashing.
    """
    def __init__(self, in_features: int, out_features: int, bits: int = 4, bias: bool = False, block_size: int = 32, init_empty: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.block_size = block_size
        self.orig_shape = torch.Size([out_features, in_features])
        
        num_elements = out_features * in_features
        num_blocks = (num_elements + block_size - 1) // block_size

        if init_empty:
            # Directly allocate lightweight quantized packed buffer (Zero FP32 overhead!)
            if bits == 1:
                packed_bytes = (num_elements + 7) // 8
            elif bits == 2:
                packed_bytes = (num_elements + 3) // 4
            elif bits == 3:
                packed_bytes = (num_elements * 3 + 7) // 8
            elif bits == 4:
                packed_bytes = (num_elements + 1) // 2
            elif bits == 5:
                packed_bytes = (num_elements * 5 + 7) // 8
            elif bits == 6:
                packed_bytes = (num_elements * 6 + 7) // 8
            else:
                packed_bytes = (num_elements + 1) // 2

            self.register_buffer("packed_weights", torch.zeros(packed_bytes, dtype=torch.uint8))
            self.register_buffer("scales", torch.ones(num_blocks, dtype=torch.float16))
            self.register_buffer("mins", torch.zeros(num_blocks, dtype=torch.float16))
        else:
            temp_w = torch.randn(out_features, in_features) * (1.0 / math.sqrt(in_features))
            self._quantize_and_register(temp_w)
        
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

    def _quantize_and_register(self, w: torch.Tensor):
        if self.bits == 1:
            packed, scales, shape = quantize_to_q1(w, self.block_size)
            mins = torch.zeros_like(scales)
        elif self.bits == 2:
            packed, scales, mins, shape = quantize_to_q2(w, self.block_size)
        elif self.bits == 3:
            packed, scales, mins, shape = quantize_to_q3(w, self.block_size)
        elif self.bits == 4:
            packed, scales, mins, shape = quantize_to_q4(w, self.block_size)
        elif self.bits == 5:
            packed, scales, mins, shape = quantize_to_q5(w, self.block_size)
        elif self.bits == 6:
            packed, scales, mins, shape = quantize_to_q6(w, self.block_size)
        else:
            raise ValueError(f"Unsupported bit depth: {self.bits}. Supported: 1..6")
            
        self.register_buffer("packed_weights", packed)
        self.register_buffer("scales", scales)
        self.register_buffer("mins", mins)
        self.orig_shape = shape

    def dequantize(self) -> torch.Tensor:
        if self.bits == 1:
            return dequantize_q1(self.packed_weights, self.scales, self.orig_shape, self.block_size)
        elif self.bits == 2:
            return dequantize_q2(self.packed_weights, self.scales, self.mins, self.orig_shape, self.block_size)
        elif self.bits == 3:
            return dequantize_q3(self.packed_weights, self.scales, self.mins, self.orig_shape, self.block_size)
        elif self.bits == 4:
            return dequantize_q4(self.packed_weights, self.scales, self.mins, self.orig_shape, self.block_size)
        elif self.bits == 5:
            return dequantize_q5(self.packed_weights, self.scales, self.mins, self.orig_shape, self.block_size)
        elif self.bits == 6:
            return dequantize_q6(self.packed_weights, self.scales, self.mins, self.orig_shape, self.block_size)

    @classmethod
    def from_float(cls, linear_layer: nn.Linear, bits: int = 4, block_size: int = 32) -> "QuantizedLinear":
        """Converts an existing nn.Linear to a multi-bit QuantizedLinear."""
        qlayer = cls(
            linear_layer.in_features,
            linear_layer.out_features,
            bits=bits,
            bias=(linear_layer.bias is not None),
            block_size=block_size
        )
        with torch.no_grad():
            qlayer._quantize_and_register(linear_layer.weight.data)
            if linear_layer.bias is not None:
                qlayer.bias = nn.Parameter(linear_layer.bias.data.clone())
        return qlayer

    @property
    def memory_bytes(self) -> int:
        return (
            self.packed_weights.numel() * self.packed_weights.element_size() +
            self.scales.numel() * self.scales.element_size() +
            self.mins.numel() * self.mins.element_size()
        )

    @property
    def compression_ratio_vs_fp16(self) -> float:
        uncompressed = self.in_features * self.out_features * 2
        return uncompressed / max(self.memory_bytes, 1)

    def dequantize_rows(self, row_indices: torch.Tensor) -> torch.Tensor:
        """Dequantizes ONLY the active rows, preventing 80% redundant memory bus and math operations."""
        if self.bits == 4 and (self.in_features % self.block_size == 0):
            blocks_per_row = self.in_features // self.block_size
            bytes_per_row = self.in_features // 2
            
            idx = row_indices.to(torch.long)
            p_rows = self.packed_weights.view(self.out_features, bytes_per_row)[idx].reshape(-1)
            s_rows = self.scales.view(self.out_features, blocks_per_row)[idx].reshape(-1)
            m_rows = self.mins.view(self.out_features, blocks_per_row)[idx].reshape(-1)
            
            sub_shape = torch.Size([len(row_indices), self.in_features])
            return dequantize_q4(p_rows, s_rows, m_rows, sub_shape, self.block_size)
        else:
            full_w = self.get_weight()
            return full_w[row_indices]

    def get_weight(self) -> torch.Tensor:
        """Returns weight tensor, caching during evaluation mode to eliminate redundant token dequantization."""
        if not self.training and hasattr(self, "_cached_w") and self._cached_w is not None:
            return self._cached_w
        w = self.dequantize()
        if not self.training:
            self._cached_w = w
        return w

    def forward(self, x: torch.Tensor, active_out_indices: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Fast path: Native AVX2 OpenMP parallel GEMV across all CPU cores for Q4 token generation
        if (
            getattr(self, "bits", 4) == 4
            and active_out_indices is None
            and (self.in_features % 32 == 0)
            and (x.dim() == 1 or (x.dim() == 2 and x.shape[0] == 1) or (x.dim() == 3 and x.shape[0] == 1 and x.shape[1] == 1))
        ):
            cpp_lib = _get_native_gemv_lib()
            if cpp_lib is not None:
                x_flat = x.view(-1).float().contiguous()
                s_f32 = self.scales.float().contiguous()
                m_f32 = self.mins.float().contiguous()
                y = torch.empty(self.out_features, dtype=torch.float32, device=x.device)

                cpp_lib.quant_gemv_q4_avx2(
                    self.packed_weights.data_ptr(),
                    s_f32.data_ptr(),
                    m_f32.data_ptr(),
                    x_flat.data_ptr(),
                    y.data_ptr(),
                    self.in_features,
                    self.out_features
                )
                if self.bias is not None:
                    y = y + self.bias
                if x.dim() == 3:
                    return y.view(1, 1, self.out_features)
                elif x.dim() == 2:
                    return y.unsqueeze(0)
                return y

        # Fast path: Native AVX2 OpenMP parallel GEMV across all CPU cores for Q2 (2-bit) token generation
        if (
            getattr(self, "bits", 4) == 2
            and active_out_indices is None
            and (self.in_features % 32 == 0)
            and (x.dim() == 1 or (x.dim() == 2 and x.shape[0] == 1) or (x.dim() == 3 and x.shape[0] == 1 and x.shape[1] == 1))
        ):
            cpp_lib = _get_native_gemv_lib()
            if cpp_lib is not None and hasattr(cpp_lib, "quant_gemv_q2_avx2"):
                x_flat = x.view(-1).float().contiguous()
                s_f32 = self.scales.float().contiguous()
                m_f32 = self.mins.float().contiguous()
                y = torch.empty(self.out_features, dtype=torch.float32, device=x.device)

                cpp_lib.quant_gemv_q2_avx2(
                    self.packed_weights.data_ptr(),
                    s_f32.data_ptr(),
                    m_f32.data_ptr(),
                    x_flat.data_ptr(),
                    y.data_ptr(),
                    self.in_features,
                    self.out_features
                )
                if self.bias is not None:
                    y = y + self.bias
                if x.dim() == 3:
                    return y.view(1, 1, self.out_features)
                elif x.dim() == 2:
                    return y.unsqueeze(0)
                return y

        if active_out_indices is not None:
            w = self.dequantize_rows(active_out_indices)
            b = self.bias[active_out_indices] if self.bias is not None else None
        else:
            w = self.get_weight()
            b = self.bias
        return torch.nn.functional.linear(x, w, b)


_cpp_gemv_lib = None
_cpp_lib_attempted = False


class LayerDescC(ctypes.Structure):
    """C descriptor for one transformer layer passed to unified_forward_layers_avx2."""
    _fields_ = [
        ("an_ptr", ctypes.c_void_p),
        ("q_ptr", ctypes.c_void_p),
        ("k_ptr", ctypes.c_void_p),
        ("v_ptr", ctypes.c_void_p),
        ("qb_ptr", ctypes.c_void_p),
        ("kb_ptr", ctypes.c_void_p),
        ("vb_ptr", ctypes.c_void_p),
        ("ao_ptr", ctypes.c_void_p),
        ("fn_ptr", ctypes.c_void_p),
        ("gate_ptr", ctypes.c_void_p),
        ("up_ptr", ctypes.c_void_p),
        ("down_ptr", ctypes.c_void_p),
        ("q_dt", ctypes.c_int32),
        ("k_dt", ctypes.c_int32),
        ("v_dt", ctypes.c_int32),
        ("ao_dt", ctypes.c_int32),
        ("gate_dt", ctypes.c_int32),
        ("up_dt", ctypes.c_int32),
        ("down_dt", ctypes.c_int32),
        ("active", ctypes.c_int32),
    ]


class ParticleLayerDescC(ctypes.Structure):
    """C descriptor for per-layer low-rank Core Particle Predictor routing."""
    _fields_ = [
        ("u_proj", ctypes.c_void_p),
        ("v_proj", ctypes.c_void_p),
        ("v_bias", ctypes.c_void_p),
        ("perm", ctypes.c_void_p),
        ("rank", ctypes.c_int32),
        ("n_clusters", ctypes.c_int32),
        ("cluster_size", ctypes.c_int32),
        ("min_keep_frac", ctypes.c_float),
        ("max_keep_frac", ctypes.c_float),
        ("energy_keep", ctypes.c_float),
        ("active", ctypes.c_int32),
    ]


def _get_native_gemv_lib():
    """Loads OpenMP AVX2 C++ kernel for multi-core parallel GEMV."""
    global _cpp_gemv_lib, _cpp_lib_attempted
    if _cpp_lib_attempted:
        return _cpp_gemv_lib
    _cpp_lib_attempted = True
    import os
    import platform
    import ctypes

    csrc_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "csrc")
    lib_name = "libquant_gemv.dll" if platform.system() == "Windows" else "libquant_gemv.so"
    lib_path = os.path.join(csrc_dir, lib_name)
    if not os.path.isfile(lib_path):
        try:
            import subprocess
            src_file = os.path.join(csrc_dir, "quant_gemv.cpp")
            cmd = ["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", "-std=c++17", src_file, "-o", lib_path]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60.0)
            if res.returncode != 0:
                cmd_fallback = ["g++", "-O3", "-march=native", "-shared", "-fPIC", "-std=c++17", src_file, "-o", lib_path]
                subprocess.run(cmd_fallback, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60.0)
        except Exception:
            pass

    if os.path.isfile(lib_path):
        try:
            lib = ctypes.CDLL(lib_path)
            lib.quant_gemv_q4_avx2.argtypes = [
                ctypes.c_void_p,  # packed_w
                ctypes.c_void_p,  # scales
                ctypes.c_void_p,  # mins
                ctypes.c_void_p,  # x
                ctypes.c_void_p,  # y
                ctypes.c_int,     # in_dim
                ctypes.c_int      # out_dim
            ]
            lib.quant_gemv_q4_avx2.restype = None
            if hasattr(lib, "sparse_gemv_q4_avx2"):
                lib.sparse_gemv_q4_avx2.argtypes = [
                    ctypes.c_void_p,  # packed_w
                    ctypes.c_void_p,  # scales
                    ctypes.c_void_p,  # mins
                    ctypes.c_void_p,  # x
                    ctypes.c_void_p,  # y
                    ctypes.c_void_p,  # active_cols
                    ctypes.c_int,     # num_active_cols
                    ctypes.c_int,     # in_dim
                    ctypes.c_int      # out_dim
                ]
                lib.sparse_gemv_q4_avx2.restype = None
            if hasattr(lib, "quant_gemv_q2_avx2"):
                lib.quant_gemv_q2_avx2.argtypes = [
                    ctypes.c_void_p,  # packed_w
                    ctypes.c_void_p,  # scales
                    ctypes.c_void_p,  # mins
                    ctypes.c_void_p,  # x
                    ctypes.c_void_p,  # y
                    ctypes.c_int,     # in_dim
                    ctypes.c_int      # out_dim
                ]
                lib.quant_gemv_q2_avx2.restype = None
            if hasattr(lib, "sparse_gemv_q2_avx2"):
                lib.sparse_gemv_q2_avx2.argtypes = [
                    ctypes.c_void_p,  # packed_w
                    ctypes.c_void_p,  # scales
                    ctypes.c_void_p,  # mins
                    ctypes.c_void_p,  # x
                    ctypes.c_void_p,  # y
                    ctypes.c_void_p,  # active_cols
                    ctypes.c_int,     # num_active_cols
                    ctypes.c_int,     # in_dim
                    ctypes.c_int      # out_dim
                ]
                lib.sparse_gemv_q2_avx2.restype = None

            # Native GGUF direct block streaming kernels
            if hasattr(lib, "ggml_gemv_q2_k_avx2"):
                lib.ggml_gemv_q2_k_avx2.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_void_p,  # x
                    ctypes.c_void_p,  # y
                    ctypes.c_int,     # in_dim
                    ctypes.c_int      # out_dim
                ]
                lib.ggml_gemv_q2_k_avx2.restype = None

            if hasattr(lib, "ggml_gemv_q3_k_avx2"):
                lib.ggml_gemv_q3_k_avx2.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_void_p,  # x
                    ctypes.c_void_p,  # y
                    ctypes.c_int,     # in_dim
                    ctypes.c_int      # out_dim
                ]
                lib.ggml_gemv_q3_k_avx2.restype = None

            if hasattr(lib, "sparse_gemv_q3_k_avx2"):
                lib.sparse_gemv_q3_k_avx2.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_void_p,  # x
                    ctypes.c_void_p,  # y
                    ctypes.c_int,     # in_dim
                    ctypes.c_int,     # out_dim
                    ctypes.c_float    # threshold
                ]
                lib.sparse_gemv_q3_k_avx2.restype = ctypes.c_float

            if hasattr(lib, "sparse_gemv_q2_k_avx2"):
                lib.sparse_gemv_q2_k_avx2.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_void_p,  # x
                    ctypes.c_void_p,  # y
                    ctypes.c_int,     # in_dim
                    ctypes.c_int,     # out_dim
                    ctypes.c_float    # threshold
                ]
                lib.sparse_gemv_q2_k_avx2.restype = ctypes.c_float

            if hasattr(lib, "ggml_gemv_q4_k_avx2"):
                lib.ggml_gemv_q4_k_avx2.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_void_p,  # x
                    ctypes.c_void_p,  # y
                    ctypes.c_int,     # in_dim
                    ctypes.c_int      # out_dim
                ]
                lib.ggml_gemv_q4_k_avx2.restype = None

            if hasattr(lib, "ggml_gemv_q6_k_avx2"):
                lib.ggml_gemv_q6_k_avx2.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_void_p,  # x
                    ctypes.c_void_p,  # y
                    ctypes.c_int,     # in_dim
                    ctypes.c_int      # out_dim
                ]
                lib.ggml_gemv_q6_k_avx2.restype = None

            if hasattr(lib, "ggml_gemv_q8_0_avx2"):
                lib.ggml_gemv_q8_0_avx2.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_void_p,  # x
                    ctypes.c_void_p,  # y
                    ctypes.c_int,     # in_dim
                    ctypes.c_int      # out_dim
                ]
                lib.ggml_gemv_q8_0_avx2.restype = None

            # Strategy C: Masked GEMVs for Output LM Head Cold-Tier Pruning
            if hasattr(lib, "ggml_gemv_masked_q2_k_avx2"):
                lib.ggml_gemv_masked_q2_k_avx2.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_void_p,  # x
                    ctypes.c_void_p,  # y
                    ctypes.c_int,     # in_dim
                    ctypes.c_int,     # out_dim
                    ctypes.c_void_p   # skip_mask (uint8_t*)
                ]
                lib.ggml_gemv_masked_q2_k_avx2.restype = None

            if hasattr(lib, "ggml_gemv_masked_q3_k_avx2"):
                lib.ggml_gemv_masked_q3_k_avx2.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_void_p,  # x
                    ctypes.c_void_p,  # y
                    ctypes.c_int,     # in_dim
                    ctypes.c_int,     # out_dim
                    ctypes.c_void_p   # skip_mask (uint8_t*)
                ]
                lib.ggml_gemv_masked_q3_k_avx2.restype = None

            if hasattr(lib, "ggml_gemv_masked_q4_k_avx2"):
                lib.ggml_gemv_masked_q4_k_avx2.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_void_p,  # x
                    ctypes.c_void_p,  # y
                    ctypes.c_int,     # in_dim
                    ctypes.c_int,     # out_dim
                    ctypes.c_void_p   # skip_mask (uint8_t*)
                ]
                lib.ggml_gemv_masked_q4_k_avx2.restype = None

            if hasattr(lib, "ggml_gemv_masked_q6_k_avx2"):
                lib.ggml_gemv_masked_q6_k_avx2.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_void_p,  # x
                    ctypes.c_void_p,  # y
                    ctypes.c_int,     # in_dim
                    ctypes.c_int,     # out_dim
                    ctypes.c_void_p   # skip_mask (uint8_t*)
                ]
                lib.ggml_gemv_masked_q6_k_avx2.restype = None

            if hasattr(lib, "ggml_gemv_masked_q8_0_avx2"):
                lib.ggml_gemv_masked_q8_0_avx2.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_void_p,  # x
                    ctypes.c_void_p,  # y
                    ctypes.c_int,     # in_dim
                    ctypes.c_int,     # out_dim
                    ctypes.c_void_p   # skip_mask (uint8_t*)
                ]
                lib.ggml_gemv_masked_q8_0_avx2.restype = None

            # Gate-Conditioned FFN Active Up GEMV and Mask Builder
            if hasattr(lib, "build_gate_active_mask"):
                lib.build_gate_active_mask.argtypes = [
                    ctypes.c_void_p,  # gate (float*)
                    ctypes.c_void_p,  # mask (uint8_t*)
                    ctypes.c_int,     # dim
                    ctypes.c_float    # threshold
                ]
                lib.build_gate_active_mask.restype = ctypes.c_int

            if hasattr(lib, "ggml_gemv_active_rows_q2_k_avx2"):
                lib.ggml_gemv_active_rows_q2_k_avx2.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_void_p,  # x
                    ctypes.c_void_p,  # y
                    ctypes.c_int,     # in_dim
                    ctypes.c_int,     # out_dim
                    ctypes.c_void_p   # active_mask (uint8_t*)
                ]
                lib.ggml_gemv_active_rows_q2_k_avx2.restype = None

            if hasattr(lib, "ggml_fused_gate_up_swiglu_q2_k_avx2"):
                lib.ggml_fused_gate_up_swiglu_q2_k_avx2.argtypes = [
                    ctypes.c_void_p,  # gate_raw
                    ctypes.c_void_p,  # up_raw
                    ctypes.c_void_p,  # x
                    ctypes.c_void_p,  # act_out
                    ctypes.c_int,     # in_dim
                    ctypes.c_int,     # out_dim
                    ctypes.c_float    # gate_threshold
                ]
                lib.ggml_fused_gate_up_swiglu_q2_k_avx2.restype = None

            if hasattr(lib, "ggml_fused_gate_up_swiglu_batch_q2_k_avx2"):
                lib.ggml_fused_gate_up_swiglu_batch_q2_k_avx2.argtypes = [
                    ctypes.c_void_p,  # gate_raw
                    ctypes.c_void_p,  # up_raw
                    ctypes.c_void_p,  # x_batch
                    ctypes.c_void_p,  # act_batch
                    ctypes.c_int,     # in_dim
                    ctypes.c_int,     # out_dim
                    ctypes.c_int,     # batch_size
                    ctypes.c_float    # gate_threshold
                ]
                lib.ggml_fused_gate_up_swiglu_batch_q2_k_avx2.restype = None

            if hasattr(lib, "ggml_gemv_candidates_q6_k_avx2"):
                lib.ggml_gemv_candidates_q6_k_avx2.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_void_p,  # x
                    ctypes.c_void_p,  # y
                    ctypes.c_int,     # in_dim
                    ctypes.c_void_p,  # candidate_indices (int32_t*)
                    ctypes.c_int      # num_candidates
                ]
                lib.ggml_gemv_candidates_q6_k_avx2.restype = None

            # Weight-Tiled Batch GEMM for Ultra-Fast Prefill (Reuses in-register weights across N tokens)
            if hasattr(lib, "ggml_gemm_batch_q2_k_avx2"):
                lib.ggml_gemm_batch_q2_k_avx2.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_void_p,  # x_batch
                    ctypes.c_void_p,  # y_batch
                    ctypes.c_int,     # in_dim
                    ctypes.c_int,     # out_dim
                    ctypes.c_int      # batch_size
                ]
                lib.ggml_gemm_batch_q2_k_avx2.restype = None

            if hasattr(lib, "ggml_gemm_batch_q3_k_avx2"):
                lib.ggml_gemm_batch_q3_k_avx2.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_void_p,  # x_batch
                    ctypes.c_void_p,  # y_batch
                    ctypes.c_int,     # in_dim
                    ctypes.c_int,     # out_dim
                    ctypes.c_int      # batch_size
                ]
                lib.ggml_gemm_batch_q3_k_avx2.restype = None

            if hasattr(lib, "ggml_gemm_batch_q4_k_avx2"):
                lib.ggml_gemm_batch_q4_k_avx2.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_void_p,  # x_batch
                    ctypes.c_void_p,  # y_batch
                    ctypes.c_int,     # in_dim
                    ctypes.c_int,     # out_dim
                    ctypes.c_int      # batch_size
                ]
                lib.ggml_gemm_batch_q4_k_avx2.restype = None

            if hasattr(lib, "ggml_gemm_batch_q6_k_avx2"):
                lib.ggml_gemm_batch_q6_k_avx2.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_void_p,  # x_batch
                    ctypes.c_void_p,  # y_batch
                    ctypes.c_int,     # in_dim
                    ctypes.c_int,     # out_dim
                    ctypes.c_int      # batch_size
                ]
                lib.ggml_gemm_batch_q6_k_avx2.restype = None

            # Native BitNet 1.58-Bit (Multiplication-Free) AVX2 Kernels
            if hasattr(lib, "gemv_bitnet_t1_58_avx2"):
                lib.gemv_bitnet_t1_58_avx2.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_void_p,  # x
                    ctypes.c_void_p,  # y
                    ctypes.c_int,     # in_dim
                    ctypes.c_int      # out_dim
                ]
                lib.gemv_bitnet_t1_58_avx2.restype = None

            if hasattr(lib, "gemv_bitnet_t1_58_masked_avx2"):
                lib.gemv_bitnet_t1_58_masked_avx2.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_void_p,  # x
                    ctypes.c_void_p,  # y
                    ctypes.c_int,     # in_dim
                    ctypes.c_int,     # out_dim
                    ctypes.c_void_p   # skip_mask (uint8_t*)
                ]
                lib.gemv_bitnet_t1_58_masked_avx2.restype = None

            # Native BitNet Base-3 (1.7 bits/param) AVX2 Kernels
            if hasattr(lib, "gemv_bitnet_base3_avx2"):
                lib.gemv_bitnet_base3_avx2.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_void_p,  # x
                    ctypes.c_void_p,  # y
                    ctypes.c_int,     # in_dim
                    ctypes.c_int      # out_dim
                ]
                lib.gemv_bitnet_base3_avx2.restype = None

            if hasattr(lib, "gemv_bitnet_base3_masked_avx2"):
                lib.gemv_bitnet_base3_masked_avx2.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_void_p,  # x
                    ctypes.c_void_p,  # y
                    ctypes.c_int,     # in_dim
                    ctypes.c_int,     # out_dim
                    ctypes.c_void_p   # skip_mask (uint8_t*)
                ]
                lib.gemv_bitnet_base3_masked_avx2.restype = None

            if hasattr(lib, "ggml_embedding_q2_k"):
                lib.ggml_embedding_q2_k.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_int,     # token_id
                    ctypes.c_void_p,  # out_x
                    ctypes.c_int      # d_model
                ]
                lib.ggml_embedding_q2_k.restype = None

            if hasattr(lib, "ggml_embedding_q3_k"):
                lib.ggml_embedding_q3_k.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_int,     # token_id
                    ctypes.c_void_p,  # out_x
                    ctypes.c_int      # d_model
                ]
                lib.ggml_embedding_q3_k.restype = None

            if hasattr(lib, "ggml_embedding_q4_k"):
                lib.ggml_embedding_q4_k.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_int,     # token_id
                    ctypes.c_void_p,  # out_x
                    ctypes.c_int      # d_model
                ]
                lib.ggml_embedding_q4_k.restype = None

            if hasattr(lib, "ggml_embedding_q6_k"):
                lib.ggml_embedding_q6_k.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_int,     # token_id
                    ctypes.c_void_p,  # out_x
                    ctypes.c_int      # d_model
                ]
                lib.ggml_embedding_q6_k.restype = None

            if hasattr(lib, "ggml_embedding_q8_0"):
                lib.ggml_embedding_q8_0.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_int,     # token_id
                    ctypes.c_void_p,  # out_x
                    ctypes.c_int      # d_model
                ]
                lib.ggml_embedding_q8_0.restype = None

            if hasattr(lib, "ggml_embedding_f16"):
                lib.ggml_embedding_f16.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_int,     # token_id
                    ctypes.c_void_p,  # out_x
                    ctypes.c_int      # d_model
                ]
                lib.ggml_embedding_f16.restype = None

            if hasattr(lib, "ggml_embedding_f32"):
                lib.ggml_embedding_f32.argtypes = [
                    ctypes.c_void_p,  # raw_tensor
                    ctypes.c_int,     # token_id
                    ctypes.c_void_p,  # out_x
                    ctypes.c_int      # d_model
                ]
                lib.ggml_embedding_f32.restype = None

            if hasattr(lib, "rms_norm_f32"):
                lib.rms_norm_f32.argtypes = [
                    ctypes.c_void_p,  # x
                    ctypes.c_void_p,  # w
                    ctypes.c_void_p,  # y
                    ctypes.c_int,     # dim
                    ctypes.c_float    # eps
                ]
                lib.rms_norm_f32.restype = None

            if hasattr(lib, "swiglu_f32"):
                lib.swiglu_f32.argtypes = [
                    ctypes.c_void_p,  # gate
                    ctypes.c_void_p,  # up
                    ctypes.c_void_p,  # out
                    ctypes.c_int      # dim
                ]
                lib.swiglu_f32.restype = None

            if hasattr(lib, "rope_f32"):
                lib.rope_f32.argtypes = [
                    ctypes.c_void_p,  # q
                    ctypes.c_void_p,  # k
                    ctypes.c_int,     # n_heads
                    ctypes.c_int,     # n_kv_heads
                    ctypes.c_int,     # head_dim
                    ctypes.c_int,     # pos
                    ctypes.c_float    # freq_base
                ]
                lib.rope_f32.restype = None

            if hasattr(lib, "vec_add_f32"):
                lib.vec_add_f32.argtypes = [
                    ctypes.c_void_p,  # dst
                    ctypes.c_void_p,  # src
                    ctypes.c_int      # dim
                ]
                lib.vec_add_f32.restype = None

            if hasattr(lib, "gqa_attention_f32"):
                lib.gqa_attention_f32.argtypes = [
                    ctypes.c_void_p,  # q
                    ctypes.c_void_p,  # k_cache
                    ctypes.c_void_p,  # v_cache
                    ctypes.c_void_p,  # out
                    ctypes.c_int,     # n_heads
                    ctypes.c_int,     # n_kv_heads
                    ctypes.c_int,     # head_dim
                    ctypes.c_int      # seq_len
                ]
                lib.gqa_attention_f32.restype = None

            if hasattr(lib, "flash_attention_cpu_f32"):
                lib.flash_attention_cpu_f32.argtypes = [
                    ctypes.c_void_p,  # q
                    ctypes.c_void_p,  # k_cache
                    ctypes.c_void_p,  # v_cache
                    ctypes.c_void_p,  # out
                    ctypes.c_int,     # n_heads
                    ctypes.c_int,     # n_kv_heads
                    ctypes.c_int,     # head_dim
                    ctypes.c_int      # seq_len
                ]
                lib.flash_attention_cpu_f32.restype = None

            if hasattr(lib, "omp_set_threads"):
                lib.omp_set_threads.argtypes = [ctypes.c_int]
                lib.omp_set_threads.restype = None

            if hasattr(lib, "omp_get_threads"):
                lib.omp_get_threads.argtypes = []
                lib.omp_get_threads.restype = ctypes.c_int

            if hasattr(lib, "unified_forward_layers_avx2"):
                lib.unified_forward_layers_avx2.argtypes = [
                    ctypes.POINTER(LayerDescC),  # layers
                    ctypes.c_int,                # num_layers
                    ctypes.c_void_p,             # x_batch
                    ctypes.c_void_p,             # k_cache
                    ctypes.c_void_p,             # v_cache
                    ctypes.c_int,                # batch_size
                    ctypes.c_int,                # start_pos
                    ctypes.c_int,                # max_ctx
                    ctypes.c_int,                # d_model
                    ctypes.c_int,                # num_heads
                    ctypes.c_int,                # num_kv_heads
                    ctypes.c_int,                # head_dim
                    ctypes.c_int,                # d_ffn
                    ctypes.c_float,              # eps
                    ctypes.c_float,              # freq_base
                    ctypes.c_float,              # gate_threshold
                ]
                lib.unified_forward_layers_avx2.restype = None

            if hasattr(lib, "unified_forward_layers_particle_avx2"):
                lib.unified_forward_layers_particle_avx2.argtypes = [
                    ctypes.POINTER(LayerDescC),         # layers
                    ctypes.POINTER(ParticleLayerDescC), # p_layers
                    ctypes.c_int,                       # num_layers
                    ctypes.c_void_p,                    # x_batch
                    ctypes.c_void_p,                    # k_cache
                    ctypes.c_void_p,                    # v_cache
                    ctypes.c_int,                       # batch_size
                    ctypes.c_int,                       # start_pos
                    ctypes.c_int,                       # max_ctx
                    ctypes.c_int,                       # d_model
                    ctypes.c_int,                       # num_heads
                    ctypes.c_int,                       # num_kv_heads
                    ctypes.c_int,                       # head_dim
                    ctypes.c_int,                       # d_ffn
                    ctypes.c_float,                     # eps
                    ctypes.c_float,                     # freq_base
                    ctypes.c_float,                     # gate_threshold
                    ctypes.c_void_p,                    # stats_out (uint64_t[2])
                ]
                lib.unified_forward_layers_particle_avx2.restype = None

            if hasattr(lib, "permute_rows_bytes"):
                lib.permute_rows_bytes.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_int64,
                ]
                lib.permute_rows_bytes.restype = None

            if hasattr(lib, "permute_ffn_down_q3k_avx2"):
                lib.permute_ffn_down_q3k_avx2.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                ]
                lib.permute_ffn_down_q3k_avx2.restype = None

            _cpp_gemv_lib = lib
        except Exception:
            _cpp_gemv_lib = None
    return _cpp_gemv_lib


# Backward-compatible specialized class for Q4
class QuantizedLinearQ4(QuantizedLinear):
    def __init__(self, in_features: int, out_features: int, bits: int = 4, bias: bool = False, block_size: int = 32, **kwargs):
        super().__init__(in_features=in_features, out_features=out_features, bits=4, bias=bias, block_size=block_size)

    @classmethod
    def from_float(cls, linear_layer: nn.Linear, bits: int = 4, block_size: int = 32, **kwargs) -> "QuantizedLinearQ4":
        return super().from_float(linear_layer, bits=4, block_size=block_size)


# =============================================================================
# AUTO-QUANTIZATION SELECTOR FOR HARDWARE CONSTRAINTS
# =============================================================================
def auto_select_quantization(param_count_billions: float, free_dram_gb: float) -> Dict[str, Any]:
    """
    Automatically selects the highest fidelity quantization level (Q1..Q6) that
    strictly fits inside available physical DRAM without triggering swap thrashing or OS freeze.
    """
    # Footprint estimates per bit-rate (GB)
    # Weights + scale overhead + 0.5 GB runtime buffers
    estimates = {
        "Q6": param_count_billions * 0.75 + 0.6,
        "Q5": param_count_billions * 0.63 + 0.5,
        "Q4": param_count_billions * 0.50 + 0.4,
        "Q3": param_count_billions * 0.38 + 0.3,
        "Q2": param_count_billions * 0.28 + 0.3,
        "Q1": param_count_billions * 0.15 + 0.2,
    }
    
    # Leave at least 0.8 GB safety headroom for Linux OS
    safe_budget = max(free_dram_gb - 0.8, 1.0)
    
    for quant_mode in ["Q6", "Q5", "Q4", "Q3", "Q2", "Q1"]:
        if estimates[quant_mode] <= safe_budget:
            return {
                "selected_mode": quant_mode,
                "projected_ram_gb": round(estimates[quant_mode], 2),
                "safe_budget_gb": round(safe_budget, 2),
                "status": "FITS_PHYSICAL_RAM",
                "risk": "NONE"
            }
            
    return {
        "selected_mode": "Q1",
        "projected_ram_gb": round(estimates["Q1"], 2),
        "safe_budget_gb": round(safe_budget, 2),
        "status": "CRITICAL",
        "risk": "Requires virtual memory / swap"
    }


# ============================================================================
# BITNET b1.58 TERNARY QUANTIZATION ENGINE (Extreme Low-Memory Inference)
# ============================================================================

def quantize_to_ternary_1_58(weights: torch.Tensor, block_size: int = 32) -> Tuple[torch.Tensor, torch.Tensor, torch.Size]:
    """
    Quantizes float weights to ternary {-1, 0, +1} (BitNet b1.58).
    Packs 5 weights into 1 byte (1.6 bits/weight effective).
    """
    orig_shape = weights.shape
    flattened = weights.reshape(-1)
    
    pad_unit = 5 * block_size
    pad_len = (pad_unit - (flattened.numel() % pad_unit)) % pad_unit
    if pad_len > 0:
        flattened = torch.cat([flattened, torch.zeros(pad_len, dtype=weights.dtype, device=weights.device)])
        
    num_blocks = flattened.numel() // block_size
    blocks = flattened.view(num_blocks, block_size)
    scales = torch.mean(torch.abs(blocks), dim=1, keepdim=True).clamp(min=1e-6)
    norm_w = blocks / scales
    
    ternary = torch.round(torch.clamp(norm_w, -1.0, 1.0))
    base3 = (ternary + 1.0).to(torch.uint8).view(-1)
    
    d0 = base3[0::5]
    d1 = base3[1::5]
    d2 = base3[2::5]
    d3 = base3[3::5]
    d4 = base3[4::5]
    
    packed = (d0 + d1 * 3 + d2 * 9 + d3 * 27 + d4 * 81).to(torch.uint8)
    return packed, scales.squeeze(1).to(torch.float16), orig_shape


def dequantize_ternary_1_58(packed: torch.Tensor, scales: torch.Tensor, orig_shape: torch.Size, block_size: int = 32) -> torch.Tensor:
    """
    Dequantizes base-3 packed 1.58-bit weights back to float using fast integer arithmetic.
    """
    num_packed = packed.numel()
    
    p = packed.to(torch.int32)
    d0 = (p % 3) - 1
    p = p // 3
    d1 = (p % 3) - 1
    p = p // 3
    d2 = (p % 3) - 1
    p = p // 3
    d3 = (p % 3) - 1
    p = p // 3
    d4 = (p % 3) - 1
    
    unpacked = torch.stack([d0, d1, d2, d3, d4], dim=1).reshape(-1).to(torch.float32)
    num_blocks = scales.numel()
    blocks = unpacked.view(num_blocks, block_size)
    s = scales.unsqueeze(1).to(torch.float32)
    dequant = blocks * s
    return dequant.view(-1)[:orig_shape.numel()].view(orig_shape)


class TernaryLinear1_58(nn.Module):
    """
    Memory-efficient Linear Layer powered by 1.58-Bit Ternary Weights.
    Reduces memory footprint by 10x compared to FP16!
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = False, block_size: int = 32, init_empty: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.block_size = block_size
        self.orig_shape = torch.Size([out_features, in_features])

        num_elements = out_features * in_features
        pad_unit = 5 * block_size
        pad_len = (pad_unit - (num_elements % pad_unit)) % pad_unit
        total_elems = num_elements + pad_len
        num_blocks = total_elems // block_size
        packed_bytes = total_elems // 5

        if init_empty:
            self.register_buffer("packed_weights", torch.zeros(packed_bytes, dtype=torch.uint8))
            self.register_buffer("scales", torch.ones(num_blocks, dtype=torch.float16))
        else:
            temp_w = torch.randn(out_features, in_features) * (1.0 / math.sqrt(in_features))
            packed, scales, shape = quantize_to_ternary_1_58(temp_w, block_size=block_size)
            self.register_buffer("packed_weights", packed)
            self.register_buffer("scales", scales)
            self.orig_shape = shape
        
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_float(cls, linear_layer: nn.Linear, block_size: int = 32) -> "TernaryLinear1_58":
        t_layer = cls(linear_layer.in_features, linear_layer.out_features, bias=(linear_layer.bias is not None), block_size=block_size)
        with torch.no_grad():
            packed, scales, shape = quantize_to_ternary_1_58(linear_layer.weight.data, block_size=block_size)
            t_layer.packed_weights = packed
            t_layer.scales = scales
            t_layer.orig_shape = shape
            if linear_layer.bias is not None:
                t_layer.bias = nn.Parameter(linear_layer.bias.data.clone())
        return t_layer

    @property
    def memory_bytes(self) -> int:
        return (
            self.packed_weights.numel() * self.packed_weights.element_size() +
            self.scales.numel() * self.scales.element_size()
        )

    @property
    def compression_ratio_vs_fp16(self) -> float:
        uncompressed = self.in_features * self.out_features * 2
        return uncompressed / max(self.memory_bytes, 1)

    def dequantize(self) -> torch.Tensor:
        return dequantize_ternary_1_58(self.packed_weights, self.scales, self.orig_shape, self.block_size)

    def forward(self, x: torch.Tensor, active_out_indices: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Ternary BitNet 1.58 linear evaluation
        w = self.dequantize()
        if active_out_indices is not None:
            w = w[active_out_indices]
            b = self.bias[active_out_indices] if self.bias is not None else None
        else:
            b = self.bias
        return torch.nn.functional.linear(x, w, b)
