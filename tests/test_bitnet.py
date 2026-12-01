"""
Unit Tests for BitNet 1.58-Bit (Ternary {-1, 0, +1}) Architecture.
Verifies quantization, dequantization, zero-multiplication correctness,
and memory compression ratios.
"""

import unittest
import torch
import numpy as np

from core.bitnet import quantize_to_bitnet_158, dequantize_bitnet_158


class TestBitNet158(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_bitnet_quantize_dequantize_shapes(self):
        """Verifies that 2D weight matrix quantizes and dequantizes with exact matching dimensions."""
        out_dim = 64
        in_dim = 128
        w = torch.randn(out_dim, in_dim, dtype=torch.float32)

        packed_bytes = quantize_to_bitnet_158(w, block_size=32)
        # Expected size: (out_dim * (in_dim / 32)) * 10 bytes
        expected_bytes = (out_dim * (in_dim // 32)) * 10
        self.assertEqual(len(packed_bytes), expected_bytes)

        w_dequant = dequantize_bitnet_158(packed_bytes, out_dim, in_dim, block_size=32)
        self.assertEqual(w_dequant.shape, w.shape)

    def test_bitnet_ternary_values_only(self):
        """Verifies that all dequantized values in a block are strictly -scale, 0, or +scale."""
        out_dim = 4
        in_dim = 32
        w = torch.randn(out_dim, in_dim, dtype=torch.float32)

        packed_bytes = quantize_to_bitnet_158(w, block_size=32)
        w_dequant = dequantize_bitnet_158(packed_bytes, out_dim, in_dim, block_size=32)

        for r in range(out_dim):
            row = w_dequant[r].numpy()
            non_zeros = row[row != 0.0]
            if len(non_zeros) > 0:
                scale = np.abs(non_zeros[0])
                for val in non_zeros:
                    self.assertAlmostEqual(np.abs(val), scale, places=2)

    def test_multiplication_free_dot_product_equivalence(self):
        """
        Verifies that ternary addition-subtraction dot product produces
        the exact same numerical output as standard floating-point dot product.
        """
        x = torch.randn(32, dtype=torch.float32)
        # Ternary weights: values strictly in {-scale, 0, +scale}
        scale = 0.25
        w_ternary_int = torch.randint(-1, 2, (32,), dtype=torch.float32) # {-1, 0, +1}
        w_float = w_ternary_int * scale

        # Standard floating-point dot product (with multiplications)
        expected = torch.dot(x, w_float).item()

        # Multiplication-free addition & subtraction
        pos_sum = x[w_ternary_int == 1].sum().item() if (w_ternary_int == 1).any() else 0.0
        neg_sum = x[w_ternary_int == -1].sum().item() if (w_ternary_int == -1).any() else 0.0
        actual = (pos_sum - neg_sum) * scale

        self.assertAlmostEqual(actual, expected, places=4)

    def test_compression_ratio(self):
        """
        Confirms that BitNet 1.58-bit stores weights at ~2.5 bits per weight
        compared to FP16 (16 bits) and FP32 (32 bits), achieving > 84% compression.
        """
        out_dim = 5120
        in_dim = 5120 # Standard Qwen 14B layer dimension
        w = torch.randn(out_dim, in_dim, dtype=torch.float32)

        packed = quantize_to_bitnet_158(w, block_size=32)
        fp32_bytes = out_dim * in_dim * 4
        fp16_bytes = out_dim * in_dim * 2
        bitnet_bytes = len(packed)

        compression_vs_fp16 = (1.0 - (bitnet_bytes / fp16_bytes)) * 100.0
        compression_vs_fp32 = (1.0 - (bitnet_bytes / fp32_bytes)) * 100.0

        # BitNet is 10 bytes / 32 weights = 2.5 bits/weight vs 16 bits = 84.375% savings!
        self.assertGreater(compression_vs_fp16, 84.0)
        self.assertGreater(compression_vs_fp32, 92.0)
        print(f"\n[BitNet 1.58] FP32 Size: {fp32_bytes/(1024*1024):.1f} MB | FP16 Size: {fp16_bytes/(1024*1024):.1f} MB | BitNet Size: {bitnet_bytes/(1024*1024):.1f} MB ({compression_vs_fp16:.1f}% RAM Saved!)")


if __name__ == "__main__":
    unittest.main()
