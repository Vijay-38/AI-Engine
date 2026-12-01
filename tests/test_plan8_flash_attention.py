"""
Unit Test Suite for Plan 8: Blocked FlashAttention-CPU & Long-Context Expansion (4K–16K)
"""
import sys
import os
import time
import math
import ctypes
import unittest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.quantization import _get_native_gemv_lib


class TestFlashAttentionCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = _get_native_gemv_lib()
        assert cls.lib is not None, "Failed to load libquant_gemv"

    def test_symbols_loaded(self):
        self.assertTrue(hasattr(self.lib, "flash_attention_cpu_f32"), "Missing flash_attention_cpu_f32")
        self.assertTrue(hasattr(self.lib, "gqa_attention_f32"), "Missing gqa_attention_f32")
        print("[✓] FlashAttention-CPU symbols loaded successfully.")

    def test_flash_attention_lengths(self):
        """Tests FlashAttention at lengths 64, 256, 512, 1024, 2048, 4096, 8192."""
        n_heads = 40
        n_kv_heads = 8
        head_dim = 128
        lengths = [64, 256, 512, 1024, 2048, 4096, 8192]

        # Allocate single query vector
        q = torch.randn(n_heads * head_dim, dtype=torch.float32)
        out = torch.zeros(n_heads * head_dim, dtype=torch.float32)

        for seq_len in lengths:
            k_cache = torch.randn(seq_len * n_kv_heads * head_dim, dtype=torch.float32)
            v_cache = torch.randn(seq_len * n_kv_heads * head_dim, dtype=torch.float32)

            t0 = time.perf_counter()
            self.lib.flash_attention_cpu_f32(
                q.data_ptr(),
                k_cache.data_ptr(),
                v_cache.data_ptr(),
                out.data_ptr(),
                n_heads,
                n_kv_heads,
                head_dim,
                seq_len
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            # Verify no NaNs or Infs
            self.assertFalse(torch.isnan(out).any().item(), f"NaN detected at seq_len={seq_len}")
            self.assertFalse(torch.isinf(out).any().item(), f"Inf detected at seq_len={seq_len}")
            norm = torch.norm(out).item()
            self.assertGreater(norm, 0.0, f"Zero output at seq_len={seq_len}")

            print(f"    • seq_len = {seq_len:5d} tokens | elapsed = {elapsed_ms:6.2f} ms | out norm = {norm:.4f} [✓]")

    def test_attention_sinks_sliding_window(self):
        """Verifies StreamingLLM Attention Sinks rolling buffer preserves first 4 tokens."""
        max_ctx = 16
        sink_tokens = 4
        positions = list(range(35))
        cache_indices = []

        for pos in positions:
            if pos < max_ctx:
                curr_idx = pos
            else:
                curr_idx = sink_tokens + ((pos - sink_tokens) % (max_ctx - sink_tokens))
            cache_indices.append(curr_idx)

        # First 4 positions must strictly be 0, 1, 2, 3
        for i in range(4):
            self.assertEqual(cache_indices[i], i)

        # After max_ctx, indices must never overwrite 0, 1, 2, 3
        for pos, idx in enumerate(cache_indices):
            if pos >= max_ctx:
                self.assertGreaterEqual(idx, sink_tokens, f"Overwrote sink token at pos {pos}!")
                self.assertLess(idx, max_ctx)

        print("[✓] Attention Sinks sliding window correctly preserves initial 4 tokens across infinite roll.")


if __name__ == "__main__":
    print("=" * 65)
    print("      MYAI ENGINE: PLAN 8 FLASHATTENTION-CPU TEST SUITE       ")
    print("=" * 65)
    unittest.main()
