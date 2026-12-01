"""
Unit tests for RAM Reduction and Memory Guard components:
- Quantized INT8 KV Cache & Dynamic Eviction
- Live Hardware RAMGuard (Windows / Linux)
- Zero-Allocation Activation Scratchpad Pool
"""

import unittest
import torch
from core.kv_cache import KVCache
from core.hardware import get_system_ram_status, RAMGuard
from core.kv_cache import ActivationScratchpad


class TestRAMOptimizations(unittest.TestCase):
    def test_quantized_kv_cache_compression(self):
        # 1. Compare F32 vs INT8 footprints
        kv_f32 = KVCache(num_layers=4, num_kv_heads=2, head_dim=64, max_seq_len=1024, quantize_mode="none")
        kv_int8 = KVCache(num_layers=4, num_kv_heads=2, head_dim=64, max_seq_len=1024, quantize_mode="int8")

        self.assertAlmostEqual(kv_f32.memory_footprint_mb, 4.0, delta=0.1)
        self.assertLess(kv_int8.memory_footprint_mb, 1.2)  # ~73.5% reduction
        
        # 2. Verify numerical fidelity after quantization-dequantization roundtrip
        k = torch.randn(1, 2, 4, 64)
        v = torch.randn(1, 2, 4, 64)
        ak, av = kv_int8.update(0, k, v)

        self.assertEqual(ak.shape, (1, 2, 4, 64))
        self.assertEqual(av.shape, (1, 2, 4, 64))

        cos_sim_k = torch.cosine_similarity(k.flatten(), ak.flatten(), dim=0).item()
        cos_sim_v = torch.cosine_similarity(v.flatten(), av.flatten(), dim=0).item()
        self.assertGreater(cos_sim_k, 0.999)
        self.assertGreater(cos_sim_v, 0.999)

    def test_kv_cache_evict_oldest(self):
        kv = KVCache(num_layers=2, num_kv_heads=2, head_dim=32, max_seq_len=32, quantize_mode="int8")
        k = torch.randn(1, 2, 8, 32)
        v = torch.randn(1, 2, 8, 32)
        kv.update(0, k, v)
        kv.update(1, k, v)
        self.assertEqual(kv.current_seq_len, 8)

        # Evict 4 tokens
        kv.evict_oldest(4)
        self.assertEqual(kv.current_seq_len, 4)

    def test_ram_guard_live_assessment(self):
        guard = RAMGuard(critical_threshold_gb=0.8, caution_threshold_gb=1.5)
        assessment = guard.assess()

        self.assertIn("platform", assessment)
        self.assertIn("total_ram_gb", assessment)
        self.assertIn("available_ram_gb", assessment)
        self.assertIn("status", assessment)
        self.assertIn("action", assessment)
        self.assertIn(assessment["status"], ["NORMAL", "CAUTION", "CRITICAL"])
        self.assertIn(assessment["action"], ["OPTIMAL", "CAUTION", "THROTTLE"])
        self.assertGreater(assessment["total_ram_gb"], 0.0)

    def test_activation_scratchpad(self):
        pad = ActivationScratchpad(batch_size=1, max_seq_len=128, d_model=256, d_ffn=1024, num_heads=8)
        self.assertGreater(pad.allocated_mb, 0.0)

        r_slice = pad.get_residual_slice(16)
        g_slice, u_slice = pad.get_ffn_slices(16)
        attn_slice = pad.get_attn_score_slice(16, 16)

        self.assertEqual(r_slice.shape, (1, 16, 256))
        self.assertEqual(g_slice.shape, (1, 16, 1024))
        self.assertEqual(u_slice.shape, (1, 16, 1024))
        self.assertEqual(attn_slice.shape, (1, 8, 16, 16))


if __name__ == "__main__":
    unittest.main()
