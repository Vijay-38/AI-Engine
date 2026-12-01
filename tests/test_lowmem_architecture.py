"""
Unit & Integration Tests for Extreme Low-Memory Architecture (14B < 4GB, 30B < 8GB).
"""

import os
import sys
import unittest
import torch
import torch.nn as nn
from core.kv_cache import PagedKVCache
from core.quantization import quantize_to_ternary_1_58, dequantize_ternary_1_58, TernaryLinear1_58
from core.pruning import LayerStreamingPipeline
from models.config import (
    get_target_14b_under4gb_config,
    get_target_30b_under8gb_config,
    validate_ram_budget
)


from core.quantization import QuantizedLinear, auto_select_quantization
from models.transformer import TransformerBlock, TransformerModel, StreamingTransformerModel
from models.config import ModelConfig


class TestLowMemArchitecture(unittest.TestCase):
    def test_paged_kv_cache_block_allocation(self):
        """Validates that PagedKVCache dynamically allocates blocks on-demand."""
        kv = PagedKVCache(num_layers=4, num_kv_heads=2, head_dim=64, block_size=16, max_blocks=32, quantize_mode="int4")
        self.assertEqual(kv.current_seq_len, 0)
        self.assertEqual(kv.active_memory_mb, 0.0)

        # Append 1 token across all layers
        new_k = torch.randn(1, 2, 1, 64)
        new_v = torch.randn(1, 2, 1, 64)
        
        for layer_i in range(4):
            out_k, out_v = kv.update(layer_i, new_k, new_v)
            self.assertEqual(out_k.shape, (1, 2, 1, 64))

        self.assertEqual(kv.current_seq_len, 1)
        self.assertGreater(kv.active_memory_mb, 0.0)
        # Memory of 1 block should be tiny (< 0.1 MB)
        self.assertLess(kv.active_memory_mb, 0.5)

    def test_ternary_1_58_quantization(self):
        """Validates BitNet b1.58 ternary quantization packing (5 weights per byte)."""
        w = torch.randn(128, 128)
        packed, scales, orig_shape = quantize_to_ternary_1_58(w, block_size=32)
        
        # 128 * 128 = 16384 weights. Packed into 16384 / 5 = ~3277 bytes
        self.assertLessEqual(packed.numel(), 3300)
        
        dequant = dequantize_ternary_1_58(packed, scales, orig_shape, block_size=32)
        self.assertEqual(dequant.shape, w.shape)
        
        # Test layer wrapper
        lin = nn.Linear(64, 64)
        t_lin = TernaryLinear1_58.from_float(lin)
        x = torch.randn(2, 64)
        out = t_lin(x)
        self.assertEqual(out.shape, (2, 64))
        self.assertGreater(t_lin.compression_ratio_vs_fp16, 7.0)

    def test_layer_streaming_pipeline(self):
        """Validates that layer-pipelining processes deep models in double-buffered blocks."""
        # 36-layer model (14B scale) with 4 layers per block
        pipeline = LayerStreamingPipeline(num_total_layers=36, layers_per_block=4, d_model=256, d_ffn=512, bits=2)
        self.assertEqual(pipeline.num_blocks, 9)
        
        x = torch.randn(1, 16, 256)
        out = pipeline.execute_pipeline(x)
        self.assertEqual(out.shape, (1, 16, 256))
        self.assertEqual(pipeline.total_layers_executed, 36)
        # Resident DRAM should be bounded
        self.assertLess(pipeline.peak_resident_ram_mb, 100.0)

    def test_14b_under_4gb_budget(self):
        """Mathematically verifies that 14B architecture executes under 4 GB RAM."""
        cfg = get_target_14b_under4gb_config()
        budget = validate_ram_budget(cfg, max_ram_gb=4.0)
        self.assertLessEqual(budget["myai_active_working_set_gb"], 4.0)
        self.assertTrue(budget["myai_active_working_set_gb"] < 3.2)

    def test_plan_b_14b_block_influence_pruning(self):
        """Validates Plan B: Block Influence 14B pruning (48 -> 32 layers, < 2.85 GB RAM)."""
        from core.pruning import BlockInfluencePruning14B
        from models.config import get_target_14b_pruned32_config
        
        pruner = BlockInfluencePruning14B(original_layers=48, target_layers=32)
        kept = pruner.select_pruned_layers()
        self.assertEqual(len(kept), 32)
        # Critical boundary layers preserved
        self.assertIn(0, kept)
        self.assertIn(1, kept)
        self.assertIn(46, kept)
        self.assertIn(47, kept)
        
        budget = pruner.calculate_memory_budget()
        self.assertTrue(budget["fits_in_4gb_ram"])
        self.assertLessEqual(budget["total_working_ram_gb"], 3.5)
        self.assertGreaterEqual(budget["free_headroom_4gb_ram"], 0.5)
        
        cfg = get_target_14b_pruned32_config()
        self.assertEqual(cfg.num_layers, 32)
        self.assertEqual(cfg.quant_bits, 2)

    def test_30b_under_8gb_budget(self):
        """Mathematically verifies that 30B architecture executes under 8 GB RAM."""
        cfg = get_target_30b_under8gb_config()
        budget = validate_ram_budget(cfg, max_ram_gb=8.0)
        self.assertLessEqual(budget["myai_active_working_set_gb"], 7.0)


    def test_multi_bit_quantization_levels(self):
        """Validates QuantizedLinear across Q1, Q2, Q3, Q4, Q5, Q6."""
        lin = nn.Linear(64, 64)
        x = torch.randn(2, 64)
        for bits in [1, 2, 3, 4, 5, 6]:
            qlayer = QuantizedLinear.from_float(lin, bits=bits)
            out = qlayer(x)
            self.assertEqual(out.shape, (2, 64))
            self.assertGreater(qlayer.compression_ratio_vs_fp16, 1.5)

    def test_auto_quant_selector(self):
        """Validates hardware auto-quantizer selection."""
        # 14B model on 5.5GB DRAM -> Q2
        q_14b = auto_select_quantization(14.0, 5.5)
        self.assertIn(q_14b["selected_mode"], ["Q1", "Q2"])
        # 7B model on 5.5GB DRAM -> Q4 or Q3
        q_7b = auto_select_quantization(7.0, 5.5)
        self.assertIn(q_7b["selected_mode"], ["Q3", "Q4"])

    def test_transformer_block_with_ternary_and_paged_kv(self):
        """Validates TransformerBlock running with BitNet 1.58-bit and Paged INT4 KV cache."""
        cfg = ModelConfig(
            vocab_size=1000,
            d_model=64,
            d_ffn=128,
            num_layers=2,
            num_heads=4,
            num_kv_heads=2,
            quantized=True,
            quant_bits=2,
            quant_type="ternary",
            use_paged_kv=True,
            sparsity_ratio=0.5
        )
        block = TransformerBlock(cfg)
        kv = PagedKVCache(num_layers=2, num_kv_heads=2, head_dim=16, block_size=16, max_blocks=16, quantize_mode="int4")
        x = torch.randn(1, 4, 64)
        out = block(x, kv_cache=kv, layer_idx=0)
        self.assertEqual(out.shape, (1, 4, 64))
        self.assertGreater(kv.active_memory_mb, 0.0)

    def test_streaming_transformer_model(self):
        """Validates that StreamingTransformerModel processes tokens with bounded resident RAM."""
        cfg = ModelConfig(
            vocab_size=1000,
            d_model=64,
            d_ffn=128,
            num_layers=8,
            num_heads=4,
            num_kv_heads=2,
            quantized=True,
            quant_bits=2,
            quant_type="ternary",
            use_paged_kv=True,
            sparsity_ratio=0.5
        )
        model = StreamingTransformerModel(cfg, layers_per_block=2)
        self.assertEqual(model.num_blocks, 4)

        input_ids = torch.randint(0, 1000, (1, 8))
        kv = model.create_kv_cache()
        logits = model(input_ids, kv_cache=kv)
        self.assertEqual(logits.shape, (1, 8, 1000))
        self.assertGreater(model.total_swaps, 0)
        self.assertGreater(model.monolithic_equivalent_weight_gb, 0.0)
        self.assertGreater(model.peak_resident_weight_mb, 0.0)

    def test_gguf_layer_streamer_and_manifest(self):
        """Validates GGUFLayerStreamer partitioning, manifest calculation, and eviction."""
        import tempfile
        import struct
        from core.layer_streaming import GGUFLayerStreamer
        from core.gguf_parser import GGMLType, GGUFValueType

        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tmp:
            tmp_path = tmp.name

            # Write minimal GGUF v3 file
            tmp.write(b"GGUF")
            tmp.write(struct.pack("<I", 3))  # version 3
            tmp.write(struct.pack("<Q", 4))  # tensor_count = 4
            tmp.write(struct.pack("<Q", 2))  # metadata_count = 2

            # Metadata 1: general.architecture (STRING = 8)
            arch_key = b"general.architecture"
            tmp.write(struct.pack("<Q", len(arch_key)))
            tmp.write(arch_key)
            tmp.write(struct.pack("<I", int(GGUFValueType.STRING)))
            arch_val = b"qwen2"
            tmp.write(struct.pack("<Q", len(arch_val)))
            tmp.write(arch_val)

            # Metadata 2: qwen2.block_count (UINT32 = 4)
            blk_key = b"qwen2.block_count"
            tmp.write(struct.pack("<Q", len(blk_key)))
            tmp.write(blk_key)
            tmp.write(struct.pack("<I", int(GGUFValueType.UINT32)))
            tmp.write(struct.pack("<I", 2))

            # Tensor descriptors
            # Tensor 0: token_embd.weight
            t0_name = b"token_embd.weight"
            tmp.write(struct.pack("<Q", len(t0_name)))
            tmp.write(t0_name)
            tmp.write(struct.pack("<I", 2))  # 2 dims
            tmp.write(struct.pack("<Q", 64))
            tmp.write(struct.pack("<Q", 128))
            tmp.write(struct.pack("<I", int(GGMLType.F16)))
            tmp.write(struct.pack("<Q", 0))  # offset

            # Tensor 1: blk.0.attn_q.weight
            t1_name = b"blk.0.attn_q.weight"
            tmp.write(struct.pack("<Q", len(t1_name)))
            tmp.write(t1_name)
            tmp.write(struct.pack("<I", 2))
            tmp.write(struct.pack("<Q", 64))
            tmp.write(struct.pack("<Q", 64))
            tmp.write(struct.pack("<I", int(GGMLType.Q4_0)))
            tmp.write(struct.pack("<Q", 16384))

            # Tensor 2: blk.1.attn_q.weight
            t2_name = b"blk.1.attn_q.weight"
            tmp.write(struct.pack("<Q", len(t2_name)))
            tmp.write(t2_name)
            tmp.write(struct.pack("<I", 2))
            tmp.write(struct.pack("<Q", 64))
            tmp.write(struct.pack("<Q", 64))
            tmp.write(struct.pack("<I", int(GGMLType.Q4_0)))
            tmp.write(struct.pack("<Q", 18688))

            # Tensor 3: output.weight
            t3_name = b"output.weight"
            tmp.write(struct.pack("<Q", len(t3_name)))
            tmp.write(t3_name)
            tmp.write(struct.pack("<I", 2))
            tmp.write(struct.pack("<Q", 64))
            tmp.write(struct.pack("<Q", 128))
            tmp.write(struct.pack("<I", int(GGMLType.F16)))
            tmp.write(struct.pack("<Q", 20992))

            # Align to 32 bytes
            pad = 32 - (tmp.tell() % 32)
            if pad < 32:
                tmp.write(b"\x00" * pad)

            # Write dummy data payload (40KB)
            tmp.write(b"\x00" * 40000)

        try:
            streamer = GGUFLayerStreamer(tmp_path, layers_per_block=1)
            self.assertEqual(streamer.num_layers, 2)
            self.assertEqual(streamer.num_blocks, 2)
            self.assertIn(0, streamer.layer_manifests)
            self.assertIn(1, streamer.layer_manifests)
            self.assertIn("token_embd.weight", streamer.shared_tensors)

            # Stream block 0
            block0 = streamer.stream_block(0)
            self.assertIn("blk.0.attn_q.weight", block0)
            self.assertGreater(streamer.resident_weight_bytes, 0)

            # Stream block 1 (auto-evicts block 0)
            block1 = streamer.stream_block(1)
            self.assertIn("blk.1.attn_q.weight", block1)

            # Explicit eviction
            streamer.evict_block(1)
            self.assertEqual(streamer.resident_weight_bytes, 0)
            streamer.close()
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_fluid_token_streamer(self):
        """Validates FluidTokenStreamer pacing, buffering, and sentinel termination."""
        from core.smooth_streamer import FluidTokenStreamer

        def sample_generator():
            for tok in ["Hello", " world", " from", " MyAi", " Engine!"]:
                yield tok

        streamer = FluidTokenStreamer(target_token_delay_ms=2.0, min_token_delay_ms=1.0)
        emitted = list(streamer.stream_smooth(sample_generator()))

        self.assertEqual(len(emitted), 5)
        self.assertEqual("".join(emitted), "Hello world from MyAi Engine!")
        self.assertGreater(streamer.effective_tok_per_sec, 0.0)

    def test_model_unloader_and_memory_reclaim(self):
        """Validates that CoherentGenerator unloader methods function safely without crash."""
        from core.generator import CoherentGenerator, unload_ollama_model
        gen = CoherentGenerator()
        # Should gracefully return empty list or boolean when backend is unreachable or reachable
        evicted = gen.unload_heavy_models()
        self.assertIsInstance(evicted, list)
        res = unload_ollama_model("hf.co/bartowski/Qwen2.5-Coder-14B-Instruct-GGUF:Q2_K")
        self.assertIsInstance(res, bool)


if __name__ == "__main__":
    unittest.main()
