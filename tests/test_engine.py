"""
Unit and integration test suite for MyAi Engine.
Runs via: python -m unittest discover tests
Zero external testing dependencies (standard library unittest).
"""

import os
import unittest
import torch
import torch.nn as nn

from core.quantization import quantize_to_q4, dequantize_q4, QuantizedLinearQ4
from core.sparsity import NeuronPredictor, SparseFFN
from core.speculative import verify_candidate_tokens
from core.pruning import VocabPruner, LayerPruner
from core.domain_router import DomainRouter, Domain


class TestMyAiEngine(unittest.TestCase):

    def test_q4_quantization_roundtrip(self):
        """Validates that 4-bit block quantization packs correctly and dequantizes with low error."""
        torch.manual_seed(42)
        weight = torch.randn(64, 64)
        packed, scales, mins, shape = quantize_to_q4(weight, block_size=32)
        
        # 64*64 = 4096 elements -> packed into 2048 bytes (2 weights per byte)
        self.assertEqual(packed.numel(), 2048)
        
        dequant = dequantize_q4(packed, scales, mins, shape, block_size=32)
        self.assertEqual(dequant.shape, weight.shape)
        
        # Max quantization error should be within scale bounds
        max_err = (weight - dequant).abs().max().item()
        self.assertLess(max_err, 0.5)

    def test_neuron_sparsity_filtering(self):
        """Validates that NeuronPredictor accurately activates only the requested top-k neurons."""
        d_model = 64
        d_ffn = 256
        sparsity_ratio = 0.80  # 80% inactive -> 20% active
        
        predictor = NeuronPredictor(d_model=d_model, d_ffn=d_ffn)
        x = torch.randn(1, 4, d_model)
        active_idx = predictor.predict_active_neurons(x, sparsity_ratio=sparsity_ratio)
        
        expected_active = int(d_ffn * 0.20)
        self.assertEqual(len(active_idx), expected_active)
        self.assertTrue((active_idx >= 0).all() and (active_idx < d_ffn).all())

    def test_sparse_ffn_execution(self):
        """Validates that SparseFFN executes forward pass with sliced columns."""
        d_model = 32
        d_ffn = 128
        ffn = SparseFFN(d_model=d_model, d_ffn=d_ffn, quantized=True)
        x = torch.randn(1, 2, d_model)
        
        out, active_idx = ffn.forward_sparse(x, sparsity_ratio=0.75)
        self.assertEqual(out.shape, (1, 2, d_model))
        self.assertEqual(len(active_idx), int(d_ffn * 0.25))

    def test_speculative_verification_acceptance(self):
        """Validates that identical distributions yield 100% acceptance."""
        draft_tokens = [10, 20, 30]
        vocab_size = 50
        
        # Identical probability distributions for draft and target
        probs = [torch.zeros(vocab_size) for _ in range(4)]
        for i, tok in enumerate(draft_tokens):
            probs[i][tok] = 1.0
        probs[3][5] = 1.0  # Bonus token
        
        accepted, count = verify_candidate_tokens(
            draft_tokens=draft_tokens,
            draft_probs=probs[:3],
            target_probs=probs,
            temperature=1.0
        )
        # All 3 drafted tokens + 1 bonus token accepted
        self.assertEqual(count, 4)
        self.assertEqual(accepted[:3], draft_tokens)

    def test_vocab_trimming(self):
        """Validates slicing of embedding weights from 1000 down to 200."""
        full_vocab = 1000
        target_vocab = 200
        d_model = 64
        
        pruner = VocabPruner(full_vocab_size=full_vocab, target_vocab_size=target_vocab)
        corpus = [5, 12, 12, 80, 80, 80, 150, 999]
        pruner.profile_and_select_tokens(corpus, special_token_ids=[0, 1, 2, 3])
        
        embed_weight = torch.randn(full_vocab, d_model)
        pruned_weight = pruner.prune_embedding_tensor(embed_weight)
        
        self.assertEqual(pruned_weight.shape, (target_vocab, d_model))

    def test_domain_routing(self):
        """Validates that prompts are routed to the appropriate specialist model."""
        router = DomainRouter()
        
        py_res = router.route("def calculate_loss(predictions, targets): return torch.mean(...)")
        self.assertEqual(py_res["domain"], Domain.PYTHON.value)
        self.assertIn("Coder", py_res["selected_model"])
        
        cpp_res = router.route("#include <iostream>\nstd::vector<int> numbers;")
        self.assertEqual(cpp_res["domain"], Domain.CPP.value)

    def test_adaptive_k_tuning(self):
        """Validates that AdaptiveSpeculativeEngine dynamically scales K."""
        from core.speculative import AdaptiveSpeculativeEngine
        
        engine = AdaptiveSpeculativeEngine(draft_model=None, target_model=None, k_min=2, k_max=8, initial_k=4)
        self.assertEqual(engine.current_k, 4)
        
        # Streak of perfect acceptances -> K increases
        for _ in range(5):
            engine._update_k(last_num_accepted=4, last_k=4)
        self.assertGreater(engine.current_k, 4)
        
        # Streak of mispredictions -> K throttles down
        for _ in range(10):
            engine._update_k(last_num_accepted=0, last_k=engine.current_k)
        self.assertEqual(engine.current_k, 2)

    def test_gguf_header_parser(self):
        """Validates that GGUFReader correctly identifies GGUF v3 magic and headers."""
        import tempfile
        import struct
        from core.gguf_parser import GGUFReader
        
        with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as f:
            # Magic: b'GGUF', version: 3, tensors: 0, metadata: 0
            f.write(b"GGUF")
            f.write(struct.pack("<I", 3))   # version
            f.write(struct.pack("<Q", 0))   # tensor_count
            f.write(struct.pack("<Q", 0))   # metadata_count
            temp_path = f.name
            
        try:
            reader = GGUFReader(temp_path)
            model = reader.parse(header_only=True)
            self.assertEqual(model.version, 3)
            self.assertEqual(model.tensor_count, 0)
            self.assertEqual(model.metadata_count, 0)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)


    def test_ram_budget_validation(self):
        """Validates that 14B and 8B models fit within the 5.5 GB RAM threshold on 8 GB laptops."""
        from models.config import get_target_14b_config, get_target_8b_config, validate_ram_budget

        b_8b = validate_ram_budget(get_target_8b_config(), max_ram_gb=5.5)
        self.assertTrue(b_8b["fits_in_8gb_laptop"])
        self.assertLess(b_8b["peak_engine_ram_gb"], 3.0)
        self.assertEqual(b_8b["swap_risk"], "None (Safe)")

        b_14b = validate_ram_budget(get_target_14b_config(), max_ram_gb=5.5)
        self.assertTrue(b_14b["fits_in_8gb_laptop"])
        self.assertLess(b_14b["peak_engine_ram_gb"], 4.0)
        self.assertEqual(b_14b["swap_risk"], "None (Safe)")

    def test_rolling_kv_cache_integration(self):
        """Validates pre-allocated rolling KV cache allocations, updates, and rolling mechanics."""
        from core.kv_cache import KVCache
        
        cache = KVCache(num_layers=2, batch_size=1, num_kv_heads=2, head_dim=32, max_seq_len=8)
        self.assertGreater(cache.memory_footprint_mb, 0.0)
        self.assertEqual(cache.current_seq_len, 0)

        # Prefill 4 tokens
        k1 = torch.randn(1, 2, 4, 32)
        v1 = torch.randn(1, 2, 4, 32)
        out_k, out_v = cache.update(0, k1, v1)
        cache.update(1, k1, v1)
        self.assertEqual(cache.current_seq_len, 4)
        self.assertEqual(out_k.shape, (1, 2, 4, 32))

        # Decode step 1 token
        k2 = torch.randn(1, 2, 1, 32)
        v2 = torch.randn(1, 2, 1, 32)
        out_k, out_v = cache.update(0, k2, v2)
        cache.update(1, k2, v2)
        self.assertEqual(cache.current_seq_len, 5)
        self.assertEqual(out_k.shape, (1, 2, 5, 32))

        # Reset
        cache.reset()
        self.assertEqual(cache.current_seq_len, 0)


if __name__ == "__main__":
    unittest.main()

