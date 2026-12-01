"""
Unit tests for Single-File Unified Model Architecture (.myai format)
Tests:
  - UnifiedModelWriter builds valid single .myai binary file
  - Magic header and version parsing
  - Embedded Compact Vocabulary (Method A ribbon + Method C uint24 offsets) verification
  - Zero-copy mmap tensor data slicing
  - No multi-file layer blocks needed
"""

import os
import unittest
import tempfile
import torch

from core.compact_vocab import CompactVocabulary
from core.unified_model import (
    UnifiedModelWriter,
    UnifiedModel,
    MYAI_MAGIC,
    MYAI_VERSION,
    FLAG_BITNET_158,
    FLAG_COMPACT_VOCAB,
)


class TestUnifiedModel(unittest.TestCase):

    def setUp(self):
        # Create synthetic Compact Vocabulary
        vocab_map = {
            0: "<pad>".encode("utf-8"),
            1: "<bos>".encode("utf-8"),
            2: "<eos>".encode("utf-8"),
            3: "def ".encode("utf-8"),
            4: "quicksort(".encode("utf-8"),
        }
        self.compact_vocab = CompactVocabulary.build_from_dict(vocab_map, vocab_size=5)

        self.hyperparams = {
            "arch": "qwen2",
            "num_layers": 4,
            "hidden_dim": 64,
            "num_heads": 4,
            "num_kv_heads": 2,
            "intermediate_dim": 128,
            "vocab_size": 5,
        }

    def test_single_file_build_and_read(self):
        """Verify building and reading a single unified .myai model file."""
        with tempfile.NamedTemporaryFile(suffix=".myai", delete=False) as tmp:
            tmp_model_path = tmp.name

        try:
            writer = UnifiedModelWriter(
                output_path=tmp_model_path,
                hyperparams=self.hyperparams,
                compact_vocab=self.compact_vocab,
                use_bitnet=True,
            )

            # Generate synthetic tensors for 4 layers
            def dummy_tensor_stream():
                for l in range(4):
                    # Attention Q weight
                    q_data = os.urandom(64 * 64 * 2)  # dummy raw bytes
                    yield (f"blk.{l}.attn_q.weight", [64, 64], 1, q_data)
                    # FFN Gate weight
                    gate_data = os.urandom(128 * 64 * 2)
                    yield (f"blk.{l}.ffn_gate.weight", [128, 64], 1, gate_data)
                # Output norm
                yield ("output_norm.weight", [64], 0, os.urandom(64 * 4))

            final_size = writer.write_model(dummy_tensor_stream())
            self.assertTrue(os.path.exists(tmp_model_path))
            self.assertEqual(final_size, os.path.getsize(tmp_model_path))

            # Read back using UnifiedModel (Zero-copy mmap)
            model = UnifiedModel(tmp_model_path)

            # 1. Header checks
            self.assertEqual(model.version, MYAI_VERSION)
            self.assertTrue(model.is_bitnet)
            self.assertTrue(model.has_compact_vocab)
            self.assertEqual(model.num_layers, 4)
            self.assertEqual(model.hidden_dim, 64)

            # 2. Embedded Compact Vocab checks
            self.assertEqual(len(model.compact_vocab), 5)
            self.assertEqual(model.compact_vocab.decode_token(3), "def ")
            self.assertEqual(model.compact_vocab.decode_token(4), "quicksort(")

            # 3. Tensor index and slicing checks
            self.assertIn("blk.0.attn_q.weight", model.tensors)
            self.assertIn("blk.3.ffn_gate.weight", model.tensors)
            self.assertIn("output_norm.weight", model.tensors)

            # Verify zero-copy slice retrieval
            q_slice = model.get_tensor_data_slice("blk.0.attn_q.weight")
            self.assertEqual(len(q_slice), 64 * 64 * 2)

            layer0_tensors = model.get_layer_tensor_names(0)
            self.assertEqual(len(layer0_tensors), 2)

            model.close()

        finally:
            if os.path.exists(tmp_model_path):
                os.remove(tmp_model_path)


if __name__ == "__main__":
    unittest.main()
