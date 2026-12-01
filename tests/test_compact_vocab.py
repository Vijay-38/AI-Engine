"""
Unit tests for Compact Vocabulary Architecture (Method A + Method C Hybrid).
Tests:
  - uint24 packing and unpacking (0 to 16,777,215)
  - Token sequence packing (62.5% context memory reduction)
  - Lossless UTF-8 ribbon encoding and O(1) decoding
  - Binary file persistence (save_binary / load_binary)
  - Full scale validation on real model_vocabulary.json (152,064 tokens, < 2.0 MB footprint)
  - ByteTokenizer integration and parity
"""

import os
import unittest
import tempfile
from core.compact_vocab import (
    pack_uint24,
    unpack_uint24,
    pack_token_sequence,
    unpack_token_sequence,
    CompactVocabulary,
    get_or_create_compact_vocab,
)
from core.tokenizer import ByteTokenizer


class TestCompactVocabulary(unittest.TestCase):

    def test_uint24_pack_unpack(self):
        """Verify exact uint24 roundtrip across boundary values."""
        test_values = [0, 1, 127, 255, 256, 1024, 65535, 65536, 152064, 1000000, 16777215]
        for val in test_values:
            packed = pack_uint24(val)
            self.assertEqual(len(packed), 3, f"Packed uint24 must be exactly 3 bytes for {val}")
            unpacked = unpack_uint24(packed, 0)
            self.assertEqual(val, unpacked, f"Mismatch for value {val}")

        # Out-of-bounds checks
        with self.assertRaises(ValueError):
            pack_uint24(-1)
        with self.assertRaises(ValueError):
            pack_uint24(16777216)  # 2^24 exceeds uint24

    def test_token_sequence_packing(self):
        """Verify token sequence uint24 compression (Method C)."""
        original_tokens = [15, 256, 152063, 0, 9999, 42, 88888]
        packed = pack_token_sequence(original_tokens)
        
        # 3 bytes per token vs 8 bytes int64
        expected_packed_len = len(original_tokens) * 3
        int64_len = len(original_tokens) * 8
        self.assertEqual(len(packed), expected_packed_len)
        
        saved_bytes = int64_len - expected_packed_len
        saved_pct = (saved_bytes / int64_len) * 100.0
        self.assertAlmostEqual(saved_pct, 62.5, places=1)

        # Unpack and verify 100% lossless match
        unpacked = unpack_token_sequence(packed)
        self.assertEqual(original_tokens, unpacked)

    def test_compact_vocab_synthetic(self):
        """Verify synthetic CompactVocabulary construction and decoding (Method A + C)."""
        vocab_map = {
            0: b"<pad>",
            1: b"<bos>",
            2: b"<eos>",
            3: "def ".encode("utf-8"),
            4: "quicksort(".encode("utf-8"),
            5: "αβγδ".encode("utf-8"),       # Multi-byte UTF-8
            6: "🚀✨".encode("utf-8"),         # 4-byte emoji
            7: b"\n    return ",
        }
        
        cv = CompactVocabulary.build_from_dict(vocab_map, vocab_size=8)
        self.assertEqual(len(cv), 8)
        self.assertEqual(cv.vocab_size, 8)

        # Verify O(1) single-token retrieval
        self.assertEqual(cv.decode_token(0), "<pad>")
        self.assertEqual(cv.decode_token(3), "def ")
        self.assertEqual(cv.decode_token(4), "quicksort(")
        self.assertEqual(cv.decode_token(5), "αβγδ")
        self.assertEqual(cv.decode_token(6), "🚀✨")
        self.assertEqual(cv.decode_token(7), "\n    return ")

        # Verify sequence decoding
        seq = [3, 4, 7]
        expected_text = "def quicksort(\n    return "
        self.assertEqual(cv.decode(seq), expected_text)

        # Verify packed sequence decoding directly
        packed_seq = pack_token_sequence(seq)
        self.assertEqual(cv.decode_packed(packed_seq), expected_text)

    def test_binary_save_load(self):
        """Verify persistence: save_binary and load_binary produce bit-identical results."""
        vocab_map = {
            0: "Hello".encode("utf-8"),
            1: " ".encode("utf-8"),
            2: "World!".encode("utf-8"),
        }
        cv_orig = CompactVocabulary.build_from_dict(vocab_map, vocab_size=3)

        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            cv_orig.save_binary(tmp_path)
            self.assertTrue(os.path.exists(tmp_path))
            file_size = os.path.getsize(tmp_path)

            # Header (12B) + offsets (4 * 3 = 12B) + ribbon (5 + 1 + 6 = 12B) = 36B
            self.assertEqual(file_size, 12 + 12 + 12)

            cv_loaded = CompactVocabulary.load_binary(tmp_path)
            self.assertEqual(cv_loaded.vocab_size, cv_orig.vocab_size)
            self.assertEqual(cv_loaded.ribbon_bytes, cv_orig.ribbon_bytes)
            self.assertEqual(cv_loaded.offset_bytes, cv_orig.offset_bytes)

            # Check decoded text
            self.assertEqual(cv_loaded.decode([0, 1, 2]), "Hello World!")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_real_model_vocabulary_if_present(self):
        """
        Verify real model_vocabulary.json (~152,064 tokens) if present:
        - Must compile to < 2.0 MB total binary size.
        - Must achieve > 85% memory compression vs standard 15 MB Python heap.
        - Must fit inside CPU L2/L3 cache.
        """
        vocab_json = "model_vocabulary.json"
        if not os.path.exists(vocab_json):
            ws_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            cand = os.path.join(ws_root, vocab_json)
            if os.path.exists(cand):
                vocab_json = cand
            else:
                self.skipTest("model_vocabulary.json not present in workspace")

        cv = CompactVocabulary.build_from_json(vocab_json)
        telemetry = cv.get_memory_footprint()

        # Telemetry assertions
        self.assertGreaterEqual(telemetry["vocab_size"], 150000)
        self.assertLess(telemetry["total_binary_mb"], 2.0, "Total binary footprint must be strictly < 2.0 MB")
        self.assertTrue(telemetry["fits_in_l3_cache_16mb"], "Compact vocab must fit 100% in L3 cache")
        self.assertGreaterEqual(telemetry["compression_vs_heap_15mb_pct"], 85.0)

        # Test sample token decodings
        for tid in [0, 32, 65, 97, 1000, 50000]:
            tok_str = cv.decode_token(tid)
            self.assertIsInstance(tok_str, str)

    def test_byte_tokenizer_integration(self):
        """Verify seamless integration into ByteTokenizer with 100% parity."""
        tok = ByteTokenizer(target_vocab_size=1000)
        test_ids = [65, 66, 67, 256, 257]
        baseline_decode = tok.decode(test_ids)

        # Attach compact vocab
        cv = tok.to_compact_vocab()
        compact_decode = tok.decode(test_ids)

        self.assertEqual(baseline_decode, compact_decode, "Decoding must match 100% with CompactVocabulary")

        # Test pack / unpack on tokenizer
        packed = tok.pack_tokens(test_ids)
        self.assertEqual(len(packed), len(test_ids) * 3)
        unpacked = tok.unpack_tokens(packed)
        self.assertEqual(test_ids, unpacked)


if __name__ == "__main__":
    unittest.main()
