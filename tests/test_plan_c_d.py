"""
Unit Test Suite for Plan C & Plan D:
Plan C: Dedicated Lightweight C++ Runtime with 1.5 GB Virtual Memory Window
Plan D: Speculative Ring-Buffer Sliced Pipeline (0.5B Draft + 14B Sliced Sweep)
"""
import os
import sys
import json
import time
import shutil
import tempfile
import unittest
import subprocess
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.native_runner import get_native_runner_binary_path, run_native_cpp_streaming
from core.speculative import (
    SpeculativeSlicedEngine,
    verify_candidate_tokens,
    sample_from_distribution
)
from core.layer_streaming import GGUFLayerStreamer


class TestPlanCD(unittest.TestCase):
    def test_plan_c_binary_resolution(self):
        """Verifies that the compiled myai-runner native executable is located."""
        bin_path = get_native_runner_binary_path()
        self.assertIsNotNone(bin_path, "Native runner binary (myai-runner.exe) not found!")
        self.assertTrue(os.path.isfile(bin_path), f"File does not exist: {bin_path}")
        print(f"[✓] Plan C: Native runner binary found at: {bin_path}")

    def test_plan_c_cli_help(self):
        """Verifies that myai-runner.exe executes with return code 0 on --help."""
        bin_path = get_native_runner_binary_path()
        self.assertIsNotNone(bin_path)

        res = subprocess.run([bin_path, "--help"], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, f"myai-runner --help failed: {res.stderr}")
        self.assertIn("--layers", res.stdout)
        self.assertIn("--prompt", res.stdout)
        self.assertIn("--ctx", res.stdout)
        print("[✓] Plan C: Native runner --help executed cleanly with code 0.")

    def test_plan_c_synthetic_manifest_loading(self):
        """Creates a minimal synthetic sliced model structure and tests native runner execution."""
        bin_path = get_native_runner_binary_path()
        self.assertIsNotNone(bin_path)

        temp_dir = tempfile.mkdtemp(prefix="myai_synthetic_")
        try:
            d_model = 64
            vocab_size = 128
            d_ffn = 128
            head_dim = 16
            n_heads = 4
            n_kv_heads = 2

            # 1. Create shared.bin with zero weights
            shared_bytes = (vocab_size * d_model * 4) + (d_model * 4) + 1024
            shared_path = os.path.join(temp_dir, "shared.bin")
            with open(shared_path, "wb") as f:
                f.write(b"\x00" * shared_bytes)

            # 2. Create block_00.bin with zero weights
            block_bytes = 1024 * 1024  # 1 MB
            block_path = os.path.join(temp_dir, "block_00.bin")
            with open(block_path, "wb") as f:
                f.write(b"\x00" * block_bytes)

            # 3. Create manifest.json
            manifest_data = {
                "source_model": "synthetic_model",
                "architecture": "qwen2",
                "num_layers": 1,
                "layers_per_block": 1,
                "num_blocks": 1,
                "shared": {
                    "file": "shared.bin",
                    "size_bytes": shared_bytes,
                    "tensors": {
                        "token_embd.weight": {"offset": 0, "size": vocab_size * d_model * 4, "dtype": 0, "shape": [vocab_size, d_model]},
                        "output_norm.weight": {"offset": vocab_size * d_model * 4, "size": d_model * 4, "dtype": 0, "shape": [d_model]},
                        "output.weight": {"offset": 0, "size": vocab_size * d_model * 4, "dtype": 0, "shape": [vocab_size, d_model]}
                    }
                },
                "blocks": {
                    "0": {
                        "block_id": 0,
                        "file": "block_00.bin",
                        "layers": [0],
                        "size_bytes": block_bytes,
                        "tensors": {
                            "blk.0.attn_norm.weight": {"offset": 0, "size": d_model * 4, "dtype": 0, "shape": [d_model]},
                            "blk.0.attn_q.weight": {"offset": 1024, "size": n_heads * head_dim * d_model * 4, "dtype": 0, "shape": [n_heads * head_dim, d_model]},
                            "blk.0.attn_k.weight": {"offset": 2048, "size": n_kv_heads * head_dim * d_model * 4, "dtype": 0, "shape": [n_kv_heads * head_dim, d_model]},
                            "blk.0.attn_v.weight": {"offset": 4096, "size": n_kv_heads * head_dim * d_model * 4, "dtype": 0, "shape": [n_kv_heads * head_dim, d_model]},
                            "blk.0.attn_output.weight": {"offset": 8192, "size": d_model * n_heads * head_dim * 4, "dtype": 0, "shape": [d_model, n_heads * head_dim]},
                            "blk.0.ffn_norm.weight": {"offset": 12288, "size": d_model * 4, "dtype": 0, "shape": [d_model]},
                            "blk.0.ffn_gate.weight": {"offset": 16384, "size": d_ffn * d_model * 4, "dtype": 0, "shape": [d_ffn, d_model]},
                            "blk.0.ffn_up.weight": {"offset": 24576, "size": d_ffn * d_model * 4, "dtype": 0, "shape": [d_ffn, d_model]},
                            "blk.0.ffn_down.weight": {"offset": 32768, "size": d_model * d_ffn * 4, "dtype": 0, "shape": [d_model, d_ffn]}
                        }
                    }
                }
            }

            with open(os.path.join(temp_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(manifest_data, f, indent=2)

            # Test execution for 2 tokens
            cmd = [bin_path, "--layers", temp_dir, "--prompt", "Hello", "--max-tokens", "2", "--ctx", "64", "--threads", "2"]
            res = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"Native runner failed with synthetic manifest:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
            self.assertIn("NATIVE C++ RUNNER (< 1.5 GB PHYSICAL RAM)", res.stdout)
            self.assertIn("Streaming Output >", res.stdout)
            print("[✓] Plan C: Native C++ runner executed successfully on synthetic sliced weights!")
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_plan_d_rejection_sampling_all_accepted(self):
        """Verifies Leviathan rejection sampling accepts all K tokens and samples bonus token on 100% agreement."""
        vocab_size = 100
        draft_tokens = [10, 20, 30, 40]
        draft_probs = []
        target_probs = []

        for tid in draft_tokens:
            p = torch.zeros(vocab_size)
            p[tid] = 1.0
            draft_probs.append(p)
            target_probs.append(p.clone())

        # Target bonus token distribution
        p_bonus = torch.zeros(vocab_size)
        p_bonus[50] = 1.0
        target_probs.append(p_bonus)

        accepted, num_acc = verify_candidate_tokens(draft_tokens, draft_probs, target_probs, temperature=0.0)
        self.assertEqual(num_acc, 5, "Expected 4 draft tokens + 1 bonus token accepted")
        self.assertEqual(accepted, [10, 20, 30, 40, 50])
        print(f"[✓] Plan D: All K=4 draft tokens + 1 bonus token accepted correctly: {accepted}")

    def test_plan_d_rejection_sampling_with_rejection(self):
        """Verifies Leviathan rejection sampling rejects mismatch and corrects it."""
        vocab_size = 100
        draft_tokens = [10, 20, 30, 40]
        draft_probs = []
        target_probs = []

        # Token 0: match (10)
        p0 = torch.zeros(vocab_size); p0[10] = 1.0
        draft_probs.append(p0); target_probs.append(p0.clone())

        # Token 1: draft proposed 20, but target wants 99
        p1_draft = torch.zeros(vocab_size); p1_draft[20] = 1.0
        p1_target = torch.zeros(vocab_size); p1_target[99] = 1.0
        draft_probs.append(p1_draft); target_probs.append(p1_target)

        # Tokens 2 and 3
        p_other = torch.zeros(vocab_size); p_other[30] = 1.0
        draft_probs.append(p_other); target_probs.append(p_other.clone())
        draft_probs.append(p_other); target_probs.append(p_other.clone())

        accepted, num_acc = verify_candidate_tokens(draft_tokens, draft_probs, target_probs, temperature=0.0)
        self.assertEqual(num_acc, 2, "Expected token 0 accepted and token 1 corrected to 99")
        self.assertEqual(accepted[0], 10)
        self.assertEqual(accepted[1], 99)
        print(f"[✓] Plan D: Rejection sampling correctly accepted [10] and resampled token 1 to [99]: {accepted}")

    def test_plan_d_speculative_sliced_engine_telemetry(self):
        """Verifies SpeculativeSlicedEngine telemetry properties and savings computations."""
        engine = SpeculativeSlicedEngine(
            draft_len_k=4,
            temperature=0.7,
            vocab_size=1000
        )
        engine.total_drafted = 20
        engine.total_accepted = 16
        engine.target_stream_passes = 5

        self.assertAlmostEqual(engine.acceptance_rate, 0.80, places=2)
        self.assertGreater(engine.bandwidth_savings_pct, 60.0)
        self.assertGreaterEqual(engine.estimated_speedup, 3.0)
        self.assertGreater(engine.dram_saved_gb, 40.0)
        print(f"[✓] Plan D: Telemetry metrics verified: {engine.acceptance_rate*100:.1f}% acceptance, {engine.estimated_speedup:.2f}x speedup, {engine.dram_saved_gb:.1f} GB saved")

    def test_run_14b_cli_help(self):
        """Verifies that run_14b.py registers --native and --speculative-streaming."""
        res = subprocess.run([sys.executable, "run_14b.py", "--help"], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0)
        self.assertIn("--native", res.stdout)
        self.assertIn("--speculative-streaming", res.stdout)
        print("[✓] CLI routes --native and --speculative-streaming registered in run_14b.py.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
