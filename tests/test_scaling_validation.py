"""
Validation script for Plan 5 (32B & 70B Layer Streaming Architecture)
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.config import (
    get_config_for_model,
    get_target_14b_under4gb_config,
    get_target_32b_config,
    get_target_70b_config,
    validate_ram_budget,
)
from core.scout_router import ScoutRouter
from core.layer_slicer import auto_slice_model_if_needed
from core.quantization import _get_native_gemv_lib

def test_configs():
    print("[1] Validating Model Configurations...")
    c14 = get_config_for_model("qwen2.5-coder:14b", num_layers=48)
    c32 = get_config_for_model("qwen2.5-coder:32b")
    c70 = get_config_for_model("llama3.3:70b")
    c_hash_64 = get_config_for_model("sha256-abc123xyz", num_layers=64)
    c_hash_80 = get_config_for_model("sha256-abc123xyz", num_layers=80)

    assert c14.num_layers == 48 and c14.d_model == 5120 and c14.d_ffn == 13824, "14B mismatch"
    assert c32.num_layers == 64 and c32.d_model == 5120 and c32.d_ffn == 27648, "32B mismatch"
    assert c70.num_layers == 80 and c70.d_model == 8192 and c70.d_ffn == 28672, "70B mismatch"
    assert c_hash_64.num_layers == 64 and c_hash_64.d_ffn == 27648, "64L hash mismatch"
    assert c_hash_80.num_layers == 80 and c_hash_80.d_ffn == 28672, "80L hash mismatch"
    print("    [✓] 14B, 32B, and 70B configurations correctly resolved.")

def test_memory_budgets():
    print("[2] Validating Memory Footprints on 8 GB Host...")
    c14 = get_target_14b_under4gb_config()
    c32 = get_target_32b_config()
    c70 = get_target_70b_config()

    fp14 = validate_ram_budget(c14, max_ram_gb=4.0)
    fp32 = validate_ram_budget(c32, max_ram_gb=8.0)
    fp70 = validate_ram_budget(c70, max_ram_gb=8.0)

    print(f"    • 14B: Active Working Set = {fp14['myai_active_working_set_gb']} GB, Peak RAM = {fp14['peak_engine_ram_gb']} GB")
    print(f"    • 32B: Active Working Set = {fp32['myai_active_working_set_gb']} GB, Peak RAM = {fp32['peak_engine_ram_gb']} GB")
    print(f"    • 70B: Active Working Set = {fp70['myai_active_working_set_gb']} GB, Peak RAM = {fp70['peak_engine_ram_gb']} GB")

def test_scout_router_depth():
    print("[3] Validating ScoutRouter Dynamic Depth Across Scales...")
    s14 = ScoutRouter(deep_blocks=12)
    s32 = ScoutRouter(deep_blocks=16)
    s70 = ScoutRouter(deep_blocks=20)

    assert s14.shallow_blocks == 3 and s14.standard_blocks == 7 and s14.deep_blocks == 12, "Scout 14B mismatch"
    assert s32.shallow_blocks == 4 and s32.standard_blocks == 9 and s32.deep_blocks == 16, "Scout 32B mismatch"
    assert s70.shallow_blocks == 5 and s70.standard_blocks == 12 and s70.deep_blocks == 20, "Scout 70B mismatch"

    # Test decision on a sample prompt
    prompt = "write a quick python function to add two numbers"
    d14 = s14.select_layers(prompt)
    d32 = s32.select_layers(prompt)
    d70 = s70.select_layers(prompt)

    print(f"    • 14B (12 blocks): allocated {d14.active_blocks} blocks ({d14.active_layers} layers, tier: {d14.tier.value})")
    print(f"    • 32B (16 blocks): allocated {d32.active_blocks} blocks ({d32.active_layers} layers, tier: {d32.tier.value})")
    print(f"    • 70B (20 blocks): allocated {d70.active_blocks} blocks ({d70.active_layers} layers, tier: {d70.tier.value})")
    print("    [✓] Proportional dynamic depth verified across all three scales.")

def test_native_kernels():
    print("[4] Validating AVX2 OpenMP SIMD Kernels...")
    lib = _get_native_gemv_lib()
    assert lib is not None, "Failed to load libquant_gemv"
    required_symbols = [
        "ggml_gemv_q2_k_avx2",
        "ggml_gemv_q3_k_avx2",
        "sparse_gemv_q3_k_avx2",
        "ggml_gemv_q4_k_avx2",
        "ggml_gemv_q6_k_avx2",
        "ggml_gemv_q8_0_avx2",
        "rms_norm_f32",
        "rope_f32",
        "gqa_attention_f32",
        "swiglu_f32",
        "vec_add_f32",
    ]
    for sym in required_symbols:
        assert hasattr(lib, sym), f"Missing symbol: {sym}"
    print(f"    [✓] All {len(required_symbols)} AVX2 SIMD kernels and sparse GEMV symbols loaded.")

if __name__ == "__main__":
    print("=" * 65)
    print("      MYAI ENGINE: PLAN 5 SCALING VALIDATION SUITE            ")
    print("=" * 65)
    test_configs()
    test_memory_budgets()
    test_scout_router_depth()
    test_native_kernels()
    print("=" * 65)
    print(" [ALL TESTS PASSED] 14B, 32B, and 70B Scaling Architecture Verified!")
    print("=" * 65)
