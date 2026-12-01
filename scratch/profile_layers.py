import os
import sys
import time
import torch
import ctypes

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__) + "/.."))
from core.unified_model import UnifiedForwardEngine

engine = UnifiedForwardEngine("model_14b_optimized.myai", max_context=512, threads=8)

# Profile 1 forward step with detailed layer timers
# Embed token 151644
x_buf = torch.zeros(engine.d_model, dtype=torch.float32)
x_norm_buf = torch.zeros(engine.d_model, dtype=torch.float32)
q_buf = torch.zeros(engine.num_heads * engine.head_dim, dtype=torch.float32)
k_buf = torch.zeros(engine.num_kv_heads * engine.head_dim, dtype=torch.float32)
v_buf = torch.zeros(engine.num_kv_heads * engine.head_dim, dtype=torch.float32)
attn_out_buf = torch.zeros(engine.num_heads * engine.head_dim, dtype=torch.float32)
proj_out_buf = torch.zeros(engine.d_model, dtype=torch.float32)
act_buf = torch.zeros(engine.d_ffn, dtype=torch.float32)
ffn_out_buf = torch.zeros(engine.d_model, dtype=torch.float32)
logits_buf = torch.zeros(engine.vocab_size, dtype=torch.float32)

k_cache = torch.zeros(engine.num_layers, 512, engine.num_kv_heads * engine.head_dim, dtype=torch.float32)
v_cache = torch.zeros(engine.num_layers, 512, engine.num_kv_heads * engine.head_dim, dtype=torch.float32)

t_map_total = 0.0
t_qkv_total = 0.0
t_attn_total = 0.0
t_gateup_total = 0.0
t_down_total = 0.0
t_advance_total = 0.0

t_sweep_start = time.perf_counter()
engine.sliding_mgr.prefetch_sweep()
for l in range(engine.num_layers):
    t_a0 = time.perf_counter()
    view_h, lw = engine.sliding_mgr.acquire_layer(l)
    t_a1 = time.perf_counter()
    t_map_total += (t_a1 - t_a0)

    # QKV
    t_q0 = time.perf_counter()
    engine.lib.rms_norm_f32(x_buf.data_ptr(), lw["an_ptr"], x_norm_buf.data_ptr(), engine.d_model, ctypes.c_float(engine.eps))
    engine.lib.ggml_gemv_q2_k_avx2(lw["q_ptr"], x_norm_buf.data_ptr(), q_buf.data_ptr(), engine.d_model, engine.num_heads * engine.head_dim)
    engine.lib.ggml_gemv_q2_k_avx2(lw["k_ptr"], x_norm_buf.data_ptr(), k_buf.data_ptr(), engine.d_model, engine.num_kv_heads * engine.head_dim)
    engine.lib.ggml_gemv_q4_k_avx2(lw["v_ptr"], x_norm_buf.data_ptr(), v_buf.data_ptr(), engine.d_model, engine.num_kv_heads * engine.head_dim)
    t_q1 = time.perf_counter()
    t_qkv_total += (t_q1 - t_q0)

    # Attn & Out proj
    t_att0 = time.perf_counter()
    engine.lib.rope_f32(q_buf.data_ptr(), k_buf.data_ptr(), engine.num_heads, engine.num_kv_heads, engine.head_dim, 0, ctypes.c_float(engine.freq_base))
    k_cache[l, 0].copy_(k_buf)
    v_cache[l, 0].copy_(v_buf)
    engine.lib.flash_attention_cpu_f32(q_buf.data_ptr(), k_cache[l].data_ptr(), v_cache[l].data_ptr(), attn_out_buf.data_ptr(), engine.num_heads, engine.num_kv_heads, engine.head_dim, 1)
    engine.lib.ggml_gemv_q2_k_avx2(lw["ao_ptr"], attn_out_buf.data_ptr(), proj_out_buf.data_ptr(), engine.num_heads * engine.head_dim, engine.d_model)
    x_buf.add_(proj_out_buf)
    t_att1 = time.perf_counter()
    t_attn_total += (t_att1 - t_att0)

    # Fused Gate-Up-SwiGLU
    t_g0 = time.perf_counter()
    engine.lib.rms_norm_f32(x_buf.data_ptr(), lw["fn_ptr"], x_norm_buf.data_ptr(), engine.d_model, ctypes.c_float(engine.eps))
    engine.lib.ggml_fused_gate_up_swiglu_q2_k_avx2(lw["gate_ptr"], lw["up_ptr"], x_norm_buf.data_ptr(), act_buf.data_ptr(), engine.d_model, engine.d_ffn, ctypes.c_float(-3.0))
    t_g1 = time.perf_counter()
    t_gateup_total += (t_g1 - t_g0)

    # Down proj
    t_d0 = time.perf_counter()
    engine.lib.sparse_gemv_q3_k_avx2(lw["down_ptr"], act_buf.data_ptr(), ffn_out_buf.data_ptr(), engine.d_ffn, engine.d_model, ctypes.c_float(1e-4))
    x_buf.add_(ffn_out_buf)
    t_d1 = time.perf_counter()
    t_down_total += (t_d1 - t_d0)

    # Advance
    t_adv0 = time.perf_counter()
    engine.sliding_mgr.advance(l)
    t_adv1 = time.perf_counter()
    t_advance_total += (t_adv1 - t_adv0)

engine.sliding_mgr.end_sweep()
t_sweep_end = time.perf_counter()

# LM Head
t_lm0 = time.perf_counter()
engine.lib.rms_norm_f32(x_buf.data_ptr(), engine.out_norm_ptr, x_norm_buf.data_ptr(), engine.d_model, ctypes.c_float(engine.eps))
engine.lib.ggml_gemv_q6_k_avx2(engine.lm_head_ptr, x_norm_buf.data_ptr(), logits_buf.data_ptr(), engine.d_model, engine.vocab_size)
t_lm1 = time.perf_counter()

print(f"Total Sweep: {t_sweep_end - t_sweep_start:.3f} s")
print(f"  Acquire Layer:    {t_map_total:.3f} s")
print(f"  QKV GEMVs:        {t_qkv_total:.3f} s")
print(f"  Attn + Out Proj:  {t_attn_total:.3f} s")
print(f"  Fused Gate-Up:    {t_gateup_total:.3f} s")
print(f"  Down Proj:        {t_down_total:.3f} s")
print(f"  Advance Layer:    {t_advance_total:.3f} s")
print(f"LM Head (152k):     {t_lm1 - t_lm0:.3f} s")

engine.close()
