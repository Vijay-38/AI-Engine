import os
import sys
import time
import torch
import ctypes

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__) + "/.."))
from core.unified_model import UnifiedForwardEngine

engine = UnifiedForwardEngine("model_14b_optimized.myai", max_context=512, threads=8)

# Initialize buffers exactly as in stream_tokens_text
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

x_ptr = x_buf.data_ptr()
x_norm_ptr = x_norm_buf.data_ptr()
q_ptr = q_buf.data_ptr()
k_ptr = k_buf.data_ptr()
v_ptr = v_buf.data_ptr()
attn_out_ptr = attn_out_buf.data_ptr()
proj_out_ptr = proj_out_buf.data_ptr()
act_ptr = act_buf.data_ptr()
ffn_out_ptr = ffn_out_buf.data_ptr()
logits_ptr = logits_buf.data_ptr()

t_acq = 0.0
t_qkv = 0.0
t_attn = 0.0
t_gateup = 0.0
t_down = 0.0
t_adv = 0.0

t_total_0 = time.perf_counter()
engine.sliding_mgr.prefetch_sweep()
for l in range(engine.num_layers):
    t0 = time.perf_counter()
    view_h, lw = engine.sliding_mgr.acquire_layer(l)
    t1 = time.perf_counter()
    t_acq += (t1 - t0)

    # RMSNorm + QKV
    t0 = time.perf_counter()
    engine.lib.rms_norm_f32(x_ptr, lw["an_ptr"], x_norm_ptr, engine.d_model, ctypes.c_float(engine.eps))
    engine.lib.ggml_gemv_q2_k_avx2(lw["q_ptr"], x_norm_ptr, q_ptr, engine.d_model, engine.num_heads * engine.head_dim)
    engine.lib.ggml_gemv_q2_k_avx2(lw["k_ptr"], x_norm_ptr, k_ptr, engine.d_model, engine.num_kv_heads * engine.head_dim)
    engine.lib.ggml_gemv_q4_k_avx2(lw["v_ptr"], x_norm_ptr, v_ptr, engine.d_model, engine.num_kv_heads * engine.head_dim)
    t1 = time.perf_counter()
    t_qkv += (t1 - t0)

    # RoPE + Attn + Out proj
    t0 = time.perf_counter()
    engine.lib.rope_f32(q_ptr, k_ptr, engine.num_heads, engine.num_kv_heads, engine.head_dim, 10, ctypes.c_float(engine.freq_base))
    k_cache[l, 10].copy_(k_buf)
    v_cache[l, 10].copy_(v_buf)
    engine.lib.flash_attention_cpu_f32(q_ptr, k_cache[l].data_ptr(), v_cache[l].data_ptr(), attn_out_ptr, engine.num_heads, engine.num_kv_heads, engine.head_dim, 11)
    engine.lib.ggml_gemv_q2_k_avx2(lw["ao_ptr"], attn_out_ptr, proj_out_ptr, engine.num_heads * engine.head_dim, engine.d_model)
    engine.lib.vec_add_f32(x_ptr, proj_out_ptr, engine.d_model)
    t1 = time.perf_counter()
    t_attn += (t1 - t0)

    # Fused Gate-Up
    t0 = time.perf_counter()
    engine.lib.rms_norm_f32(x_ptr, lw["fn_ptr"], x_norm_ptr, engine.d_model, ctypes.c_float(engine.eps))
    engine.lib.ggml_fused_gate_up_swiglu_q2_k_avx2(lw["gate_ptr"], lw["up_ptr"], x_norm_ptr, act_ptr, engine.d_model, engine.d_ffn, ctypes.c_float(-3.0))
    t1 = time.perf_counter()
    t_gateup += (t1 - t0)

    # Down proj
    t0 = time.perf_counter()
    engine.lib.sparse_gemv_q3_k_avx2(lw["down_ptr"], act_ptr, ffn_out_ptr, engine.d_ffn, engine.d_model, ctypes.c_float(1e-4))
    engine.lib.vec_add_f32(x_ptr, ffn_out_ptr, engine.d_model)
    t1 = time.perf_counter()
    t_down += (t1 - t0)

    # Advance
    t0 = time.perf_counter()
    engine.sliding_mgr.advance(l)
    t1 = time.perf_counter()
    t_adv += (t1 - t0)

engine.sliding_mgr.end_sweep()

# LM Head
t0 = time.perf_counter()
engine.lib.rms_norm_f32(x_ptr, engine.out_norm_ptr, x_norm_ptr, engine.d_model, ctypes.c_float(engine.eps))
from core.usage_tiers import UsageTierEngine
usage_engine = UsageTierEngine.get_instance()
mask = usage_engine.get_cold_skip_mask(vocab_size=engine.vocab_size)
engine.lib.ggml_gemv_masked_q6_k_avx2(engine.lm_head_ptr, x_norm_ptr, logits_ptr, engine.d_model, engine.vocab_size, mask.data_ptr())
t_lm = time.perf_counter() - t0

t_total_1 = time.perf_counter()

print(f"Total step: {t_total_1 - t_total_0:.3f} s")
print(f"  Acquire:       {t_acq * 1000.0:.1f} ms")
print(f"  QKV:           {t_qkv * 1000.0:.1f} ms")
print(f"  Attn + Out:    {t_attn * 1000.0:.1f} ms")
print(f"  Fused Gate-Up: {t_gateup * 1000.0:.1f} ms")
print(f"  Down Proj:     {t_down * 1000.0:.1f} ms")
print(f"  Advance:       {t_adv * 1000.0:.1f} ms")
print(f"  LM Head:       {t_lm * 1000.0:.1f} ms")

engine.close()
