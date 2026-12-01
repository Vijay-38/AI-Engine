import os
import sys
import time
import torch
import ctypes

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__) + "/.."))
from core.unified_model import UnifiedForwardEngine
from core.usage_tiers import UsageTierEngine

engine = UnifiedForwardEngine("model_14b_optimized.myai", max_context=512, threads=8)
usage_engine = UsageTierEngine.get_instance()
mask = usage_engine.get_cold_skip_mask(vocab_size=engine.vocab_size)

x_norm = torch.randn(engine.d_model, dtype=torch.float32)
logits = torch.zeros(engine.vocab_size, dtype=torch.float32)

t0 = time.perf_counter()
for _ in range(5):
    engine.lib.ggml_gemv_masked_q6_k_avx2(
        engine.lm_head_ptr,
        x_norm.data_ptr(),
        logits.data_ptr(),
        engine.d_model,
        engine.vocab_size,
        mask.data_ptr()
    )
t1 = time.perf_counter()
print(f"Masked LM Head (Q6_K) Latency: {(t1 - t0) / 5 * 1000.0:.2f} ms")

engine.close()
