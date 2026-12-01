import os
import sys
import time
import ctypes
import torch

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__) + "/.."))
from core.quantization import _get_native_gemv_lib

lib = _get_native_gemv_lib()
if hasattr(lib, "omp_set_threads"):
    lib.omp_set_threads(8)

in_dim = 5120
out_dim = 13824

bytes_per_row = (in_dim // 256) * 84
total_bytes = out_dim * bytes_per_row
fake_q2 = bytes(total_bytes)
gate_buf = (ctypes.c_char * total_bytes).from_buffer_copy(fake_q2)
up_buf = (ctypes.c_char * total_bytes).from_buffer_copy(fake_q2)

x = torch.randn(in_dim, dtype=torch.float32)
act_out = torch.zeros(out_dim, dtype=torch.float32)

# Warmup
lib.ggml_fused_gate_up_swiglu_q2_k_avx2(
    ctypes.cast(gate_buf, ctypes.c_void_p),
    ctypes.cast(up_buf, ctypes.c_void_p),
    ctypes.cast(x.data_ptr(), ctypes.POINTER(ctypes.c_float)),
    ctypes.cast(act_out.data_ptr(), ctypes.POINTER(ctypes.c_float)),
    in_dim, out_dim, ctypes.c_float(-3.0)
)

times = []
for _ in range(10):
    t0 = time.perf_counter()
    lib.ggml_fused_gate_up_swiglu_q2_k_avx2(
        ctypes.cast(gate_buf, ctypes.c_void_p),
        ctypes.cast(up_buf, ctypes.c_void_p),
        ctypes.cast(x.data_ptr(), ctypes.POINTER(ctypes.c_float)),
        ctypes.cast(act_out.data_ptr(), ctypes.POINTER(ctypes.c_float)),
        in_dim, out_dim, ctypes.c_float(-3.0)
    )
    t1 = time.perf_counter()
    times.append((t1 - t0) * 1000.0)

print(f"Fused Gate-Up-SwiGLU Latency (-3.0): {min(times):.2f} ms")

times_thresh = []
for _ in range(10):
    t0 = time.perf_counter()
    lib.ggml_fused_gate_up_swiglu_q2_k_avx2(
        ctypes.cast(gate_buf, ctypes.c_void_p),
        ctypes.cast(up_buf, ctypes.c_void_p),
        ctypes.cast(x.data_ptr(), ctypes.POINTER(ctypes.c_float)),
        ctypes.cast(act_out.data_ptr(), ctypes.POINTER(ctypes.c_float)),
        in_dim, out_dim, ctypes.c_float(-1.5)
    )
    t1 = time.perf_counter()
    times_thresh.append((t1 - t0) * 1000.0)

print(f"Fused Gate-Up-SwiGLU Latency (-1.5): {min(times_thresh):.2f} ms")
