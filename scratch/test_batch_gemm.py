import os
import sys
import time
import ctypes
import torch

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__) + "/.."))
from core.quantization import _get_native_gemv_lib

lib = _get_native_gemv_lib()
if lib is None:
    print("Cannot load libquant_gemv")
    sys.exit(1)

# Set 8 threads
if hasattr(lib, "omp_set_threads"):
    lib.omp_set_threads(8)

in_dim = 5120
out_dim = 13824
batch_size = 4

# Q2_K block size: 256 weights in 84 bytes
# For in_dim = 5120: 20 blocks per row = 1680 bytes per row
bytes_per_row = (in_dim // 256) * 84
total_bytes = out_dim * bytes_per_row
fake_q2 = bytes(total_bytes)
q2_buf = (ctypes.c_char * total_bytes).from_buffer_copy(fake_q2)

x_batch = torch.randn(batch_size, in_dim, dtype=torch.float32)
y_batch = torch.zeros(batch_size, out_dim, dtype=torch.float32)

# Warmup
lib.ggml_gemm_batch_q2_k_avx2(
    ctypes.cast(q2_buf, ctypes.c_void_p),
    ctypes.cast(x_batch.data_ptr(), ctypes.POINTER(ctypes.c_float)),
    ctypes.cast(y_batch.data_ptr(), ctypes.POINTER(ctypes.c_float)),
    in_dim, out_dim, batch_size
)

# Benchmark 5 runs
times = []
for _ in range(5):
    t0 = time.perf_counter()
    lib.ggml_gemm_batch_q2_k_avx2(
        ctypes.cast(q2_buf, ctypes.c_void_p),
        ctypes.cast(x_batch.data_ptr(), ctypes.POINTER(ctypes.c_float)),
        ctypes.cast(y_batch.data_ptr(), ctypes.POINTER(ctypes.c_float)),
        in_dim, out_dim, batch_size
    )
    t1 = time.perf_counter()
    times.append((t1 - t0) * 1000.0)

print(f"Batch Q2_K (B={batch_size}, {in_dim}x{out_dim}) Current Latency: {min(times):.2f} ms")
