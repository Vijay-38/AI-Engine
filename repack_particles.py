"""
Physical FFN Co-Activation Cluster Repacker (.myai -> 3D Particle Layout)
=========================================================================
Permutes `blk.{l}.ffn_gate.weight` (lossless raw row copy), `blk.{l}.ffn_up.weight`
(lossless raw row copy), and `blk.{l}.ffn_down.weight` (Q3_K column permute via C++
AVX2/OpenMP) according to the Kaggle-learned co-activation clusters `perm[48, 13824]`
in `models/particle_core_14b.pt`.

Because active clusters sit physically contiguous & hottest-first on disk:
  - Skipped FFN clusters skip whole 4 KB / 64 KB OS virtual-memory pages (`0` page faults).
  - Cold `256`-element `W_down` super-blocks stay unpaged and skipped by AVX2.
  - Stamps `"ffn_particle_clustered": True` in `.myai` header so runtime disables
    logical permutation automatically (`apply_perm=False`).

Usage:
    python repack_particles.py --src model_14b_optimized.myai --dst model_14b_particles.myai
"""

import argparse
import json
import os
import re
import struct
import sys
import time
import ctypes

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.compact_vocab import MAGIC_HEADER as VOCAB_MAGIC, HEADER_STRUCT as VOCAB_HEADER_STRUCT
from core.gguf_parser import GGMLType
from core.particle_core import PARTICLE_CORE_PATH, ParticleCore14B
from core.quantization import _get_native_gemv_lib
from core.unified_model import (
    FLAG_BITNET_158,
    FLAG_COMPACT_VOCAB,
    MYAI_MAGIC,
    MYAI_VERSION,
    UnifiedModel,
    UnifiedTensorInfo,
)


def _get_ggml_block_bytes(dtype: int) -> int:
    return {10: 84, 11: 110, 12: 144, 14: 210}.get(int(dtype), 84)


def dequantize_q3k_torch(raw_bytes: bytes | memoryview | np.ndarray, out_dim: int, in_dim: int, device: torch.device) -> torch.Tensor:
    """Vectorized GGML Q3_K dequantization on CUDA/CPU matching dequantize_block_q3_K."""
    nb = in_dim // 256
    n_blk = out_dim * nb
    arr = np.frombuffer(raw_bytes, dtype=np.uint8, count=n_blk * 110)
    raw = torch.from_numpy(arr.copy()).to(device=device).view(n_blk, 110)

    hmask = raw[:, 0:32].to(torch.int32)
    qs = raw[:, 32:96].to(torch.int32)
    sc = raw[:, 96:108].to(torch.int32)
    d = raw[:, 108:110].contiguous().view(torch.float16).to(torch.float32)  # [n_blk, 1]

    s0 = (sc[:, 0:4] & 0x0F) | ((sc[:, 8:12] & 0x03) << 4)
    s1 = (sc[:, 4:8] & 0x0F) | (((sc[:, 8:12] >> 2) & 0x03) << 4)
    s2 = ((sc[:, 0:4] >> 4) & 0x0F) | (((sc[:, 8:12] >> 4) & 0x03) << 4)
    s3 = ((sc[:, 4:8] >> 4) & 0x0F) | (((sc[:, 8:12] >> 6) & 0x03) << 4)
    scales = torch.cat([s0, s1, s2, s3], dim=1) - 32  # [n_blk, 16]
    dl = d * scales.to(torch.float32)  # [n_blk, 16]

    qs_4d = qs.view(n_blk, 2, 2, 16)       # (n_blk, n=2, chunk=2, l=16)
    hm_3d = hmask.view(n_blk, 2, 16)        # (n_blk, chunk=2, l=16)
    out = torch.empty((n_blk, 2, 4, 2, 16), dtype=torch.float32, device=device)

    for n in range(2):
        for j in range(4):
            shift = 2 * j
            m_bit = 1 << (4 * n + j)
            low2 = (qs_4d[:, n, :, :] >> shift) & 3          # [n_blk, 2, 16]
            hbit = (hm_3d & m_bit) != 0                        # [n_blk, 2, 16]
            qv = torch.where(hbit, low2, low2 - 4).to(torch.float32)
            sc_slice = dl[:, 8 * n + 2 * j : 8 * n + 2 * j + 2].unsqueeze(-1)  # [n_blk, 2, 1]
            out[:, n, j, :, :] = qv * sc_slice

    return out.view(out_dim, in_dim)


def quantize_q3k_torch(w: torch.Tensor) -> bytes:
    """Vectorized GGML Q3_K quantization on CUDA/CPU matching quantize_block_q3_K."""
    out_dim, in_dim = w.shape
    nb = in_dim // 256
    n_blk = out_dim * nb
    dev = w.device

    xs = w.contiguous().view(n_blk, 16, 16).to(torch.float32)
    amax = xs.abs().amax(dim=-1, keepdim=True)  # [n_blk, 16, 1]

    # Pick optimal candidate sub-block scale across {+-amax/4.0, +-amax/3.5}
    safe_amax = torch.clamp(amax, min=1e-12)
    cands = torch.cat(
        [safe_amax / 4.0, safe_amax / 3.5, -safe_amax / 4.0, -safe_amax / 3.5], dim=-1
    ).unsqueeze(-1)  # [n_blk, 16, 4, 1]
    inv = 1.0 / cands
    qv_cand = torch.clamp(torch.round(xs.unsqueeze(2) * inv), -4.0, 3.0)
    err = (xs.unsqueeze(2) - cands * qv_cand).square().sum(dim=-1)  # [n_blk, 16, 4]
    best_idx = err.argmin(dim=-1, keepdim=True)  # [n_blk, 16, 1]
    sub_dl = torch.gather(cands.squeeze(-1), 2, best_idx).squeeze(-1)  # [n_blk, 16]
    sub_dl = torch.where(amax.squeeze(-1) < 1e-12, torch.zeros_like(sub_dl), sub_dl)

    max_abs_dl = sub_dl.abs().amax(dim=-1, keepdim=True)  # [n_blk, 1]
    d_est = max_abs_dl / 31.0
    d_f16 = d_est.to(torch.float16)
    d_f32 = d_f16.to(torch.float32)
    zero_blk = (max_abs_dl < 1e-12) | (d_f32.abs() < 1e-12)

    inv_d = torch.where(zero_blk, torch.zeros_like(d_f32), 1.0 / d_f32.clamp_min(1e-12))
    isc = torch.clamp(torch.round(sub_dl * inv_d), -32.0, 31.0).to(torch.int32)
    s_u6 = (isc + 32) & 0x3F  # [n_blk, 16]
    dl_q = d_f32 * isc.to(torch.float32)  # [n_blk, 16]

    inv_sub = torch.where(dl_q.abs() > 1e-12, 1.0 / torch.where(dl_q.abs() > 1e-12, dl_q, torch.ones_like(dl_q)), torch.zeros_like(dl_q))
    qv = torch.clamp(torch.round(xs * inv_sub.unsqueeze(-1)), -4.0, 3.0).to(torch.int32)  # [n_blk, 16, 16]
    qv = qv.view(n_blk, 2, 4, 2, 16)
    low2 = torch.where(qv < 0, qv + 4, qv) & 3

    qs_4d = torch.zeros((n_blk, 2, 2, 16), dtype=torch.int32, device=dev)
    hm_3d = torch.zeros((n_blk, 2, 16), dtype=torch.int32, device=dev)
    for n in range(2):
        for j in range(4):
            shift = 2 * j
            m_bit = 1 << (4 * n + j)
            qs_4d[:, n, :, :] |= low2[:, n, j, :, :] << shift
            hm_3d |= torch.where(qv[:, n, j, :, :] >= 0, m_bit, 0)

    sc = torch.empty((n_blk, 12), dtype=torch.uint8, device=dev)
    sc[:, 0:4] = ((s_u6[:, 0:4] & 0x0F) | ((s_u6[:, 8:12] & 0x0F) << 4)).to(torch.uint8)
    sc[:, 4:8] = ((s_u6[:, 4:8] & 0x0F) | ((s_u6[:, 12:16] & 0x0F) << 4)).to(torch.uint8)
    sc[:, 8:12] = (
        ((s_u6[:, 0:4] >> 4) & 3)
        | (((s_u6[:, 4:8] >> 4) & 3) << 2)
        | (((s_u6[:, 8:12] >> 4) & 3) << 4)
        | (((s_u6[:, 12:16] >> 4) & 3) << 6)
    ).to(torch.uint8)

    out_blk = torch.zeros((n_blk, 110), dtype=torch.uint8, device=dev)
    out_blk[:, 0:32] = hm_3d.view(n_blk, 32).to(torch.uint8)
    out_blk[:, 32:96] = qs_4d.view(n_blk, 64).to(torch.uint8)
    out_blk[:, 96:108] = sc
    out_blk[:, 108:110] = d_f16.view(torch.uint8)
    out_blk[zero_blk.squeeze(-1)] = 0
    return out_blk.cpu().numpy().tobytes()


def repack_myai_particles(
    src_path: str,
    dst_path: str,
    core_path: str = PARTICLE_CORE_PATH,
    threads: int = 8,
    device: str = "auto",
) -> str:
    if device == "auto":
        torch_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        torch_dev = torch.device(device)

    lib = _get_native_gemv_lib()
    if torch_dev.type == "cpu":
        if lib is None or not hasattr(lib, "permute_rows_bytes") or not hasattr(lib, "permute_ffn_down_q3k_avx2"):
            raise RuntimeError("C++ permute kernels missing; run `python compile.py` first.")
        if hasattr(lib, "omp_set_threads"):
            lib.omp_set_threads(int(threads))

    p_core = ParticleCore14B.load_checkpoint(core_path)
    if p_core is None:
        raise FileNotFoundError(f"Particle core checkpoint not found: {core_path}")

    src_model = UnifiedModel(src_path)
    if src_model.hyperparams.get("ffn_particle_clustered", False):
        print(f"[!] {src_path} is already marked ffn_particle_clustered=True.")

    d_model = int(src_model.hidden_dim)
    d_ffn = int(src_model.intermediate_dim)
    num_layers = int(src_model.num_layers)
    if p_core.num_layers != num_layers or p_core.d_ffn != d_ffn or p_core.d_model != d_model:
        raise ValueError("ParticleCore dimensions do not match source .myai model.")

    perm_cpu = p_core.perm.detach().to(torch.int32).contiguous()

    # Build ordered tensor list with exact output byte sizes (all W_down kept/converted to Q3_K=11)
    ordered_infos = sorted(src_model.tensors.values(), key=lambda t: t.offset)
    out_tensors = []
    offset = 0
    for ti in ordered_infos:
        out_dt = ti.dtype
        out_sz = ti.size_bytes
        m_down = re.match(r"^blk\.(\d+)\.ffn_down\.weight$", ti.name)
        if m_down:
            out_dt = int(GGMLType.Q3_K)
            out_sz = d_model * (d_ffn // 256) * 110
        out_tensors.append(UnifiedTensorInfo(
            name=ti.name,
            shape=list(ti.shape),
            dtype=out_dt,
            offset=offset,
            size_bytes=out_sz,
        ))
        offset += out_sz
        offset += (64 - (out_sz % 64)) % 64

    new_hp = dict(src_model.hyperparams)
    new_hp["ffn_particle_clustered"] = True
    new_hp["particle_cluster_size"] = int(p_core.cluster_size)
    new_hp["particle_n_clusters"] = int(p_core.n_clusters)

    meta_json = json.dumps({
        "hyperparams": new_hp,
        "tensors": [t.to_dict() for t in out_tensors],
    }, indent=None).encode("utf-8")

    vocab_bytes = bytearray()
    vocab_bytes.extend(VOCAB_HEADER_STRUCT.pack(
        VOCAB_MAGIC, src_model.compact_vocab.vocab_size, src_model.compact_vocab.ribbon_bytes
    ))
    vocab_bytes.extend(src_model.compact_vocab._offsets_uint24)
    vocab_bytes.extend(src_model.compact_vocab._char_ribbon)

    flags = FLAG_COMPACT_VOCAB
    if src_model.is_bitnet:
        flags |= FLAG_BITNET_158

    dst_abs = os.path.abspath(dst_path)
    os.makedirs(os.path.dirname(dst_abs), exist_ok=True)
    tmp_dst = dst_abs + ".tmp"

    print(f"[Repack] {src_path} -> {dst_abs}")
    print(f"[Repack] Layers={num_layers}, d_model={d_model}, d_ffn={d_ffn}, clusters={p_core.n_clusters}x{p_core.cluster_size}, device={torch_dev.type}")
    t0 = time.perf_counter()

    perm_np = perm_cpu.numpy()
    perm_dev = perm_cpu.long().to(torch_dev) if torch_dev.type == "cuda" else None

    buf_gate = bytearray(d_ffn * (d_model // 256) * 84)
    buf_down = bytearray(d_model * (d_ffn // 256) * 110)

    try:
        with open(tmp_dst, "wb") as f_out:
            hdr = struct.Struct("<4sIIII").pack(
                MYAI_MAGIC, MYAI_VERSION, flags, len(meta_json), len(vocab_bytes)
            )
            f_out.write(hdr)
            f_out.write(meta_json)
            f_out.write(vocab_bytes)
            cur = f_out.tell()
            pad0 = (64 - (cur % 64)) % 64
            if pad0 > 0:
                f_out.write(b"\x00" * pad0)

            repacked_layers = set()
            for src_ti, out_ti in zip(ordered_infos, out_tensors):
                src_ptr = src_model.payload_base + src_ti.offset
                raw_view = src_model._mmap[
                    src_model.payload_offset + src_ti.offset : src_model.payload_offset + src_ti.offset + src_ti.size_bytes
                ]
                m_ffn = re.match(r"^blk\.(\d+)\.ffn_(gate|up|down)\.weight$", src_ti.name)
                if m_ffn:
                    l_idx = int(m_ffn.group(1))
                    kind = m_ffn.group(2)
                    p_ptr = perm_cpu[l_idx].data_ptr()

                    if kind in ("gate", "up"):
                        row_bytes = (d_model // 256) * _get_ggml_block_bytes(src_ti.dtype)
                        need_len = d_ffn * row_bytes
                        if lib is not None and hasattr(lib, "permute_rows_bytes"):
                            if len(buf_gate) < need_len:
                                buf_gate = bytearray(need_len)
                            dst_arr = (ctypes.c_uint8 * need_len).from_buffer(buf_gate)
                            lib.permute_rows_bytes(src_ptr, ctypes.addressof(dst_arr), p_ptr, d_ffn, row_bytes)
                            f_out.write(memoryview(buf_gate)[:need_len])
                            del dst_arr
                        else:
                            mat = np.frombuffer(raw_view, dtype=np.uint8, count=need_len).reshape(d_ffn, row_bytes)
                            f_out.write(np.ascontiguousarray(mat[perm_np[l_idx]]).tobytes())
                    else:
                        if torch_dev.type == "cuda" and int(src_ti.dtype) == int(GGMLType.Q3_K):
                            w_f32 = dequantize_q3k_torch(raw_view, d_model, d_ffn, torch_dev)
                            w_perm = w_f32[:, perm_dev[l_idx]]
                            f_out.write(quantize_q3k_torch(w_perm))
                        else:
                            if lib is None or not hasattr(lib, "permute_ffn_down_q3k_avx2"):
                                raise RuntimeError("C++ permute_ffn_down_q3k_avx2 missing; run `python compile.py` first.")
                            need_len = out_ti.size_bytes
                            dst_arr = (ctypes.c_uint8 * need_len).from_buffer(buf_down)
                            lib.permute_ffn_down_q3k_avx2(
                                src_ptr, ctypes.addressof(dst_arr), p_ptr, d_model, d_ffn, int(src_ti.dtype)
                            )
                            f_out.write(memoryview(buf_down)[:need_len])
                            del dst_arr

                    if l_idx not in repacked_layers:
                        repacked_layers.add(l_idx)
                        if len(repacked_layers) % 8 == 0 or len(repacked_layers) == num_layers:
                            print(f"[Repack] Clustered layer {len(repacked_layers):02d}/{num_layers} ({time.perf_counter() - t0:.1f}s)", flush=True)
                else:
                    f_out.write(raw_view)

                pad = (64 - (out_ti.size_bytes % 64)) % 64
                if pad > 0:
                    f_out.write(b"\x00" * pad)
    finally:
        src_model.close()

    os.replace(tmp_dst, dst_abs)
    print(f"[Done] Repacked {dst_abs} ({os.path.getsize(dst_abs)/1024**3:.2f} GB) in {time.perf_counter() - t0:.1f}s")
    return dst_abs


def main() -> int:
    parser = argparse.ArgumentParser(description="Repack .myai FFN tensors into contiguous physical particle clusters")
    parser.add_argument("--src", type=str, default="model_14b_optimized.myai")
    parser.add_argument("--dst", type=str, default="model_14b_particles.myai")
    parser.add_argument("--core", type=str, default=PARTICLE_CORE_PATH)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()
    repack_myai_particles(args.src, args.dst, core_path=args.core, threads=args.threads, device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
