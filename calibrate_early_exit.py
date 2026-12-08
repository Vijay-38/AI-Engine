"""
Local Temperature Calibrator for Part-1 Early-Exit Bridge (`early_exit_part1_24l.pt`)
=====================================================================================
Measures Part-1 bridge predictions vs full 48L ground truth directly on `.myai`
across diverse code & prose prompts, then finds the optimal softmax temperature
`calib_temperature` so `max(softmax(logits / T)) >= 0.90` achieves >= 92% real
48L token agreement (preventing variable-name slips at `--exit-conf 0.90`).

Usage:
    python calibrate_early_exit.py --myai model_14b_optimized.myai
"""

import argparse
import ctypes
import os
import sys
import time
from typing import List

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.early_exit import EARLY_EXIT_MODEL_PATH, Part1EarlyExitBridge
from core.tokenizer import get_tokenizer
from core.unified_model import UnifiedForwardEngine
from core.usage_tiers import TieredEmbeddingCache, UsageTierEngine

CALIB_PROMPTS: List[str] = [
    "<|im_start|>user\nWrite a Python binary search function with edge cases<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>user\nWrite Python quicksort<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>user\nWrite an async JavaScript function to fetch JSON with timeout<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>user\nWrite a C++ function to reverse a singly linked list<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>user\nWrite a SQL query to find top 3 departments by average salary<|im_end|>\n<|im_start|>assistant\n",
    "<|im_start|>user\nExplain how hash tables handle collisions<|im_end|>\n<|im_start|>assistant\n",
]


def calibrate_bridge(
    myai_path: str = "model_14b_optimized.myai",
    bridge_path: str = EARLY_EXIT_MODEL_PATH,
    threads: int = 8,
    target_precision: float = 0.92,
    max_per_prompt: int = 44,
) -> float:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    bridge = Part1EarlyExitBridge.load_checkpoint(bridge_path)
    if bridge is None:
        raise FileNotFoundError(f"Bridge checkpoint not found: {bridge_path}")

    eng = UnifiedForwardEngine(myai_path, max_context=512, threads=threads)
    tok = get_tokenizer()
    ue = UsageTierEngine.get_instance()
    embed_cache = TieredEmbeddingCache(eng.emb_ptr, eng.emb_dtype, eng.d_model, ue.t1_core, eng.lib)
    cold_skip = ue.get_cold_skip_mask(vocab_size=eng.vocab_size)
    cold_ptr = cold_skip.data_ptr()

    split_L = int(bridge.exit_layer)
    max_ctx = 512
    eos_ids = {151643, 151645}
    logits_exit_all: List[torch.Tensor] = []
    match_flags_all: List[bool] = []

    x_norm_buf = torch.zeros(eng.d_model, dtype=torch.float32)
    logits_buf = torch.zeros(eng.vocab_size, dtype=torch.float32)

    try:
        t0 = time.perf_counter()
        for p_idx, prompt_text in enumerate(CALIB_PROMPTS):
            p_ids = tok.encode(prompt_text)
            if len(p_ids) < 4:
                continue

            k_cache = torch.zeros(eng.num_layers, max_ctx, eng.num_kv_heads * eng.head_dim, dtype=torch.float32)
            v_cache = torch.zeros(eng.num_layers, max_ctx, eng.num_kv_heads * eng.head_dim, dtype=torch.float32)

            # Prefill user prompt + ChatML assistant header cleanly through all 48 layers
            for l in range(eng.num_layers):
                eng._layer_descs[l].active = 1
            eng._run_causal_layers_batch(p_ids[:-1], k_cache, v_cache, embed_cache, start_pos=0, max_ctx=max_ctx)

            cur_tok = p_ids[-1]
            pos = len(p_ids) - 1
            collected = 0

            # Autoregressive 48L generation collecting real 24L bridge logits vs 48L ground truth
            for _ in range(max_per_prompt):
                if pos >= max_ctx - 1:
                    break

                for l in range(eng.num_layers):
                    eng._layer_descs[l].active = 1 if l < split_L else 0
                X_p1 = eng._run_causal_layers_batch([cur_tok], k_cache, v_cache, embed_cache, start_pos=pos, max_ctx=max_ctx)

                with torch.no_grad():
                    h_exit = bridge(X_p1).float().contiguous()
                x_norm_buf.copy_(h_exit[0])
                eng._exec_gemv(eng.lm_head_ptr, x_norm_buf.data_ptr(), logits_buf.data_ptr(), eng.d_model, eng.vocab_size, eng.lm_head_dtype, mask_ptr=cold_ptr)
                lg_exit = torch.nan_to_num(logits_buf.clone(), nan=-1e4, posinf=20.0, neginf=-20.0)
                tok_24l = int(lg_exit.argmax().item())

                X_p2 = X_p1.clone().contiguous()
                for l in range(eng.num_layers):
                    eng._layer_descs[l].active = 0 if l < split_L else 1
                eng.lib.unified_forward_layers_avx2(
                    eng._layer_descs,
                    eng.num_layers,
                    X_p2.data_ptr(),
                    k_cache.data_ptr(),
                    v_cache.data_ptr(),
                    1,
                    pos,
                    max_ctx,
                    eng.d_model,
                    eng.num_heads,
                    eng.num_kv_heads,
                    eng.head_dim,
                    eng.d_ffn,
                    ctypes.c_float(eng.eps),
                    ctypes.c_float(eng.freq_base),
                    ctypes.c_float(eng.gate_threshold),
                )
                eng.lib.rms_norm_f32(X_p2[0].data_ptr(), eng.out_norm_ptr, x_norm_buf.data_ptr(), eng.d_model, ctypes.c_float(eng.eps))
                eng._exec_gemv(eng.lm_head_ptr, x_norm_buf.data_ptr(), logits_buf.data_ptr(), eng.d_model, eng.vocab_size, eng.lm_head_dtype, mask_ptr=cold_ptr)
                tok_48l = int(logits_buf.argmax().item())

                logits_exit_all.append(lg_exit.half().cpu())
                match_flags_all.append(tok_24l == tok_48l)
                collected += 1

                if tok_48l in eos_ids:
                    break
                cur_tok = tok_48l
                pos += 1

            for l in range(eng.num_layers):
                eng._layer_descs[l].active = 1
            print(f"[Calib] Prompt {p_idx + 1}/{len(CALIB_PROMPTS)}: {collected} real tokens collected ({time.perf_counter() - t0:.1f}s)", flush=True)
    finally:
        eng.close()

    V_lg = torch.stack(logits_exit_all, dim=0).float()
    V_ok = torch.tensor(match_flags_all, dtype=torch.bool)
    raw_acc = float(V_ok.float().mean().item()) * 100.0
    print(f"[Calib] Raw 24L-vs-48L top1 agreement across {V_ok.numel()} real .myai tokens: {raw_acc:.1f}%", flush=True)

    chosen_T = 2.0
    best_cov = -1.0
    for step in range(20, 61):
        cand_T = step / 20.0
        probs = F.softmax(V_lg / cand_T, dim=-1)
        maxp = probs.max(dim=-1).values
        mask90 = maxp >= 0.90
        cov = float(mask90.float().mean().item())
        acc90 = float(V_ok[mask90].float().mean().item()) if mask90.any() else 1.0
        if step % 4 == 0 or (mask90.any() and acc90 >= target_precision and best_cov < 0):
            print(f"  T={cand_T:.2f} | conf>=0.90 coverage={cov*100:5.1f}% | 48L precision={acc90*100:5.1f}%", flush=True)
        if mask90.any() and acc90 >= target_precision and cov > best_cov:
            best_cov = cov
            chosen_T = cand_T

    if best_cov < 0:
        chosen_T = 2.5
        best_cov = 0.0

    try:
        ck = torch.load(bridge_path, map_location="cpu", weights_only=True)
    except TypeError:
        ck = torch.load(bridge_path, map_location="cpu")
    meta = dict(ck.get("meta") or {})
    meta["calib_temperature"] = float(chosen_T)
    meta["cov_at_90pct"] = round(best_cov * 100.0, 2)
    meta["local_raw_48l_pct"] = round(raw_acc, 2)

    bridge.calib_temperature.fill_(chosen_T)
    bridge.save_checkpoint(bridge_path, meta=meta)
    if os.path.isdir("/kaggle/working"):
        import shutil
        out_bridge = "/kaggle/working/early_exit_part1_24l.pt"
        if os.path.abspath(bridge_path) != os.path.abspath(out_bridge):
            shutil.copy2(bridge_path, out_bridge)
    print(f"[Done] Calibrated {bridge_path} -> calib_T={chosen_T:.2f} (cov@0.90={best_cov*100:.1f}%)")
    return chosen_T


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate temperature for early_exit_part1_24l.pt locally")
    parser.add_argument("--myai", type=str, default="model_14b_optimized.myai")
    parser.add_argument("--bridge", type=str, default=EARLY_EXIT_MODEL_PATH)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--target-prec", type=float, default=0.92)
    parser.add_argument("--max-per-prompt", type=int, default=44)
    args = parser.parse_args()
    calibrate_bridge(
        args.myai,
        bridge_path=args.bridge,
        threads=args.threads,
        target_precision=args.target_prec,
        max_per_prompt=args.max_per_prompt,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
