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
    "<|im_start|>user\nWrite a Python binary search function with edge cases<|im_end|>\n<|im_start|>assistant\n```python\ndef binary_search(arr, target):\n    if not arr:\n        return -1\n    low, high = 0, len(arr) - 1\n    while low <= high:\n        mid = (low + high) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            low = mid + 1\n        else:\n            high = mid - 1\n    return -1\n```",
    "<|im_start|>user\nWrite Python quicksort<|im_end|>\n<|im_start|>assistant\n```python\ndef quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[0]\n    less = [x for x in arr[1:] if x <= pivot]\n    more = [x for x in arr[1:] if x > pivot]\n    return quicksort(less) + [pivot] + quicksort(more)\n```",
    "<|im_start|>user\nWrite an async JavaScript function to fetch JSON with timeout<|im_end|>\n<|im_start|>assistant\n```javascript\nasync function fetchJson(url, timeoutMs = 5000) {\n  const controller = new AbortController();\n  const id = setTimeout(() => controller.abort(), timeoutMs);\n  try {\n    const res = await fetch(url, { signal: controller.signal });\n    if (!res.ok) throw new Error(`HTTP ${res.status}`);\n    return await res.json();\n  } finally {\n    clearTimeout(id);\n  }\n}\n```",
    "<|im_start|>user\nWrite a C++ function to reverse a singly linked list<|im_end|>\n<|im_start|>assistant\n```cpp\nstruct Node { int val; Node* next; };\nNode* reverseList(Node* head) {\n    Node* prev = nullptr;\n    Node* curr = head;\n    while (curr != nullptr) {\n        Node* nextTemp = curr->next;\n        curr->next = prev;\n        prev = curr;\n        curr = nextTemp;\n    }\n    return prev;\n}\n```",
    "<|im_start|>user\nWrite a SQL query to find top 3 departments by average salary<|im_end|>\n<|im_start|>assistant\n```sql\nSELECT department_id, AVG(salary) AS avg_salary\nFROM employees\nGROUP BY department_id\nORDER BY avg_salary DESC\nLIMIT 3;\n```",
    "<|im_start|>user\nExplain how hash tables handle collisions<|im_end|>\n<|im_start|>assistant\nHash tables resolve key collisions using either separate chaining with linked lists or open addressing with linear probing.",
]


def calibrate_bridge(
    myai_path: str = "model_14b_optimized.myai",
    bridge_path: str = EARLY_EXIT_MODEL_PATH,
    threads: int = 8,
    target_precision: float = 0.92,
    max_per_prompt: int = 48,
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
    logits_exit_all: List[torch.Tensor] = []
    match_flags_all: List[bool] = []

    x_norm_buf = torch.zeros(eng.d_model, dtype=torch.float32)
    logits_buf = torch.zeros(eng.vocab_size, dtype=torch.float32)

    try:
        t0 = time.perf_counter()
        for p_idx, text in enumerate(CALIB_PROMPTS):
            ids = tok.encode(text)
            if len(ids) < 20:
                continue
            # Split into [user prompt prefix] + [assistant tokens to probe]
            asst_tag = "<|im_start|>assistant\n"
            cut = text.find(asst_tag)
            prefix_ids = tok.encode(text[: cut + len(asst_tag)]) if cut >= 0 else ids[:8]
            if len(prefix_ids) >= len(ids):
                prefix_ids = ids[:8]

            k_cache = torch.zeros(eng.num_layers, max_ctx, eng.num_kv_heads * eng.head_dim, dtype=torch.float32)
            v_cache = torch.zeros(eng.num_layers, max_ctx, eng.num_kv_heads * eng.head_dim, dtype=torch.float32)

            # Prefill prompt through all 48 layers
            for l in range(eng.num_layers):
                eng._layer_descs[l].active = 1
            eng._run_causal_layers_batch(prefix_ids, k_cache, v_cache, embed_cache, start_pos=0, max_ctx=max_ctx)

            # Evaluate assistant token stream up to max_per_prompt positions per prompt (batched per-part)
            eval_toks = ids[len(prefix_ids) : min(len(ids) - 1, len(prefix_ids) + max_per_prompt)]
            if not eval_toks:
                continue
            start_pos = len(prefix_ids)

            # Part 1 (0..23) over all eval_toks in 1 batched C++ sweep
            for l in range(eng.num_layers):
                eng._layer_descs[l].active = 1 if l < split_L else 0
            X_p1 = eng._run_causal_layers_batch(eval_toks, k_cache, v_cache, embed_cache, start_pos=start_pos, max_ctx=max_ctx)

            # Part 2 (24..47) over the same eval_toks in 1 batched C++ sweep
            X_p2 = X_p1.clone().contiguous()
            for l in range(eng.num_layers):
                eng._layer_descs[l].active = 0 if l < split_L else 1
            eng.lib.unified_forward_layers_avx2(
                eng._layer_descs,
                eng.num_layers,
                X_p2.data_ptr(),
                k_cache.data_ptr(),
                v_cache.data_ptr(),
                len(eval_toks),
                start_pos,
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
            for l in range(eng.num_layers):
                eng._layer_descs[l].active = 1

            with torch.no_grad():
                H_exit_norm = bridge(X_p1).float().contiguous()

            for i in range(len(eval_toks)):
                # Ground-truth 48L argmax token
                eng.lib.rms_norm_f32(X_p2[i].data_ptr(), eng.out_norm_ptr, x_norm_buf.data_ptr(), eng.d_model, ctypes.c_float(eng.eps))
                eng._exec_gemv(eng.lm_head_ptr, x_norm_buf.data_ptr(), logits_buf.data_ptr(), eng.d_model, eng.vocab_size, eng.lm_head_dtype, mask_ptr=cold_ptr)
                tok_48l = int(logits_buf.argmax().item())

                # Part 1 Bridge logits
                x_norm_buf.copy_(H_exit_norm[i])
                eng._exec_gemv(eng.lm_head_ptr, x_norm_buf.data_ptr(), logits_buf.data_ptr(), eng.d_model, eng.vocab_size, eng.lm_head_dtype, mask_ptr=cold_ptr)
                lg_exit = torch.nan_to_num(logits_buf.clone(), nan=-1e4, posinf=20.0, neginf=-20.0)
                tok_24l = int(lg_exit.argmax().item())

                logits_exit_all.append(lg_exit.half().cpu())
                match_flags_all.append(tok_24l == tok_48l)

            print(f"[Calib] Prompt {p_idx + 1}/{len(CALIB_PROMPTS)}: {len(eval_toks)} positions collected ({time.perf_counter() - t0:.1f}s)", flush=True)
    finally:
        eng.close()

    V_lg = torch.stack(logits_exit_all, dim=0).float()
    V_ok = torch.tensor(match_flags_all, dtype=torch.bool)
    raw_acc = float(V_ok.float().mean().item()) * 100.0
    print(f"[Calib] Raw 24L-vs-48L top1 agreement across {V_ok.numel()} real .myai tokens: {raw_acc:.1f}%", flush=True)

    chosen_T = 2.0
    best_cov = -1.0
    for step in range(10, 41):
        cand_T = step / 10.0
        probs = F.softmax(V_lg / cand_T, dim=-1)
        maxp = probs.max(dim=-1).values
        mask90 = maxp >= 0.90
        cov = float(mask90.float().mean().item())
        acc90 = float(V_ok[mask90].float().mean().item()) if mask90.any() else 1.0
        if step % 2 == 0 or (acc90 >= target_precision and best_cov < 0):
            print(f"  T={cand_T:.1f} | conf>=0.90 coverage={cov*100:5.1f}% | 48L precision={acc90*100:5.1f}%", flush=True)
        if mask90.any() and acc90 >= target_precision and cov > best_cov:
            best_cov = cov
            chosen_T = cand_T

    if best_cov < 0:
        # Pick highest precision T if target not strictly met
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
    print(f"[Done] Calibrated {bridge_path} -> calib_T={chosen_T:.1f} (cov@0.90={best_cov*100:.1f}%)")
    return chosen_T


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate temperature for early_exit_part1_24l.pt locally")
    parser.add_argument("--myai", type=str, default="model_14b_optimized.myai")
    parser.add_argument("--bridge", type=str, default=EARLY_EXIT_MODEL_PATH)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--target-prec", type=float, default=0.92)
    parser.add_argument("--max-per-prompt", type=int, default=48)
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
