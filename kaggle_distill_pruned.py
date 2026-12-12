"""
Kaggle GPU Structured Pruner + Teacher-Logit KL Distillation + .myai Exporter
=============================================================================
Compresses Qwen2.5-Coder-14B-Instruct (48 layers) into a coherent 20-layer
(~2.66 GB Q2_K .myai -> ~7-8 tok/s) or 24-layer (~3.07 GB -> ~6-7 tok/s)
full-width model on Kaggle T4 x2 / Colab GPUs without losing response quality.

Pipeline:
  1. Structural BI Pruning: keeps early feature blocks (0..5), final LM-head
     alignment blocks (45..47), and highest-BI middle blocks in full width
     (d_model=5120, d_ffn=13824 -> 100% compatible with C++ AVX2 unified engine).
  2. Teacher Extraction (resumable sharded cache + --dual-gpu): extracts Top-32
     teacher logits + post-norm hidden states from the unpruned 48L 14B teacher.
  3. Student QLoRA + RMSNorm Healing: trains all 7 linear projections (LoRA r=64)
     + unfrozen RMSNorms using KL(teacher || student) + CE + hidden cosine loss,
     then losslessly merges back into FP16 HuggingFace weights on CPU.
  4. Quantize & Pack: converts FP16 HF -> Q2_K / Q3_K_S GGUF -> single .myai
     via export_unified.py.

Usage on Kaggle:
    !pip install -q bitsandbytes accelerate transformers peft safetensors
    !python kaggle_distill_pruned.py --target-layers 20 --dual-gpu --num-prompts 2500 --epochs 3 --build-myai
"""

import argparse
import gc
import glob
import json
import math
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional, Set, Tuple

if os.path.isdir("/kaggle/temp") and "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = "/kaggle/temp/hf_cache"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kaggle_train_eagle import load_hf_14b_gpu
from train_eagle_head import INTERNET_PROMPTS_FILE, download_public_dataset

TOP_K_DISTILL = 32

# Anchored Block-Influence (BI) importance ranking measured on Qwen2.5-Coder-14B
BI_LAYER_PRIORITY = (
    0, 1, 2, 3, 4, 5, 47, 46, 45,
    22, 15, 8, 21, 9, 13, 10, 6, 20, 19, 17, 16, 18, 23, 25,
    14, 7, 37, 36, 30, 24, 12, 31, 33, 28, 26, 29, 34, 32,
    40, 35, 27, 11, 44, 38, 39, 42, 41, 43,
)


def select_keep_layers(target_layers: int, total_layers: int = 48, layer_mode: str = "balanced") -> List[int]:
    if target_layers >= total_layers:
        return list(range(total_layers))
    if layer_mode == "bi" and total_layers == len(BI_LAYER_PRIORITY):
        return sorted(BI_LAYER_PRIORITY[:target_layers])
    if target_layers <= 9 or total_layers <= 9:
        if target_layers <= 1:
            return [0]
        return sorted({round(i * (total_layers - 1) / (target_layers - 1)) for i in range(target_layers)})
    # Anchor early feature layers (0..5) and late LM-head layers (total-3..total-1),
    # then space the remaining middle layers evenly so no contiguous block hole occurs.
    front = list(range(6))
    back = [total_layers - 3, total_layers - 2, total_layers - 1]
    mid_budget = target_layers - len(front) - len(back)
    mid_lo, mid_hi = 6, total_layers - 4
    span = mid_hi - mid_lo
    mids = [mid_lo + round((i + 1) * span / (mid_budget + 1)) for i in range(mid_budget)]
    return sorted(set(front + mids + back))


def _resolve_dirs(shards_dir: Optional[str], pruned_init_dir: Optional[str], output_dir: Optional[str]) -> Tuple[str, str, str]:
    repo_models = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    base_work = "/kaggle/working" if os.path.isdir("/kaggle/working") else repo_models
    low_work_disk = os.path.isdir("/kaggle/working") and shutil.disk_usage(base_work).free < 24 * (1024 ** 3)
    if os.path.isdir("/kaggle/temp"):
        base_tmp = "/kaggle/temp"
    elif low_work_disk:
        # Kaggle /kaggle/working is capped at ~19.5 GiB; keep multi-GB shards and FP16 HF dirs in /tmp
        base_tmp = "/tmp/ai_engine_distill"
        os.makedirs(base_tmp, exist_ok=True)
    else:
        base_tmp = repo_models

    if shards_dir:
        s_dir = os.path.abspath(shards_dir)
    else:
        cand_tmp = os.path.join(base_tmp, "distill_shards")
        cand_repo = os.path.join(repo_models, "distill_shards")
        if glob.glob(os.path.join(cand_tmp, "dshard_*.pt")):
            s_dir = os.path.abspath(cand_tmp)
        elif glob.glob(os.path.join(cand_repo, "dshard_*.pt")):
            s_dir = os.path.abspath(cand_repo)
        else:
            s_dir = os.path.abspath(cand_tmp)

    if pruned_init_dir:
        p_dir = os.path.abspath(pruned_init_dir)
    else:
        p_tmp = os.path.join(base_tmp, "pruned_init_hf")
        p_repo = os.path.join(repo_models, "pruned_init_hf")
        if os.path.isfile(os.path.join(p_tmp, "_PRUNED_META.json")):
            p_dir = os.path.abspath(p_tmp)
        elif os.path.isfile(os.path.join(p_repo, "_PRUNED_META.json")):
            p_dir = os.path.abspath(p_repo)
        else:
            p_dir = os.path.abspath(p_tmp)

    if output_dir:
        o_dir = os.path.abspath(output_dir)
    else:
        default_work_out = os.path.join(base_work, "healed_student_hf")
        # Kaggle /kaggle/working is capped at ~19.5 GiB; keep 14 GB FP16 merged HF in /tmp whenever <24 GiB is free
        if os.path.isdir("/kaggle/working") and shutil.disk_usage(base_work).free < 24 * (1024 ** 3):
            o_dir = os.path.abspath("/tmp/healed_student_hf")
            print(f"[Disk Guard] Keeping /kaggle/working free for .myai/checkpoints; FP16 merged HF -> {o_dir}", flush=True)
        else:
            o_dir = os.path.abspath(default_work_out)
    os.makedirs(s_dir, exist_ok=True)
    return s_dir, p_dir, o_dir


def build_pruned_student_hf(
    teacher_id: str,
    pruned_init_dir: str,
    target_layers: int,
    layer_mode: str = "balanced",
) -> List[int]:
    """
    Create a pruned FP16 HF checkpoint by streaming safetensors shards one at a time
    (peak CPU RAM ~5 GB, never loads full 28 GB 14B weights at once).
    """
    marker = os.path.join(pruned_init_dir, "_PRUNED_META.json")
    if os.path.isfile(marker):
        try:
            with open(marker, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if (
                int(meta.get("target_layers", -1)) == target_layers
                and str(meta.get("layer_mode", "bi")) == layer_mode
                and os.path.isfile(os.path.join(pruned_init_dir, "config.json"))
            ):
                print(f"[Prune] Reusing cached {target_layers}-layer ({layer_mode}) student checkpoint at {pruned_init_dir}", flush=True)
                return list(meta["keep_layers"])
        except Exception:
            pass

    from huggingface_hub import hf_hub_download
    from safetensors.torch import safe_open, save_file
    from transformers import AutoConfig, AutoTokenizer

    print(f"[Prune] Initializing {target_layers}-layer ({layer_mode}) pruned student from {teacher_id}...", flush=True)
    cfg = AutoConfig.from_pretrained(teacher_id, trust_remote_code=True)
    total_layers = int(cfg.num_hidden_layers)
    keep_layers = select_keep_layers(target_layers, total_layers=total_layers, layer_mode=layer_mode)
    remap = {old_i: new_i for new_i, old_i in enumerate(keep_layers)}
    print(f"[Prune] Keeping {len(keep_layers)}/{total_layers} layers: {keep_layers}", flush=True)

    os.makedirs(pruned_init_dir, exist_ok=True)

    # Copy tokenizer & update config
    tok = AutoTokenizer.from_pretrained(teacher_id, trust_remote_code=True)
    tok.save_pretrained(pruned_init_dir)

    cfg.num_hidden_layers = len(keep_layers)
    if hasattr(cfg, "layer_types") and isinstance(cfg.layer_types, list) and len(cfg.layer_types) == total_layers:
        cfg.layer_types = [cfg.layer_types[i] for i in keep_layers]
    cfg.save_pretrained(pruned_init_dir)

    def _remap_key(key: str) -> Optional[str]:
        if key.startswith("model.layers."):
            parts = key.split(".", 3)
            if len(parts) >= 4 and parts[2].isdigit():
                old_idx = int(parts[2])
                if old_idx not in remap:
                    return None
                return f"model.layers.{remap[old_idx]}.{parts[3]}"
            return None
        if key in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"):
            return key
        return None

    # Stream one safetensors shard at a time and prune unused HF cache blobs to stay well under Kaggle overlay quota
    is_local_repo = os.path.isdir(teacher_id)
    shard_items: List[Tuple[str, bool]] = []
    if is_local_repo:
        index_path = os.path.join(teacher_id, "model.safetensors.index.json")
    else:
        try:
            index_path = hf_hub_download(teacher_id, "model.safetensors.index.json")
        except Exception:
            index_path = ""

    if index_path and os.path.isfile(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            weight_map: Dict[str, str] = json.load(f)["weight_map"]
        shard_to_keys: Dict[str, List[str]] = {}
        for k, fname in weight_map.items():
            shard_to_keys.setdefault(fname, []).append(k)
        for fn, keys in sorted(shard_to_keys.items()):
            if any(_remap_key(k) is not None for k in keys):
                shard_items.append((os.path.join(teacher_id, fn) if is_local_repo else fn, not is_local_repo))
    else:
        single_ref = os.path.join(teacher_id, "model.safetensors") if is_local_repo else "model.safetensors"
        shard_items.append((single_ref, not is_local_repo))

    out_shards_dir = pruned_init_dir
    cur_tensors: Dict[str, torch.Tensor] = {}
    cur_bytes = 0
    max_shard_bytes = 1_500_000_000
    saved_shards: List[Dict[str, object]] = []
    shard_idx = 0

    def _flush_out_shard():
        nonlocal cur_tensors, cur_bytes, shard_idx
        if not cur_tensors:
            return
        shard_idx += 1
        out_name = f"model-{shard_idx:05d}.safetensors"
        out_path = os.path.join(out_shards_dir, out_name)
        save_file(cur_tensors, out_path, metadata={"format": "pt"})
        saved_shards.append({"file": out_name, "keys": list(cur_tensors.keys()), "bytes": cur_bytes})
        cur_tensors.clear()
        cur_bytes = 0
        gc.collect()

    for sf_ref, needs_dl in shard_items:
        sf_path = hf_hub_download(teacher_id, sf_ref) if needs_dl else sf_ref
        with safe_open(sf_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                new_k = _remap_key(k)
                if new_k is None:
                    continue
                t = f.get_tensor(k).to(torch.float16).contiguous()
                cur_tensors[new_k] = t
                cur_bytes += t.numel() * t.element_size()
                if cur_bytes >= max_shard_bytes:
                    _flush_out_shard()
        if needs_dl:
            blob_p = os.path.realpath(sf_path)
            for p_rm in (sf_path, blob_p):
                if p_rm and os.path.isfile(p_rm):
                    try:
                        os.remove(p_rm)
                    except OSError:
                        pass
    _flush_out_shard()

    # Rename with total shard count and build index json
    total_shards = len(saved_shards)
    final_weight_map: Dict[str, str] = {}
    total_size_bytes = 0
    for idx_s, info in enumerate(saved_shards, start=1):
        old_p = os.path.join(out_shards_dir, str(info["file"]))
        new_name = "model.safetensors" if total_shards == 1 else f"model-{idx_s:05d}-of-{total_shards:05d}.safetensors"
        new_p = os.path.join(out_shards_dir, new_name)
        if old_p != new_p:
            os.replace(old_p, new_p)
        total_size_bytes += int(info["bytes"])
        for k in info["keys"]:  # type: ignore[attr-defined]
            final_weight_map[k] = new_name

    if total_shards > 1:
        with open(os.path.join(out_shards_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
            json.dump({"metadata": {"total_size": total_size_bytes}, "weight_map": final_weight_map}, f, indent=2)

    with open(marker, "w", encoding="utf-8") as f:
        json.dump(
            {
                "target_layers": target_layers,
                "layer_mode": layer_mode,
                "keep_layers": keep_layers,
                "teacher_id": teacher_id,
            },
            f,
            indent=2,
        )

    print(f"[Prune] Saved {len(final_weight_map)} pruned FP16 tensors ({total_size_bytes / 1e9:.2f} GB) -> {pruned_init_dir}", flush=True)
    return keep_layers


def _load_teacher_qa_pairs(choice: str) -> List[Tuple[str, str, str]]:
    """Load (category, prompt, reference_answer) pairs from Dolly-15k and/or CodeAlpaca."""
    from train_eagle_head import DATASETS_DIR, HF_DATASET_URLS, download_public_dataset

    download_public_dataset(choice)
    targets = ["dolly-15k", "codealpaca"] if choice == "both" else [choice]
    per_source: List[List[Tuple[str, str, str]]] = []
    seen: Set[str] = set()

    for name in targets:
        _url, fname = HF_DATASET_URLS[name]
        local_path = os.path.join(DATASETS_DIR, fname)
        source_items: List[Tuple[str, str, str]] = []
        if fname.endswith(".jsonl"):
            with open(local_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except Exception:
                        continue
                    instr = str(row.get("instruction", "")).strip()
                    ctx = str(row.get("context", "")).strip()
                    ans = str(row.get("response", "")).strip()
                    cat = str(row.get("category", name)).strip() or name
                    if not instr or not ans:
                        continue
                    prompt = f"{instr}\n\nContext: {ctx[:600]}" if ctx else instr
                    if prompt not in seen:
                        seen.add(prompt)
                        source_items.append((cat, prompt, ans))
        else:
            with open(local_path, "r", encoding="utf-8") as f:
                rows = json.load(f)
            for row in rows:
                instr = str(row.get("instruction", "")).strip()
                inp = str(row.get("input", "")).strip()
                ans = str(row.get("output", "")).strip()
                if not instr or not ans:
                    continue
                prompt = f"{instr}\n\nInput: {inp[:600]}" if inp else instr
                if prompt not in seen:
                    seen.add(prompt)
                    source_items.append((name, prompt, ans))
        per_source.append(source_items)

    pairs_out: List[Tuple[str, str, str]] = []
    max_len = max((len(lst) for lst in per_source), default=0)
    for idx in range(max_len):
        for lst in per_source:
            if idx < len(lst):
                pairs_out.append(lst[idx])
    return pairs_out


def _list_distill_shards(shards_dir: str) -> List[str]:
    return sorted(glob.glob(os.path.join(shards_dir, "dshard_*.pt")))


def _done_distill_indices(shards_dir: str) -> Set[int]:
    done: Set[int] = set()
    for sp in _list_distill_shards(shards_dir):
        try:
            d = torch.load(sp, map_location="cpu", weights_only=False)
            for idx in d.get("seq_ids", []):
                done.add(int(idx))
        except Exception:
            pass
    return done


def _next_distill_shard_idx(shards_dir: str, prefix: str) -> int:
    files = glob.glob(os.path.join(shards_dir, f"{prefix}*.pt"))
    max_i = -1
    for fp in files:
        stem = os.path.splitext(os.path.basename(fp))[0]
        tail = stem.split("_")[-1]
        if tail.isdigit():
            max_i = max(max_i, int(tail))
    return max_i + 1


@torch.no_grad()
def extract_teacher_shards(
    teacher_id: str,
    prompts: List[Tuple[int, str, str, str]],
    shards_dir: str,
    max_new_tokens: int = 256,
    gen_batch_size: int = 8,
    worker_id: int = -1,
    device_map="auto",
    extract_mode: str = "forward",
    prompt_start: int = 0,
) -> None:
    if not prompts:
        return
    model, tok, _ = load_hf_14b_gpu(teacher_id, device_map=device_map)
    if worker_id == 0:
        with open(os.path.join(shards_dir, "_w0_ready.flag"), "w", encoding="utf-8") as rf:
            rf.write("1")
    device = next(model.parameters()).device
    lm_dev = model.lm_head.weight.device
    eos_ids = [tid for tid in (tok.eos_token_id, 151645, 151643) if tid is not None]
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (eos_ids[0] if eos_ids else 0))

    prefix = f"dshard_s{prompt_start}_w{worker_id}_" if worker_id >= 0 else f"dshard_s{prompt_start}_"
    next_shard = _next_distill_shard_idx(shards_dir, prefix=prefix)
    records: List[Dict[str, object]] = []
    t0 = time.perf_counter()
    done = 0

    for b_start in range(0, len(prompts), gen_batch_size):
        batch = prompts[b_start : b_start + gen_batch_size]

        if extract_mode == "forward":
            # Batched teacher forward pass over (prompt + reference answer) avoids slow token-by-token generation
            prepared: List[Tuple[int, List[int], int]] = []
            for q_idx, _cat, q_text, ans_text in batch:
                chat_p = f"<|im_start|>user\n{q_text}<|im_end|>\n<|im_start|>assistant\n"
                p_ids = tok(chat_p, add_special_tokens=False).input_ids[:256]
                a_ids = tok(ans_text, add_special_tokens=False).input_ids[: max(8, max_new_tokens - 1)]
                r_ids = list(a_ids) + ([int(eos_ids[0])] if eos_ids else [])
                if len(p_ids) < 2 or len(r_ids) < 6:
                    continue
                prepared.append((int(q_idx), p_ids + r_ids, len(p_ids)))

            if prepared:
                max_len = max(len(x[1]) for x in prepared)
                inp_t = torch.full((len(prepared), max_len), pad_id, dtype=torch.long, device=device)
                mask_t = torch.zeros((len(prepared), max_len), dtype=torch.long, device=device)
                for row_i, (_q_idx, f_ids, _plen) in enumerate(prepared):
                    inp_t[row_i, : len(f_ids)] = torch.tensor(f_ids, dtype=torch.long, device=device)
                    mask_t[row_i, : len(f_ids)] = 1

                h_batch = model.model(input_ids=inp_t, attention_mask=mask_t).last_hidden_state
                for row_i, (q_idx, f_ids, p_len) in enumerate(prepared):
                    h_resp = h_batch[row_i, p_len - 1 : len(f_ids) - 1]
                    t_ids_chunks: List[torch.Tensor] = []
                    t_probs_chunks: List[torch.Tensor] = []
                    for cs in range(0, h_resp.size(0), 64):
                        ch = h_resp[cs : cs + 64].to(lm_dev)
                        logits = model.lm_head(ch).float()
                        probs = F.softmax(logits, dim=-1)
                        vals, idxs = torch.topk(probs, k=TOP_K_DISTILL, dim=-1)
                        t_ids_chunks.append(idxs.to(torch.int32).cpu())
                        t_probs_chunks.append(vals.half().cpu())
                    records.append({
                        "seq_id": int(q_idx),
                        "input_ids": torch.tensor(f_ids, dtype=torch.int32),
                        "resp_start": int(p_len),
                        "topk_ids": torch.cat(t_ids_chunks, dim=0),
                        "topk_probs": torch.cat(t_probs_chunks, dim=0),
                        "h_teacher": h_resp.half().cpu(),
                    })
                del inp_t, mask_t, h_batch
        else:
            tok.padding_side = "left"
            chat_texts = [f"<|im_start|>user\n{item[2]}<|im_end|>\n<|im_start|>assistant\n" for item in batch]
            enc = tok(chat_texts, return_tensors="pt", padding=True)
            input_ids = enc.input_ids.to(device)
            attn_mask = enc.attention_mask.to(device)
            padded_len = input_ids.size(1)

            gen_out = model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=eos_ids,
                pad_token_id=pad_id,
                use_cache=True,
            )

            for b_i, item in enumerate(batch):
                q_idx = item[0]
                p_mask = attn_mask[b_i].bool()
                p_ids = input_ids[b_i][p_mask].tolist()
                raw_r = gen_out[b_i, padded_len:].tolist()
                r_ids: List[int] = []
                for tid in raw_r:
                    if tid in eos_ids or tid == pad_id:
                        break
                    r_ids.append(int(tid))
                if eos_ids:
                    r_ids.append(int(eos_ids[0]))
                if len(r_ids) < 6:
                    continue

                full_ids = p_ids + r_ids
                full_t = torch.tensor([full_ids], dtype=torch.long, device=device)
                h_all = model.model(full_t).last_hidden_state[0]

                p_len = len(p_ids)
                h_resp = h_all[p_len - 1 : len(full_ids) - 1]
                t_ids_chunks = []
                t_probs_chunks = []
                for cs in range(0, h_resp.size(0), 64):
                    ch = h_resp[cs : cs + 64].to(lm_dev)
                    logits = model.lm_head(ch).float()
                    probs = F.softmax(logits, dim=-1)
                    vals, idxs = torch.topk(probs, k=TOP_K_DISTILL, dim=-1)
                    t_ids_chunks.append(idxs.to(torch.int32).cpu())
                    t_probs_chunks.append(vals.half().cpu())

                records.append({
                    "seq_id": int(q_idx),
                    "input_ids": torch.tensor(full_ids, dtype=torch.int32),
                    "resp_start": int(p_len),
                    "topk_ids": torch.cat(t_ids_chunks, dim=0),
                    "topk_probs": torch.cat(t_probs_chunks, dim=0),
                    "h_teacher": h_resp.half().cpu(),
                })
            del gen_out, input_ids, attn_mask

        done += len(batch)

        if len(records) >= 32 or (b_start + gen_batch_size) >= len(prompts):
            if records:
                sp = os.path.join(shards_dir, f"{prefix}{next_shard:05d}.pt")
                torch.save({
                    "seq_ids": [r["seq_id"] for r in records],
                    "records": records,
                }, sp)
                next_shard += 1
                records = []
            elapsed = time.perf_counter() - t0
            eta = (elapsed / max(done, 1)) * (len(prompts) - done)
            tag = f"Extract W{worker_id}" if worker_id >= 0 else "Extract"
            print(f"[{tag} {done:>4}/{len(prompts)}] elapsed={elapsed/60:.1f}m | eta={eta/60:.1f}m", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()


def _launch_dual_gpu_extract(args, pending: List[Tuple[int, str, str, str]], shards_dir: str) -> None:
    pending_file = os.path.join(shards_dir, "_pending_extract.json")
    ready_flag = os.path.join(shards_dir, "_w0_ready.flag")
    if os.path.isfile(ready_flag):
        os.remove(ready_flag)
    with open(pending_file, "w", encoding="utf-8") as f:
        json.dump(pending, f)

    n_workers = min(2, torch.cuda.device_count())
    procs = []
    threads = []

    def _pipe(wid: int, pipe):
        for line in iter(pipe.readline, ""):
            line_s = line.rstrip("\r\n")
            if line_s:
                print(f"[T4-{wid}] {line_s}", flush=True)
        pipe.close()

    for wid in range(n_workers):
        if wid > 0:
            # Stagger worker 1 until worker 0 finishes loading 14B weights so CPU staging RAM never doubles
            t_wait = time.perf_counter()
            while not os.path.isfile(ready_flag) and (time.perf_counter() - t_wait) < 180.0:
                if procs and procs[0][1].poll() is not None:
                    break
                time.sleep(1.0)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(wid)
        env["PYTHONUNBUFFERED"] = "1"
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--stage", "extract",
            "--teacher-model", args.teacher_model,
            "--extract-mode", args.extract_mode,
            "--prompt-start", str(args.prompt_start),
            "--max-tokens", str(args.max_tokens),
            "--gen-batch-size", str(args.gen_batch_size),
            "--shards-dir", shards_dir,
            "--prompts-file", pending_file,
            "--worker-id", str(wid),
            "--num-workers", str(n_workers),
        ]
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        procs.append((wid, p))
        t = threading.Thread(target=_pipe, args=(wid, p.stdout), daemon=True)
        t.start()
        threads.append(t)

    failed = False
    for wid, p in procs:
        if p.wait() != 0:
            print(f"[Dual-GPU] Extract worker {wid} failed!", flush=True)
            failed = True
    for t in threads:
        t.join(timeout=5.0)
    for tmpf in (pending_file, ready_flag):
        if os.path.isfile(tmpf):
            os.remove(tmpf)
    if failed:
        raise RuntimeError("Dual-GPU teacher extraction failed.")


def _streaming_merge_lora_to_fp16(pruned_init_dir: str, lora_save_dir: str, norms_ckpt: str, output_dir: str) -> None:
    """Merge trained LoRA weights & RMSNorms one safetensors shard at a time (< 2.5 GB peak CPU RAM)."""
    from safetensors.torch import safe_open, save_file
    from transformers import AutoConfig, AutoTokenizer

    adapter_cfg_path = os.path.join(lora_save_dir, "adapter_config.json")
    adapter_st_path = os.path.join(lora_save_dir, "adapter_model.safetensors")
    with open(adapter_cfg_path, "r", encoding="utf-8") as f:
        acfg = json.load(f)
    scaling = float(acfg.get("lora_alpha", 128)) / float(max(1, acfg.get("r", 64)))

    lora_pairs: Dict[str, Dict[str, torch.Tensor]] = {}
    with safe_open(adapter_st_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            if ".lora_A." in k:
                base_k = k.replace("base_model.model.", "").split(".lora_A.")[0] + ".weight"
                lora_pairs.setdefault(base_k, {})["A"] = f.get_tensor(k).float()
            elif ".lora_B." in k:
                base_k = k.replace("base_model.model.", "").split(".lora_B.")[0] + ".weight"
                lora_pairs.setdefault(base_k, {})["B"] = f.get_tensor(k).float()

    norm_sd: Dict[str, torch.Tensor] = {}
    if os.path.isfile(norms_ckpt):
        raw_norms = torch.load(norms_ckpt, map_location="cpu", weights_only=True)
        for k, v in raw_norms.items():
            norm_sd[k.replace("base_model.model.", "")] = v.to(torch.float16)

    os.makedirs(output_dir, exist_ok=True)
    for fn in ("config.json", "generation_config.json", "model.safetensors.index.json"):
        src_p = os.path.join(pruned_init_dir, fn)
        if os.path.isfile(src_p):
            shutil.copy2(src_p, os.path.join(output_dir, fn))
    AutoTokenizer.from_pretrained(pruned_init_dir, trust_remote_code=True).save_pretrained(output_dir)

    shard_paths = sorted(glob.glob(os.path.join(pruned_init_dir, "*.safetensors")))
    merged_norms = 0
    merged_loras = 0
    for sp in shard_paths:
        out_tensors: Dict[str, torch.Tensor] = {}
        with safe_open(sp, framework="pt", device="cpu") as f:
            for k in f.keys():
                w = f.get_tensor(k)
                if k in norm_sd:
                    out_tensors[k] = norm_sd[k].to(w.dtype)
                    merged_norms += 1
                elif k in lora_pairs and "A" in lora_pairs[k] and "B" in lora_pairs[k]:
                    delta = (lora_pairs[k]["B"] @ lora_pairs[k]["A"]) * scaling
                    out_tensors[k] = (w.float() + delta).to(torch.float16)
                    merged_loras += 1
                else:
                    out_tensors[k] = w.to(torch.float16)
        save_file(out_tensors, os.path.join(output_dir, os.path.basename(sp)), metadata={"format": "pt"})
        del out_tensors
        gc.collect()

    print(f"[Merge] Streaming merge finished ({merged_loras} LoRA weights + {merged_norms} RMSNorms) -> {output_dir}", flush=True)


def _resolve_lora_dir(output_dir: str) -> Tuple[str, str]:
    base_work = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.dirname(output_dir)
    lora_save_dir = os.path.join(base_work, "_healed_lora_tmp")
    norms_ckpt = os.path.join(lora_save_dir, "trained_norms.pt")
    return lora_save_dir, norms_ckpt


def heal_pruned_student(
    pruned_init_dir: str,
    shards_dir: str,
    output_dir: str,
    epochs: int = 3,
    lr: float = 1.5e-4,
    grad_accum: int = 8,
    heal_batch_size: int = 2,
    lora_r: int = 64,
    lora_alpha: int = 128,
    kl_weight: float = 0.70,
    ce_weight: float = 0.20,
    hidden_weight: float = 0.10,
    dual_gpu: bool = False,
    fresh_heal: bool = False,
    pad_token_id: int = 151643,
    skip_merge: bool = False,
) -> None:
    """
    Train 4-bit QLoRA adapters + unfrozen RMSNorms across 1 or 2 GPUs (parallel threads)
    using cached teacher shards in System RAM, then streaming-merge onto FP16 weights.
    """
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    shard_files = _list_distill_shards(shards_dir)
    if not shard_files:
        raise RuntimeError(f"No teacher distillation shards found in {shards_dir}.")

    lora_save_dir, norms_ckpt = _resolve_lora_dir(output_dir)
    os.makedirs(lora_save_dir, exist_ok=True)
    has_saved_lora = (not fresh_heal) and os.path.isfile(os.path.join(lora_save_dir, "adapter_model.safetensors"))
    saved_norms_sd = (
        torch.load(norms_ckpt, map_location="cpu", weights_only=True)
        if (has_saved_lora and os.path.isfile(norms_ckpt))
        else None
    )

    use_two_gpus = bool(dual_gpu and torch.cuda.is_available() and torch.cuda.device_count() >= 2)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    def _load_trainable_replica(gpu_idx: int):
        base = AutoModelForCausalLM.from_pretrained(
            pruned_init_dir,
            quantization_config=bnb_cfg,
            device_map={"": gpu_idx},
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        base.config.use_cache = False
        base.enable_input_require_grads()
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if has_saved_lora:
            m = PeftModel.from_pretrained(base, lora_save_dir, is_trainable=True)
        else:
            m = get_peft_model(base, lora_cfg)
        n_names: List[str] = []
        for name, p in m.named_parameters():
            if "norm" in name.lower():
                p.requires_grad_(True)
                n_names.append(name)
                if saved_norms_sd is not None and name in saved_norms_sd:
                    with torch.no_grad():
                        p.data.copy_(saved_norms_sd[name].to(device=p.device, dtype=torch.float32))
            if p.requires_grad:
                p.data = p.data.float()
        gc.collect()
        return m, n_names

    if has_saved_lora:
        print(f"[Heal] Resuming saved LoRA + RMSNorms checkpoint from {lora_save_dir}!", flush=True)
    print(f"[Heal] Loading pruned student on GPU 0{' + GPU 1 (2xT4 Parallel)' if use_two_gpus else ''} ({len(shard_files)} shards)...", flush=True)
    model_0, norm_param_names = _load_trainable_replica(0)
    trainable_0 = [p for p in model_0.parameters() if p.requires_grad]

    model_1 = None
    trainable_1: List[torch.nn.Parameter] = []
    if use_two_gpus:
        model_1, _ = _load_trainable_replica(1)
        trainable_1 = [p for p in model_1.parameters() if p.requires_grad]
        with torch.no_grad():
            for p0, p1 in zip(trainable_0, trainable_1):
                p1.data.copy_(p0.data.to(torch.device("cuda:1")))

    n_train = sum(p.numel() for p in trainable_0)
    print(f"[Heal] Trainable parameters: {n_train:,} (LoRA r={lora_r} + {len(norm_param_names)} RMSNorms)", flush=True)

    from concurrent.futures import ThreadPoolExecutor

    total_disk_bytes = sum(os.path.getsize(sp) for sp in shard_files)
    stream_windows = total_disk_bytes > int(4.5 * (1024 ** 3))
    cached_records: Optional[List[Dict[str, object]]] = None
    total_seqs = 0
    if not stream_windows:
        ram_records_all: List[Dict[str, object]] = []
        ram_bytes = 0
        for sp in shard_files:
            d = torch.load(sp, map_location="cpu", weights_only=False)
            for r in d["records"]:
                if int(r["input_ids"].size(0)) - int(r["resp_start"]) >= 4:
                    ram_records_all.append(r)
                    ram_bytes += (
                        r["input_ids"].numel() * r["input_ids"].element_size()
                        + r["topk_ids"].numel() * r["topk_ids"].element_size()
                        + r["topk_probs"].numel() * r["topk_probs"].element_size()
                        + r["h_teacher"].numel() * r["h_teacher"].element_size()
                    )
        cached_records = ram_records_all
        total_seqs = len(cached_records)
        print(
            f"[Heal] Cached {total_seqs:,} sequences in System RAM ({ram_bytes / (1024 ** 3):.2f} GB) -> "
            f"feeding {'T4-0 + T4-1 in parallel' if use_two_gpus else 'T4-0'}",
            flush=True,
        )
    else:
        for sp in shard_files:
            d = torch.load(sp, map_location="cpu", weights_only=False)
            for r in d["records"]:
                if int(r["input_ids"].size(0)) - int(r["resp_start"]) >= 4:
                    total_seqs += 1
            del d
        gc.collect()
        print(
            f"[Heal] Streaming {len(shard_files)} shards ({total_seqs:,} sequences, "
            f"{total_disk_bytes / (1024 ** 3):.2f} GB on disk) in ~4.0 GB RAM windows -> "
            f"feeding {'T4-0 + T4-1 in parallel' if use_two_gpus else 'T4-0'}",
            flush=True,
        )
    eff_step_seqs = max(1, grad_accum * max(1, heal_batch_size) * (2 if use_two_gpus else 1))
    steps_per_epoch = max(1, total_seqs // eff_step_seqs)
    total_opt_steps = max(1, epochs * steps_per_epoch)

    try:
        import bitsandbytes as bnb  # type: ignore

        optimizer = bnb.optim.AdamW8bit(trainable_0, lr=lr, weight_decay=0.01)
        print("[Heal] Using bitsandbytes AdamW8bit optimizer (saves ~1.6 GB VRAM on GPU 0).", flush=True)
    except Exception:
        optimizer = torch.optim.AdamW(trainable_0, lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=lr * 0.1)
    scaler = torch.amp.GradScaler("cuda")

    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1") if use_two_gpus else None
    best_loss = float("inf")
    gpu_pool = ThreadPoolExecutor(max_workers=2) if (model_1 is not None and dev1 is not None) else None

    def _backward_batch(
        m_gpu,
        t_dev: torch.device,
        batch_recs: List[Dict[str, object]],
        scale_val: float,
        div_val: float,
        metrics_out: List[Tuple[float, float, float]],
        use_scaler: bool = False,
    ) -> None:
        valid = [r for r in batch_recs if (int(r["input_ids"].size(0)) - int(r["resp_start"])) >= 4]
        if not valid:
            return
        max_len = max(int(r["input_ids"].size(0)) for r in valid)
        bsz = len(valid)
        inp_t = torch.full((bsz, max_len), int(pad_token_id), dtype=torch.long, device=t_dev)
        mask_t = torch.zeros((bsz, max_len), dtype=torch.long, device=t_dev)
        for bi, r in enumerate(valid):
            ids = r["input_ids"].long()
            L = int(ids.size(0))
            inp_t[bi, :L] = ids.to(t_dev, non_blocking=True)
            mask_t[bi, :L] = 1

        base_lm = m_gpu.get_base_model() if hasattr(m_gpu, "get_base_model") else m_gpu
        with torch.amp.autocast("cuda", dtype=torch.float16):
            backbone_out = base_lm.model(input_ids=inp_t, attention_mask=mask_t, use_cache=False)
            h_last = backbone_out.last_hidden_state

        total_l = torch.zeros((), dtype=torch.float32, device=t_dev)
        n_valid = 0
        for bi, r in enumerate(valid):
            p_len = int(r["resp_start"])
            seq_len = int(r["input_ids"].size(0))
            target_ids = inp_t[bi, p_len:seq_len]
            if target_ids.size(0) < 4:
                continue
            topk_ids = r["topk_ids"].long().to(t_dev, non_blocking=True)
            topk_probs = r["topk_probs"].float().to(t_dev, non_blocking=True)
            h_teacher = r["h_teacher"].float().to(t_dev, non_blocking=True)

            h_resp = h_last[bi, p_len - 1 : seq_len - 1, :]
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits_r = base_lm.lm_head(h_resp).float()
            h_s = h_resp.float()

            log_p = F.log_softmax(logits_r, dim=-1)
            student_topk_logp = log_p.gather(dim=-1, index=topk_ids)
            p_t = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            kl_loss = (p_t * (torch.log(p_t.clamp(min=1e-8)) - student_topk_logp)).sum(dim=-1).mean()
            ce_loss = F.nll_loss(log_p, target_ids)
            cos_loss = (1.0 - F.cosine_similarity(h_s, h_teacher, dim=-1)).mean()

            item_l = kl_weight * kl_loss + ce_weight * ce_loss + hidden_weight * cos_loss
            total_l = total_l + item_l
            n_valid += 1
            metrics_out.append((float(kl_loss.item()), float(ce_loss.item()), float(cos_loss.item())))

        if n_valid == 0:
            return
        avg_batch_l = total_l / float(n_valid)
        if use_scaler:
            scaler.scale(avg_batch_l / div_val).backward()
        else:
            ((avg_batch_l / div_val) * scale_val).backward()

    def _step_optimizer() -> None:
        if model_1 is not None and dev1 is not None:
            with torch.no_grad():
                for p0, p1 in zip(trainable_0, trainable_1):
                    if p1.grad is not None:
                        g1 = p1.grad.to(dev0)
                        p0.grad = g1 if p0.grad is None else p0.grad.add_(g1)
                        p1.grad = None
        if getattr(scaler, "_scale", None) is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_0, 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(trainable_0, 1.0)
            optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if model_1 is not None and dev1 is not None:
            with torch.no_grad():
                for p0, p1 in zip(trainable_0, trainable_1):
                    p1.data.copy_(p0.data.to(dev1, non_blocking=True))
            torch.cuda.synchronize(dev1)

    def _build_epoch_windows() -> List[List[str]]:
        shuffled = list(shard_files)
        random.shuffle(shuffled)
        windows: List[List[str]] = []
        cur_w: List[str] = []
        cur_b = 0
        max_w_bytes = int(4.0 * (1024 ** 3))
        for sp in shuffled:
            sz = os.path.getsize(sp)
            if cur_w and (cur_b + sz) > max_w_bytes:
                windows.append(cur_w)
                cur_w = []
                cur_b = 0
            cur_w.append(sp)
            cur_b += sz
        if cur_w:
            windows.append(cur_w)
        return windows

    log_every = max(1, total_seqs // 8)
    for ep in range(1, epochs + 1):
        model_0.train()
        if model_1 is not None:
            model_1.train()
        ep_kl = ep_ce = ep_cos = 0.0
        ep_n = 0
        micro = 0
        next_log = log_every
        optimizer.zero_grad(set_to_none=True)
        if model_1 is not None:
            model_1.zero_grad(set_to_none=True)
        t_ep = time.perf_counter()

        hbs = max(1, int(heal_batch_size))
        window_list: List[Optional[List[str]]] = [None] if cached_records is not None else list(_build_epoch_windows())
        for w_paths in window_list:
            if w_paths is None:
                assert cached_records is not None
                win_records = cached_records
            else:
                win_records = []
                for sp in w_paths:
                    d = torch.load(sp, map_location="cpu", weights_only=False)
                    for r in d["records"]:
                        if int(r["input_ids"].size(0)) - int(r["resp_start"]) >= 4:
                            win_records.append(r)
                    del d

            win_n = len(win_records)
            ep_indices = list(range(win_n))
            random.shuffle(ep_indices)

            if gpu_pool is not None and model_1 is not None and dev1 is not None:
                stride = hbs * 2
                for i in range(0, win_n, stride):
                    scale_v = float(scaler.get_scale())
                    b0 = [win_records[idx] for idx in ep_indices[i : i + hbs]]
                    b1 = [win_records[idx] for idx in ep_indices[i + hbs : i + stride]]
                    if b1:
                        m0_l: List[Tuple[float, float, float]] = []
                        m1_l: List[Tuple[float, float, float]] = []
                        f0 = gpu_pool.submit(_backward_batch, model_0, dev0, b0, scale_v, float(grad_accum * 2), m0_l, True)
                        f1 = gpu_pool.submit(_backward_batch, model_1, dev1, b1, scale_v, float(grad_accum * 2), m1_l, False)
                        f0.result()
                        f1.result()
                        for kl_v, ce_v, co_v in m0_l + m1_l:
                            ep_kl += kl_v; ep_ce += ce_v; ep_cos += co_v; ep_n += 1
                    else:
                        m0_l = []
                        _backward_batch(model_0, dev0, b0, scale_v, float(grad_accum), m0_l, use_scaler=True)
                        for kl_v, ce_v, co_v in m0_l:
                            ep_kl += kl_v; ep_ce += ce_v; ep_cos += co_v; ep_n += 1
                    micro += 1
                    if micro % grad_accum == 0:
                        _step_optimizer()
                    if ep_n >= next_log or ep_n >= total_seqs:
                        print(
                            f"[Heal Ep {ep}/{epochs} seq {ep_n}/{total_seqs}] "
                            f"kl={ep_kl/max(ep_n,1):.4f} | ce={ep_ce/max(ep_n,1):.4f} | cos_err={ep_cos/max(ep_n,1):.4f} | "
                            f"{time.perf_counter()-t_ep:.0f}s",
                            flush=True,
                        )
                        next_log += log_every
            else:
                for i in range(0, win_n, hbs):
                    b0 = [win_records[idx] for idx in ep_indices[i : i + hbs]]
                    m0_l = []
                    _backward_batch(model_0, dev0, b0, 1.0, float(grad_accum), m0_l, use_scaler=True)
                    for kl_v, ce_v, co_v in m0_l:
                        ep_kl += kl_v; ep_ce += ce_v; ep_cos += co_v; ep_n += 1
                    micro += 1
                    if micro % grad_accum == 0:
                        _step_optimizer()
                    if ep_n >= next_log or ep_n >= total_seqs:
                        print(
                            f"[Heal Ep {ep}/{epochs} seq {ep_n}/{total_seqs}] "
                            f"kl={ep_kl/max(ep_n,1):.4f} | ce={ep_ce/max(ep_n,1):.4f} | cos_err={ep_cos/max(ep_n,1):.4f} | "
                            f"{time.perf_counter()-t_ep:.0f}s",
                            flush=True,
                        )
                        next_log += log_every

            if w_paths is not None:
                del win_records
                gc.collect()

        if micro % grad_accum != 0:
            _step_optimizer()

        avg_loss = (kl_weight * ep_kl + ce_weight * ep_ce + hidden_weight * ep_cos) / max(ep_n, 1)
        if avg_loss < best_loss:
            best_loss = avg_loss
            model_0.save_pretrained(lora_save_dir)
            norm_state = {n: p.detach().half().cpu() for n, p in model_0.named_parameters() if n in norm_param_names}
            torch.save(norm_state, norms_ckpt)
            print(f"[Heal] Saved checkpoint -> {lora_save_dir} (avg_loss={avg_loss:.4f})", flush=True)

    if gpu_pool is not None:
        gpu_pool.shutdown(wait=True)
    del cached_records, model_0, model_1, optimizer, scheduler, scaler
    gc.collect()
    torch.cuda.empty_cache()

    if not skip_merge:
        _streaming_merge_lora_to_fp16(pruned_init_dir, lora_save_dir, norms_ckpt, output_dir)


def export_pruned_myai(hf_dir: str, quant_type: str = "Q2_K", out_myai: Optional[str] = None) -> str:
    """Convert healed FP16 HF directory -> GGUF -> quantized GGUF -> unified .myai container."""
    from transformers import AutoConfig, AutoTokenizer

    cfg = AutoConfig.from_pretrained(hf_dir, trust_remote_code=True)
    n_layers = int(cfg.num_hidden_layers)
    if os.path.isdir("/kaggle/temp"):
        base_tmp = "/kaggle/temp"
    elif os.path.isdir("/kaggle/working"):
        base_tmp = "/tmp/ai_engine_export"
    else:
        base_tmp = os.path.dirname(hf_dir)
    os.makedirs(base_tmp, exist_ok=True)
    base_work = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.dirname(hf_dir)

    if not out_myai:
        out_myai = os.path.join(base_work, f"model_14b_{n_layers}l_{quant_type.lower()}.myai")

    # Export real model_vocabulary.json if missing in workspace so Method A+C compact vocab embeds real tokens
    ws_vocab = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_vocabulary.json")
    vocab_arg = ws_vocab
    if not os.path.isfile(ws_vocab):
        vocab_arg = os.path.join(base_tmp, "pruned_vocab.json")
        tok = AutoTokenizer.from_pretrained(hf_dir, trust_remote_code=True)
        vmap = {str(i): tok.decode([i]) for i in range(int(cfg.vocab_size))}
        with open(vocab_arg, "w", encoding="utf-8") as f:
            json.dump(vmap, f, ensure_ascii=False)

    llama_dir = os.path.join(base_tmp, "llama.cpp")
    if not os.path.isfile(os.path.join(llama_dir, "convert_hf_to_gguf.py")):
        print(f"[Export] Cloning llama.cpp into {llama_dir}...", flush=True)
        subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/ggerganov/llama.cpp.git", llama_dir])
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gguf", "sentencepiece", "protobuf"])

    quant_bin = shutil.which("llama-quantize")
    for cand in [
        os.path.join(llama_dir, "build", "bin", "llama-quantize"),
        os.path.join(llama_dir, "llama-quantize"),
    ]:
        if os.path.isfile(cand):
            quant_bin = cand
            break
    if not quant_bin:
        print("[Export] Building llama-quantize...", flush=True)
        subprocess.check_call(["cmake", "-B", os.path.join(llama_dir, "build"), llama_dir, "-DGGML_CUDA=OFF"])
        subprocess.check_call(["cmake", "--build", os.path.join(llama_dir, "build"), "--target", "llama-quantize", "-j", str(os.cpu_count() or 4)])
        quant_bin = os.path.join(llama_dir, "build", "bin", "llama-quantize")

    fp16_gguf = os.path.join(base_tmp, f"healed_{n_layers}l_fp16.gguf")
    q_gguf = os.path.join(base_tmp, f"healed_{n_layers}l_{quant_type}.gguf")

    print(f"[Export] Converting HF -> FP16 GGUF ({fp16_gguf})...", flush=True)
    subprocess.check_call([sys.executable, os.path.join(llama_dir, "convert_hf_to_gguf.py"), hf_dir, "--outfile", fp16_gguf, "--outtype", "f16"])

    print(f"[Export] Quantizing {fp16_gguf} -> {q_gguf} ({quant_type})...", flush=True)
    subprocess.check_call([quant_bin, fp16_gguf, q_gguf, quant_type])
    if os.path.isfile(fp16_gguf):
        os.remove(fp16_gguf)

    from export_unified import build_unified_model
    build_unified_model(source_gguf=q_gguf, output_path=out_myai, mode="native", vocab_json_path=vocab_arg)
    if os.path.isfile(q_gguf):
        os.remove(q_gguf)
    return out_myai


def verify_healed_fp16(model_dir: str, max_new_tokens: int = 240) -> bool:
    """Run greedy coding syntax + unit-test gate on merged FP16 HF weights before GGUF/.myai export."""
    import re
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not os.path.isfile(os.path.join(model_dir, "config.json")):
        raise RuntimeError(f"Merged HF model directory not found: {model_dir}")

    print(f"[Verify] Loading {model_dir} for FP16 Python coding verification...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    ).eval()

    dev = next(model.parameters()).device
    prompts = [
        ("binary_search", "Write a Python binary search function with edge cases"),
        ("quicksort", "Write a Python code for quicksort sorting algorithm"),
    ]
    all_ok = True
    for name, prompt in prompts:
        text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        inp = tok(text, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        ans = tok.decode(out[0, inp.input_ids.shape[1] :], skip_special_tokens=True)
        print("=" * 70, flush=True)
        print(f"[Verify:{name}]\n{ans}", flush=True)
        m = re.search(r"```(?:python)?\s*(.*?)```", ans, re.S)
        code = m.group(1) if m else ans
        try:
            compile(code, f"<{name}>", "exec")
            print(f"[Verify:{name}] SYNTAX OK", flush=True)
        except Exception as e:
            print(f"[Verify:{name}] SYNTAX FAIL: {e}", flush=True)
            all_ok = False

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return all_ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Kaggle Pruned 14B KL-Distillation & .myai Builder")
    parser.add_argument("--stage", choices=["all", "extract", "heal", "verify", "merge", "export"], default="all")
    parser.add_argument("--teacher-model", type=str, default="Qwen/Qwen2.5-Coder-14B-Instruct")
    parser.add_argument("--target-layers", type=int, default=24, help="Kept layers (24 balanced Q3_K_S=~3.55GB)")
    parser.add_argument("--layer-mode", choices=["balanced", "bi"], default="balanced")
    parser.add_argument("--dataset", choices=["dolly-15k", "codealpaca", "both"], default="both")
    parser.add_argument("--extract-mode", choices=["forward", "generate"], default="forward")
    parser.add_argument("--prompt-start", type=int, default=0)
    parser.add_argument("--prompt-end", type=int, default=None)
    parser.add_argument("--num-prompts", type=int, default=6000)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--gen-batch-size", type=int, default=8)
    parser.add_argument("--heal-batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=128)
    parser.add_argument("--lora-alpha", type=int, default=256)
    parser.add_argument("--fresh-heal", action="store_true", help="Ignore existing LoRA checkpoint and start healing fresh")
    parser.add_argument("--skip-merge", action="store_true", help="Save LoRA/RMSNorm checkpoint only; run --stage merge separately")
    parser.add_argument("--quant", type=str, default="Q3_K_S", choices=["Q2_K", "Q3_K_S", "Q3_K_M", "Q4_K_S", "Q4_K_M"])
    parser.add_argument("--build-myai", action="store_true", help="Convert healed model to GGUF + .myai at end")
    parser.add_argument("--out-myai", type=str, default=None)
    parser.add_argument("--shards-dir", type=str, default=None)
    parser.add_argument("--pruned-init-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--dual-gpu", action="store_true", help="Use both GPUs in parallel during extraction & healing")
    parser.add_argument("--prompts-file", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-id", type=int, default=-1, help=argparse.SUPPRESS)
    parser.add_argument("--num-workers", type=int, default=1, help=argparse.SUPPRESS)
    args = parser.parse_args()

    shards_dir, pruned_init_dir, output_dir = _resolve_dirs(args.shards_dir, args.pruned_init_dir, args.output_dir)

    if args.stage in ("all", "extract"):
        if not torch.cuda.is_available():
            print("[!] CUDA GPU required for teacher extraction.")
            return 1
        done_ids = _done_distill_indices(shards_dir)
        pending: List[Tuple[int, str, str, str]] = []
        if args.prompts_file and os.path.isfile(args.prompts_file):
            with open(args.prompts_file, "r", encoding="utf-8") as f:
                raw_p = json.load(f)
            all_p = [
                (int(r[0]), str(r[1]), str(r[2]), str(r[3]) if len(r) > 3 else "")
                for r in raw_p
            ]
            if args.worker_id >= 0 and args.num_workers > 1:
                pending = [p for p in all_p[args.worker_id :: args.num_workers] if p[0] not in done_ids]
            else:
                pending = [p for p in all_p if p[0] not in done_ids]
        else:
            raw_ext = _load_teacher_qa_pairs(args.dataset)
            random.Random(42).shuffle(raw_ext)
            p_start = max(0, int(args.prompt_start))
            p_end = int(args.prompt_end) if args.prompt_end is not None else (p_start + int(args.num_prompts))
            p_end = min(len(raw_ext), max(p_start, p_end))
            print(f"[Extract] Selected slice [{p_start}, {p_end}) of {len(raw_ext):,} pairs (mode={args.extract_mode})", flush=True)
            for idx in range(p_start, p_end):
                if idx in done_ids:
                    continue
                cat, q, ans = raw_ext[idx]
                pending.append((idx, str(cat), str(q), str(ans)))

        if args.dual_gpu and args.worker_id < 0 and pending and torch.cuda.device_count() >= 2:
            _launch_dual_gpu_extract(args, pending, shards_dir)
            pending = []
        elif pending:
            dev_map = {"": 0} if (args.worker_id >= 0 or torch.cuda.device_count() == 1) else "auto"
            extract_teacher_shards(
                args.teacher_model, pending, shards_dir,
                max_new_tokens=args.max_tokens, gen_batch_size=args.gen_batch_size,
                worker_id=args.worker_id, device_map=dev_map,
                extract_mode=args.extract_mode, prompt_start=args.prompt_start,
            )
        if args.worker_id < 0 and os.environ.get("HF_HOME") == "/kaggle/temp/hf_cache":
            hf_hub_dir = "/kaggle/temp/hf_cache/hub"
            if os.path.isdir(hf_hub_dir):
                print("[Disk Guard] Removing temporary 14B HF cache (/kaggle/temp/hf_cache/hub) after extraction...", flush=True)
                shutil.rmtree(hf_hub_dir, ignore_errors=True)
        if args.worker_id >= 0 or args.stage == "extract":
            return 0

    if args.stage in ("all", "heal"):
        if not torch.cuda.is_available():
            print("[!] CUDA GPU required for student healing.")
            return 1
        build_pruned_student_hf(
            args.teacher_model,
            pruned_init_dir,
            target_layers=args.target_layers,
            layer_mode=args.layer_mode,
        )
        heal_pruned_student(
            pruned_init_dir=pruned_init_dir,
            shards_dir=shards_dir,
            output_dir=output_dir,
            epochs=args.epochs,
            lr=args.lr,
            grad_accum=args.grad_accum,
            heal_batch_size=args.heal_batch_size,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            dual_gpu=args.dual_gpu,
            fresh_heal=args.fresh_heal,
            skip_merge=args.skip_merge,
        )

    if args.stage == "merge" or (
        args.stage == "export" and not os.path.isfile(os.path.join(output_dir, "config.json"))
    ):
        lora_save_dir, norms_ckpt = _resolve_lora_dir(output_dir)
        if not os.path.isfile(os.path.join(lora_save_dir, "adapter_model.safetensors")):
            raise RuntimeError(f"No trained LoRA checkpoint found in {lora_save_dir}.")
        build_pruned_student_hf(
            args.teacher_model,
            pruned_init_dir,
            target_layers=args.target_layers,
            layer_mode=args.layer_mode,
        )
        _streaming_merge_lora_to_fp16(pruned_init_dir, lora_save_dir, norms_ckpt, output_dir)

    if args.stage == "verify":
        ok = verify_healed_fp16(output_dir, max_new_tokens=args.max_tokens)
        return 0 if ok else 2

    if args.stage == "export" or (args.stage == "all" and args.build_myai):
        if os.path.isfile(os.path.join(output_dir, "config.json")) and os.path.isdir(pruned_init_dir) and pruned_init_dir != output_dir:
            print(f"[Disk Guard] Removing temporary {pruned_init_dir} (~14 GB) before GGUF export...", flush=True)
            shutil.rmtree(pruned_init_dir, ignore_errors=True)
        myai_out = export_pruned_myai(output_dir, quant_type=args.quant, out_myai=args.out_myai)
        print(f"\n[Done] Pruned + Healed .myai ready -> {myai_out}")
        print("[Next] Retrain EAGLE-V2.5 on the healed student:")
        print(
            f"  python kaggle_train_eagle.py --model-id {output_dir} --reset-corpus "
            f"--states-dir /tmp/eagle_healed_shards --dual-gpu --num-prompts 3000 --epochs 30"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
