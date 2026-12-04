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


def select_keep_layers(target_layers: int, total_layers: int = 48) -> List[int]:
    if target_layers >= total_layers:
        return list(range(total_layers))
    if total_layers == len(BI_LAYER_PRIORITY):
        return sorted(BI_LAYER_PRIORITY[:target_layers])
    return list(range(target_layers))


def _resolve_dirs(shards_dir: Optional[str], pruned_init_dir: Optional[str], output_dir: Optional[str]) -> Tuple[str, str, str]:
    base_tmp = "/kaggle/temp" if os.path.isdir("/kaggle/temp") else os.path.join(os.path.dirname(__file__), "models")
    base_work = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.join(os.path.dirname(__file__), "models")
    s_dir = os.path.abspath(shards_dir or os.path.join(base_tmp, "distill_shards"))
    p_dir = os.path.abspath(pruned_init_dir or os.path.join(base_tmp, "pruned_init_hf"))
    o_dir = os.path.abspath(output_dir or os.path.join(base_work, "healed_student_hf"))
    os.makedirs(s_dir, exist_ok=True)
    return s_dir, p_dir, o_dir


def build_pruned_student_hf(teacher_id: str, pruned_init_dir: str, target_layers: int) -> List[int]:
    """
    Create a pruned FP16 HF checkpoint by streaming safetensors shards one at a time
    (peak CPU RAM ~5 GB, never loads full 28 GB 14B weights at once).
    """
    marker = os.path.join(pruned_init_dir, "_PRUNED_META.json")
    if os.path.isfile(marker):
        try:
            with open(marker, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if int(meta.get("target_layers", -1)) == target_layers and os.path.isfile(os.path.join(pruned_init_dir, "config.json")):
                print(f"[Prune] Reusing cached {target_layers}-layer student checkpoint at {pruned_init_dir}", flush=True)
                return list(meta["keep_layers"])
        except Exception:
            pass

    from huggingface_hub import hf_hub_download, snapshot_download
    from safetensors.torch import safe_open, save_file
    from transformers import AutoConfig, AutoTokenizer

    print(f"[Prune] Initializing {target_layers}-layer pruned student from {teacher_id}...", flush=True)
    cfg = AutoConfig.from_pretrained(teacher_id, trust_remote_code=True)
    total_layers = int(cfg.num_hidden_layers)
    keep_layers = select_keep_layers(target_layers, total_layers=total_layers)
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

    # Locate safetensors weight files without downloading unnecessary full cache duplicates
    if os.path.isdir(teacher_id):
        repo_dir = teacher_id
    else:
        repo_dir = snapshot_download(
            teacher_id,
            allow_patterns=["*.safetensors", "model.safetensors.index.json"],
        )

    index_path = os.path.join(repo_dir, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            weight_map: Dict[str, str] = json.load(f)["weight_map"]
        shard_to_keys: Dict[str, List[str]] = {}
        for k, fname in weight_map.items():
            shard_to_keys.setdefault(fname, []).append(k)
        shard_files = [(os.path.join(repo_dir, fn), keys) for fn, keys in sorted(shard_to_keys.items())]
    else:
        single_st = os.path.join(repo_dir, "model.safetensors")
        if not os.path.isfile(single_st):
            single_st = hf_hub_download(teacher_id, "model.safetensors")
        shard_files = [(single_st, None)]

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

    out_shards_dir = pruned_init_dir
    cur_tensors: Dict[str, torch.Tensor] = {}
    cur_bytes = 0
    max_shard_bytes = 3_800_000_000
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

    for sf_path, _ in shard_files:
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
        json.dump({"target_layers": target_layers, "keep_layers": keep_layers, "teacher_id": teacher_id}, f, indent=2)

    print(f"[Prune] Saved {len(final_weight_map)} pruned FP16 tensors ({total_size_bytes / 1e9:.2f} GB) -> {pruned_init_dir}", flush=True)
    return keep_layers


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
    prompts: List[Tuple[int, str, str]],
    shards_dir: str,
    max_new_tokens: int = 192,
    gen_batch_size: int = 8,
    worker_id: int = -1,
    device_map="auto",
) -> None:
    if not prompts:
        return
    model, tok, _ = load_hf_14b_gpu(teacher_id, device_map=device_map)
    device = next(model.parameters()).device
    lm_dev = model.lm_head.weight.device
    tok.padding_side = "left"
    eos_ids = [tid for tid in (tok.eos_token_id, 151645, 151643) if tid is not None]

    prefix = f"dshard_w{worker_id}_" if worker_id >= 0 else "dshard_"
    next_shard = _next_distill_shard_idx(shards_dir, prefix=prefix)
    records: List[Dict[str, object]] = []
    t0 = time.perf_counter()
    done = 0

    for b_start in range(0, len(prompts), gen_batch_size):
        batch = prompts[b_start : b_start + gen_batch_size]
        chat_texts = [f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n" for _, _, q in batch]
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
            pad_token_id=tok.pad_token_id,
            use_cache=True,
        )

        for b_i, (q_idx, _cat, _q) in enumerate(batch):
            p_mask = attn_mask[b_i].bool()
            p_ids = input_ids[b_i][p_mask].tolist()
            raw_r = gen_out[b_i, padded_len:].tolist()
            r_ids: List[int] = []
            for tid in raw_r:
                if tid in eos_ids or tid == tok.pad_token_id:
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


def _launch_dual_gpu_extract(args, pending: List[Tuple[int, str, str]], shards_dir: str) -> None:
    pending_file = os.path.join(shards_dir, "_pending_extract.json")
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
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(wid)
        env["PYTHONUNBUFFERED"] = "1"
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--stage", "extract",
            "--teacher-model", args.teacher_model,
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
    if os.path.isfile(pending_file):
        os.remove(pending_file)
    if failed:
        raise RuntimeError("Dual-GPU teacher extraction failed.")


def heal_pruned_student(
    pruned_init_dir: str,
    shards_dir: str,
    output_dir: str,
    epochs: int = 3,
    lr: float = 1.5e-4,
    grad_accum: int = 8,
    lora_r: int = 64,
    lora_alpha: int = 128,
    kl_weight: float = 0.70,
    ce_weight: float = 0.20,
    hidden_weight: float = 0.10,
) -> None:
    """
    Train 4-bit QLoRA adapters + unfrozen RMSNorms on the pruned student against
    cached teacher Top-32 logits and hidden states, then merge into clean FP16 HF weights.
    """
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    shard_files = _list_distill_shards(shards_dir)
    if not shard_files:
        raise RuntimeError(f"No teacher distillation shards found in {shards_dir}.")

    lora_save_dir = os.path.join(os.path.dirname(output_dir), "_healed_lora_tmp")
    norms_ckpt = os.path.join(lora_save_dir, "trained_norms.pt")
    os.makedirs(lora_save_dir, exist_ok=True)

    print(f"[Heal] Loading pruned student in 4-bit NF4 from {pruned_init_dir} ({len(shard_files)} shards)...", flush=True)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        pruned_init_dir,
        quantization_config=bnb_cfg,
        device_map={"": 0},
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)

    # Unfreeze RMSNorm parameters in float32 alongside float32 LoRA parameters
    norm_param_names: List[str] = []
    for name, p in model.named_parameters():
        if "norm" in name.lower():
            p.requires_grad_(True)
            norm_param_names.append(name)
        if p.requires_grad:
            p.data = p.data.float()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable_params)
    print(f"[Heal] Trainable parameters: {n_train:,} (LoRA r={lora_r} + {len(norm_param_names)} RMSNorm tensors)", flush=True)

    # Count total steps across shards
    total_seqs = 0
    for sp in shard_files:
        d = torch.load(sp, map_location="cpu", weights_only=False)
        total_seqs += len(d["records"])
    steps_per_epoch = max(1, total_seqs // grad_accum)
    total_opt_steps = max(1, epochs * steps_per_epoch)

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=lr * 0.1)
    scaler = torch.cuda.amp.GradScaler()

    device = torch.device("cuda:0")
    best_loss = float("inf")

    for ep in range(1, epochs + 1):
        model.train()
        shuffled = list(shard_files)
        random.shuffle(shuffled)
        ep_kl = 0.0
        ep_ce = 0.0
        ep_cos = 0.0
        ep_n = 0
        micro = 0
        optimizer.zero_grad(set_to_none=True)
        t_ep = time.perf_counter()

        for s_idx, sp in enumerate(shuffled):
            payload = torch.load(sp, map_location="cpu", weights_only=False)
            recs = list(payload["records"])
            random.shuffle(recs)

            for r in recs:
                full_ids = r["input_ids"].long().unsqueeze(0).to(device)
                p_len = int(r["resp_start"])
                topk_ids = r["topk_ids"].long().to(device)
                topk_probs = r["topk_probs"].float().to(device)
                h_teacher = r["h_teacher"].float().to(device)
                target_ids = full_ids[0, p_len:]
                R = target_ids.size(0)
                if R < 4:
                    continue

                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(input_ids=full_ids, output_hidden_states=True, use_cache=False)

                logits_r = out.logits[0, p_len - 1 : -1, :].float()
                h_s = out.hidden_states[-1][0, p_len - 1 : -1, :].float()

                log_p = F.log_softmax(logits_r, dim=-1)
                student_topk_logp = log_p.gather(dim=-1, index=topk_ids)
                p_t = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                kl_loss = (p_t * (torch.log(p_t.clamp(min=1e-8)) - student_topk_logp)).sum(dim=-1).mean()
                ce_loss = F.nll_loss(log_p, target_ids)
                cos_loss = (1.0 - F.cosine_similarity(h_s, h_teacher, dim=-1)).mean()

                loss = (kl_weight * kl_loss + ce_weight * ce_loss + hidden_weight * cos_loss) / grad_accum
                scaler.scale(loss).backward()

                ep_kl += float(kl_loss.item())
                ep_ce += float(ce_loss.item())
                ep_cos += float(cos_loss.item())
                ep_n += 1
                micro += 1

                if micro % grad_accum == 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

            if (s_idx + 1) % 10 == 0 or (s_idx + 1) == len(shuffled):
                print(
                    f"[Heal Ep {ep}/{epochs} shard {s_idx+1}/{len(shuffled)}] "
                    f"kl={ep_kl/max(ep_n,1):.4f} | ce={ep_ce/max(ep_n,1):.4f} | cos_err={ep_cos/max(ep_n,1):.4f} | "
                    f"{time.perf_counter()-t_ep:.0f}s",
                    flush=True,
                )

        if micro % grad_accum != 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        avg_loss = (kl_weight * ep_kl + ce_weight * ep_ce + hidden_weight * ep_cos) / max(ep_n, 1)
        if avg_loss < best_loss:
            best_loss = avg_loss
            model.save_pretrained(lora_save_dir)
            norm_state = {n: p.detach().half().cpu() for n, p in model.named_parameters() if n in norm_param_names}
            torch.save(norm_state, norms_ckpt)
            print(f"[Heal] Saved checkpoint -> {lora_save_dir} (avg_loss={avg_loss:.4f})", flush=True)

    # Free GPU before lossless CPU FP16 LoRA merge
    del model, optimizer, scheduler, scaler
    gc.collect()
    torch.cuda.empty_cache()

    print(f"[Merge] Losslessly merging LoRA + trained RMSNorms onto FP16 base on CPU -> {output_dir}...", flush=True)
    base_fp16 = AutoModelForCausalLM.from_pretrained(pruned_init_dir, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True)
    merged = PeftModel.from_pretrained(base_fp16, lora_save_dir, torch_dtype=torch.float16)
    merged = merged.merge_and_unload()

    if os.path.isfile(norms_ckpt):
        norm_sd = torch.load(norms_ckpt, map_location="cpu", weights_only=True)
        model_sd = merged.state_dict()
        restored = 0
        for peft_key, val in norm_sd.items():
            clean_key = peft_key.replace("base_model.model.", "")
            if clean_key in model_sd:
                model_sd[clean_key].copy_(val.to(model_sd[clean_key].dtype))
                restored += 1
        print(f"[Merge] Restored {restored} trained RMSNorm tensors cleanly.", flush=True)

    os.makedirs(output_dir, exist_ok=True)
    merged.save_pretrained(output_dir, safe_serialization=True, max_shard_size="4GB")
    tok = AutoTokenizer.from_pretrained(pruned_init_dir, trust_remote_code=True)
    tok.save_pretrained(output_dir)

    del merged, base_fp16
    gc.collect()
    print(f"[Merge] Healed FP16 HuggingFace model saved -> {output_dir}", flush=True)


def export_pruned_myai(hf_dir: str, quant_type: str = "Q2_K", out_myai: Optional[str] = None) -> str:
    """Convert healed FP16 HF directory -> GGUF -> quantized GGUF -> unified .myai container."""
    from transformers import AutoConfig, AutoTokenizer

    cfg = AutoConfig.from_pretrained(hf_dir, trust_remote_code=True)
    n_layers = int(cfg.num_hidden_layers)
    base_tmp = "/kaggle/temp" if os.path.isdir("/kaggle/temp") else os.path.dirname(hf_dir)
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
    return out_myai


def main() -> int:
    parser = argparse.ArgumentParser(description="Kaggle Pruned 14B KL-Distillation & .myai Builder")
    parser.add_argument("--stage", choices=["all", "extract", "heal", "export"], default="all")
    parser.add_argument("--teacher-model", type=str, default="Qwen/Qwen2.5-Coder-14B-Instruct")
    parser.add_argument("--target-layers", type=int, default=20, help="Kept layers (20=~2.66GB 7-8.5tok/s, 24=~3.07GB 6-7tok/s)")
    parser.add_argument("--dataset", choices=["dolly-15k", "codealpaca", "both"], default="both")
    parser.add_argument("--num-prompts", type=int, default=2500)
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--gen-batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--quant", type=str, default="Q2_K", choices=["Q2_K", "Q3_K_S", "Q3_K_M", "Q4_K_S"])
    parser.add_argument("--build-myai", action="store_true", help="Convert healed model to GGUF + .myai at end")
    parser.add_argument("--out-myai", type=str, default=None)
    parser.add_argument("--shards-dir", type=str, default=None)
    parser.add_argument("--pruned-init-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--dual-gpu", action="store_true", help="Use 2 GPUs in parallel during teacher extraction")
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
        pending: List[Tuple[int, str, str]] = []
        if args.prompts_file and os.path.isfile(args.prompts_file):
            with open(args.prompts_file, "r", encoding="utf-8") as f:
                raw_p = json.load(f)
            all_p = [(int(r[0]), str(r[1]), str(r[2])) for r in raw_p]
            if args.worker_id >= 0 and args.num_workers > 1:
                pending = [p for p in all_p[args.worker_id :: args.num_workers] if p[0] not in done_ids]
            else:
                pending = [p for p in all_p if p[0] not in done_ids]
        else:
            download_public_dataset(args.dataset)
            with open(INTERNET_PROMPTS_FILE, "r", encoding="utf-8") as f:
                raw_ext = json.load(f)
            random.Random(42).shuffle(raw_ext)
            for idx, (cat, q) in enumerate(raw_ext):
                if idx in done_ids:
                    continue
                pending.append((idx, str(cat), str(q)))
                if len(pending) >= args.num_prompts:
                    break

        if args.dual_gpu and args.worker_id < 0 and pending and torch.cuda.device_count() >= 2:
            _launch_dual_gpu_extract(args, pending, shards_dir)
            pending = []
        elif pending:
            dev_map = {"": 0} if (args.worker_id >= 0 or torch.cuda.device_count() == 1) else "auto"
            extract_teacher_shards(
                args.teacher_model, pending, shards_dir,
                max_new_tokens=args.max_tokens, gen_batch_size=args.gen_batch_size,
                worker_id=args.worker_id, device_map=dev_map,
            )
        if args.worker_id >= 0 or args.stage == "extract":
            return 0

    if args.stage in ("all", "heal"):
        if not torch.cuda.is_available():
            print("[!] CUDA GPU required for student healing.")
            return 1
        build_pruned_student_hf(args.teacher_model, pruned_init_dir, target_layers=args.target_layers)
        heal_pruned_student(
            pruned_init_dir=pruned_init_dir,
            shards_dir=shards_dir,
            output_dir=output_dir,
            epochs=args.epochs,
            lr=args.lr,
            grad_accum=args.grad_accum,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
        )

    if args.stage == "export" or (args.stage == "all" and args.build_myai):
        myai_out = export_pruned_myai(output_dir, quant_type=args.quant, out_myai=args.out_myai)
        print(f"\n[Done] Pruned + Healed .myai ready -> {myai_out}")
        print("[Next] Retrain EAGLE-V2.5 on the healed student:")
        print(
            f"  python kaggle_train_eagle.py --model-id {output_dir} --reset-corpus "
            f"--states-dir /kaggle/temp/eagle_healed_shards --dual-gpu --num-prompts 3000 --epochs 30"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
