"""
Kaggle / Colab GPU Accelerated Collector + EAGLE-V2 Trainer
===========================================================
Designed for Colab T4 (15 GB VRAM / 12.7 GB RAM) and Kaggle T4 x2.
Upgrades over V1:
  - Google Drive / persistent shard sync (`eagle_shards/shard_XXXXX.pt`) so
    long runs never OOM System RAM and resume automatically across disconnects.
  - Extracts top-16 real 14B `lm_head` probabilities for Teacher KL distillation.
  - Truncated SVD warm-start from Qwen-14B `lm_head` + `embed_tokens`.
  - Next-hidden-state feature alignment (`feat_proj`) + scheduled sampling.
  - Multi-block `d_draft=768, num_blocks=3` EAGLE-V2 head (`~30 MB` FP16).

Usage inside Colab / Kaggle:
    !git clone https://github.com/Vijay-38/AI-Engine.git
    %cd AI-Engine
    !pip install -q bitsandbytes accelerate transformers
    !python kaggle_train_eagle.py --dataset both --num-prompts 3000 --max-tokens 128 --epochs 30
"""

import argparse
import glob
import json
import math
import os
import random
import re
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

from core.eagle_head import (
    CORPUS_14B_FILE,
    EAGLE_MODEL_PATH,
    EagleMultiTokenHead,
    EagleVocabMapper,
)
from core.usage_tiers import LEARNED_14B_FILE, UsageTierEngine
from train_eagle_head import (
    INTERNET_PROMPTS_FILE,
    download_public_dataset,
    evaluate_eagle,
    load_corpus_records,
)

TOP_K_TEACHER = 16


def resolve_persistence_dirs(drive_dir: Optional[str], states_dir: Optional[str]) -> Tuple[Optional[str], str]:
    """Resolve optional Google Drive sync folder and local/Drive shard directory."""
    resolved_drive: Optional[str] = None
    if drive_dir:
        resolved_drive = os.path.abspath(drive_dir)
    elif os.path.isdir("/content/drive/MyDrive"):
        resolved_drive = "/content/drive/MyDrive/AI-Engine-Eagle"

    if states_dir:
        resolved_shards = os.path.abspath(states_dir)
    elif resolved_drive:
        resolved_shards = os.path.join(resolved_drive, "eagle_shards")
    elif os.path.isdir("/kaggle/temp"):
        resolved_shards = "/kaggle/temp/eagle_shards"
    else:
        resolved_shards = os.path.join(os.path.dirname(EAGLE_MODEL_PATH), "eagle_shards")

    if resolved_drive:
        os.makedirs(resolved_drive, exist_ok=True)
    os.makedirs(resolved_shards, exist_ok=True)
    return resolved_drive, resolved_shards


def _copy_if_newer(src: str, dst: str) -> None:
    if not os.path.isfile(src):
        return
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    tmp = dst + ".tmp"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def sync_from_drive(drive_dir: Optional[str]) -> None:
    """Restore saved corpus, learned vocab, and checkpoint from Drive if present."""
    if not drive_dir or not os.path.isdir(drive_dir):
        return
    pairs = [
        (os.path.join(drive_dir, "corpus_14b.jsonl"), CORPUS_14B_FILE),
        (os.path.join(drive_dir, "learned_14b_common.json"), LEARNED_14B_FILE),
        (os.path.join(drive_dir, "eagle_14b_head.pt"), EAGLE_MODEL_PATH),
    ]
    for src, dst in pairs:
        if os.path.isfile(src):
            if not os.path.isfile(dst) or os.path.getsize(src) > os.path.getsize(dst):
                _copy_if_newer(src, dst)
                print(f"[Drive Sync] Restored {os.path.basename(dst)} from {drive_dir}", flush=True)


def sync_to_drive(drive_dir: Optional[str]) -> None:
    """Mirror corpus, learned vocab, and EAGLE checkpoint safely to Google Drive."""
    if not drive_dir:
        return
    pairs = [
        (CORPUS_14B_FILE, os.path.join(drive_dir, "corpus_14b.jsonl")),
        (LEARNED_14B_FILE, os.path.join(drive_dir, "learned_14b_common.json")),
        (EAGLE_MODEL_PATH, os.path.join(drive_dir, "eagle_14b_head.pt")),
    ]
    for src, dst in pairs:
        _copy_if_newer(src, dst)


def load_hf_14b_gpu(model_id: str = "Qwen/Qwen2.5-Coder-14B-Instruct", device_map: object = "auto"):
    """Load Qwen2.5-Coder-14B-Instruct onto GPU (4-bit NF4 preferred on T4)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[GPU Init] Loading tokenizer & model: {model_id} (device_map={device_map}) ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    use_4bit = False
    try:
        import bitsandbytes  # noqa: F401
        from transformers import BitsAndBytesConfig

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_cfg,
            device_map=device_map,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        use_4bit = True
        print("[GPU Init] Loaded 4-bit NF4 model on GPU cleanly.", flush=True)
    except Exception as exc:
        print(f"[GPU Init] 4-bit unavailable ({exc}); loading FP16 with device_map={device_map}...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map=device_map,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )

    model.eval()
    return model, tokenizer, use_4bit


@torch.no_grad()
def verify_postnorm_alignment(model, sample_ids: torch.Tensor) -> None:
    """Verify `model.model(...).last_hidden_state` matches input to `model.lm_head`."""
    base_out = model.model(sample_ids)
    h_last = base_out.last_hidden_state[:, -1:, :]
    lm_dev = model.lm_head.weight.device
    logits_via_h = model.lm_head(h_last.to(lm_dev))
    full_out = model(sample_ids)
    logits_full = full_out.logits[:, -1:, :]
    pred_h = int(logits_via_h.argmax(dim=-1).item())
    pred_full = int(logits_full.argmax(dim=-1).item())
    if pred_h != pred_full:
        raise RuntimeError(f"Post-norm hidden state mismatch: lm_head(h_last)={pred_h} vs full={pred_full}")
    print(f"[Sanity] Post-RMSNorm alignment verified (top-1 token ID={pred_h} matches exactly).", flush=True)


def list_shard_files(shards_dir: str) -> List[str]:
    return sorted(glob.glob(os.path.join(shards_dir, "shard_*.pt")))


def migrate_legacy_states_if_needed(shards_dir: str) -> Set[int]:
    """Scan existing shards (and migrate legacy monolithic eagle_gpu_states.pt if present)."""
    done_seq_ids: Set[int] = set()
    existing_shards = list_shard_files(shards_dir)

    if not existing_shards:
        legacy_candidates = [
            "/kaggle/temp/eagle_gpu_states.pt",
            os.path.join(os.path.dirname(EAGLE_MODEL_PATH), "eagle_gpu_states.pt"),
        ]
        for legacy_path in legacy_candidates:
            if os.path.isfile(legacy_path):
                try:
                    prev = torch.load(legacy_path, map_location="cpu", weights_only=False)
                    h_prev = prev.get("h_norm")
                    if h_prev is not None and h_prev.numel() > 0:
                        shard_path = os.path.join(shards_dir, "shard_00000.pt")
                        torch.save(
                            {
                                "done_indices": prev.get("done_indices", []),
                                "h_norm": h_prev.half().cpu(),
                                "tok_windows": prev["tok_windows"].to(torch.int32).cpu(),
                                "seq_ids": prev["seq_ids"].to(torch.int32).cpu(),
                            },
                            shard_path,
                        )
                        existing_shards = [shard_path]
                        print(f"[Migrate] Imported {h_prev.size(0):,} V1 states into {shard_path}", flush=True)
                        break
                except Exception:
                    pass

    for sp in existing_shards:
        try:
            d = torch.load(sp, map_location="cpu", weights_only=False)
            done_seq_ids.update(int(x) for x in d.get("done_indices", []))
        except Exception:
            pass
    return done_seq_ids


def _next_shard_index(shards_dir: str, prefix: str = "shard") -> int:
    max_idx = -1
    pat = re.compile(rf"^{re.escape(prefix)}_(\d+)\.pt$")
    for sp in list_shard_files(shards_dir):
        m = pat.match(os.path.basename(sp))
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


def _save_shard(
    shards_dir: str,
    shard_idx: int,
    h_chunks: List[torch.Tensor],
    win_chunks: List[torch.Tensor],
    seq_chunks: List[torch.Tensor],
    tidx_chunks: List[torch.Tensor],
    tprob_chunks: List[torch.Tensor],
    prefix: str = "shard",
) -> int:
    if not h_chunks:
        return 0
    h_cat = torch.cat(h_chunks, dim=0).half().cpu()
    w_cat = torch.cat(win_chunks, dim=0).to(torch.int32).cpu()
    s_cat = torch.cat(seq_chunks, dim=0).to(torch.int32).cpu()
    ti_cat = torch.cat(tidx_chunks, dim=0).to(torch.int32).cpu()
    tp_cat = torch.cat(tprob_chunks, dim=0).half().cpu()

    shard_path = os.path.join(shards_dir, f"{prefix}_{shard_idx:05d}.pt")
    tmp_path = shard_path + ".tmp"
    torch.save(
        {
            "done_indices": sorted(set(s_cat.tolist())),
            "h_norm": h_cat,
            "tok_windows": w_cat,
            "seq_ids": s_cat,
            "teacher_ids": ti_cat,
            "teacher_probs": tp_cat,
        },
        tmp_path,
    )
    os.replace(tmp_path, shard_path)
    return int(h_cat.size(0))


@torch.no_grad()
def _process_gpu_subbatch(
    model,
    tokenizer,
    batch: List[Tuple[int, str, str]],
    max_new_tokens: int,
    horizon: int,
    device: torch.device,
    eos_ids: List[int],
    append_corpus_record,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[int]]:
    """Generate 14B completions and extract aligned hidden states + top-16 teacher probs."""
    chat_texts = [
        f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n" for _, _, q in batch
    ]
    enc = tokenizer(chat_texts, return_tensors="pt", padding=True, truncation=True, max_length=384)
    input_ids = enc.input_ids.to(device)
    attention_mask = enc.attention_mask.to(device)
    prompt_padded_len = input_ids.size(1)
    lm_dev = model.lm_head.weight.device

    gen_out = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        eos_token_id=eos_ids,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
    )

    h_out: List[torch.Tensor] = []
    w_out: List[torch.Tensor] = []
    s_out: List[torch.Tensor] = []
    ti_out: List[torch.Tensor] = []
    tp_out: List[torch.Tensor] = []
    all_resp_tokens: List[int] = []

    for b_i, (q_idx, cat, question) in enumerate(batch):
        real_prompt_mask = attention_mask[b_i].bool()
        prompt_ids = input_ids[b_i][real_prompt_mask].tolist()
        raw_resp = gen_out[b_i, prompt_padded_len:].tolist()
        resp_ids: List[int] = []
        for tid in raw_resp:
            if tid in eos_ids or tid == tokenizer.pad_token_id:
                break
            resp_ids.append(int(tid))

        if not resp_ids:
            continue

        all_resp_tokens.extend(resp_ids)
        append_corpus_record(q_idx, cat, question, resp_ids)

        if len(resp_ids) <= horizon + 2:
            continue

        full_ids = prompt_ids + resp_ids
        full_t = torch.tensor([full_ids], dtype=torch.long, device=device)
        h_all = model.model(full_t).last_hidden_state[0]

        p_len = len(prompt_ids)
        usable_end = len(full_ids) - (horizon + 1)
        start_i = max(0, p_len - 1)
        L = usable_end - start_i
        if L <= 0:
            continue

        h_slice = h_all[start_i:usable_end].half().cpu()
        win_rows = [full_ids[pos + 1 : pos + 2 + horizon] for pos in range(start_i, usable_end)]

        # Compute top-K teacher distributions from real 14B lm_head in small chunks
        h_teach_in = h_all[start_i + 1 : usable_end + horizon]
        t_ids_list: List[torch.Tensor] = []
        t_probs_list: List[torch.Tensor] = []
        for c_start in range(0, h_teach_in.size(0), 128):
            chunk_h = h_teach_in[c_start : c_start + 128].to(lm_dev)
            t_logits = model.lm_head(chunk_h).float()
            t_probs = F.softmax(t_logits, dim=-1)
            vals, idxs = torch.topk(t_probs, k=TOP_K_TEACHER, dim=-1)
            t_ids_list.append(idxs.to(torch.int32).cpu())
            t_probs_list.append(vals.half().cpu())
        t_ids_seq = torch.cat(t_ids_list, dim=0)
        t_probs_seq = torch.cat(t_probs_list, dim=0)

        step_t_ids = torch.stack([t_ids_seq[k : k + L] for k in range(horizon)], dim=1)
        step_t_probs = torch.stack([t_probs_seq[k : k + L] for k in range(horizon)], dim=1)

        h_out.append(h_slice)
        w_out.append(torch.tensor(win_rows, dtype=torch.int32))
        s_out.append(torch.full((L,), q_idx, dtype=torch.int32))
        ti_out.append(step_t_ids)
        tp_out.append(step_t_probs)

    del gen_out, input_ids, attention_mask
    return h_out, w_out, s_out, ti_out, tp_out, all_resp_tokens


@torch.no_grad()
def collect_and_extract_gpu(
    model,
    tokenizer,
    prompts: List[Tuple[int, str, str]],
    shards_dir: str,
    drive_dir: Optional[str] = None,
    max_new_tokens: int = 128,
    horizon: int = 4,
    gen_batch_size: int = 8,
    checkpoint_every_batches: int = 20,
    worker_id: int = -1,
) -> List[int]:
    """Generate authentic 14B traces and write System-RAM-safe sharded states."""
    from profile_14b_vocab import append_corpus_record

    shard_prefix = f"shard_w{worker_id}" if worker_id >= 0 else "shard"
    worker_corpus = (
        os.path.join(os.path.dirname(CORPUS_14B_FILE), f"corpus_14b_w{worker_id}.jsonl")
        if worker_id >= 0
        else None
    )

    def _write_corpus(q_idx: int, cat: str, question: str, resp_ids: List[int]) -> None:
        if worker_corpus is None:
            append_corpus_record(q_idx, cat, question, resp_ids)
        else:
            os.makedirs(os.path.dirname(worker_corpus), exist_ok=True)
            with open(worker_corpus, "a", encoding="utf-8") as cf:
                cf.write(json.dumps({
                    "index": int(q_idx),
                    "category": cat,
                    "prompt": question,
                    "token_ids": [int(t) for t in resp_ids],
                }) + "\n")

    usage_engine = UsageTierEngine.get_instance() if worker_id < 0 else None
    seen_vocab_set: Set[int] = set(usage_engine.learned_14b_counts.keys()) if usage_engine else set()

    device = next(model.parameters()).device
    if worker_id == 0:
        with open(os.path.join(shards_dir, "_w0_ready.flag"), "w", encoding="utf-8") as rf:
            rf.write("1")
    tokenizer.padding_side = "left"
    eos_ids = [tid for tid in (tokenizer.eos_token_id, 151645, 151643) if tid is not None]

    if prompts:
        sample_chatml = f"<|im_start|>user\n{prompts[0][2]}<|im_end|>\n<|im_start|>assistant\n"
        sample_t = tokenizer(sample_chatml, return_tensors="pt").input_ids.to(device)
        verify_postnorm_alignment(model, sample_t)

    existing_shards = list_shard_files(shards_dir)
    next_shard_idx = _next_shard_index(shards_dir, prefix=shard_prefix)
    total_saved_states = 0
    for sp in existing_shards:
        try:
            d = torch.load(sp, map_location="cpu", weights_only=False)
            total_saved_states += int(d["h_norm"].size(0))
        except Exception:
            pass
    if total_saved_states > 0:
        print(f"[GPU Extract] Resuming with {total_saved_states:,} states across {len(existing_shards)} shards.", flush=True)

    h_chunks: List[torch.Tensor] = []
    win_chunks: List[torch.Tensor] = []
    seq_chunks: List[torch.Tensor] = []
    tidx_chunks: List[torch.Tensor] = []
    tprob_chunks: List[torch.Tensor] = []
    buffered_resp_tokens: List[int] = []
    all_worker_tokens: List[int] = []

    t_all = time.perf_counter()
    total_seqs = len(prompts)
    done_count = 0
    batch_counter = 0

    for b_start in range(0, total_seqs, gen_batch_size):
        batch = prompts[b_start : b_start + gen_batch_size]
        t_g0 = time.perf_counter()
        try:
            bh, bw, bs, bti, btp, batch_resp_toks = _process_gpu_subbatch(
                model, tokenizer, batch, max_new_tokens, horizon, device, eos_ids, _write_corpus,
            )
        except torch.cuda.OutOfMemoryError:
            print(f"[GPU OOM Guard] Batch size {len(batch)} hit VRAM limit; retrying 1-by-1...", flush=True)
            torch.cuda.empty_cache()
            bh, bw, bs, bti, btp, batch_resp_toks = [], [], [], [], [], []
            for item in batch:
                sh, sw, ss, sti, stp, st = _process_gpu_subbatch(
                    model, tokenizer, [item], max_new_tokens, horizon, device, eos_ids, _write_corpus,
                )
                bh.extend(sh)
                bw.extend(sw)
                bs.extend(ss)
                bti.extend(sti)
                btp.extend(stp)
                batch_resp_toks.extend(st)

        gen_elapsed = max(time.perf_counter() - t_g0, 1e-6)
        h_chunks.extend(bh)
        win_chunks.extend(bw)
        seq_chunks.extend(bs)
        tidx_chunks.extend(bti)
        tprob_chunks.extend(btp)
        buffered_resp_tokens.extend(batch_resp_toks)
        if worker_id >= 0:
            all_worker_tokens.extend(batch_resp_toks)
        seen_vocab_set.update(batch_resp_toks)

        done_count += len(batch)
        batch_counter += 1
        elapsed_all = time.perf_counter() - t_all
        tok_s = len(batch_resp_toks) / gen_elapsed
        eta_sec = (elapsed_all / max(done_count, 1)) * (total_seqs - done_count)
        buffered_states = sum(x.size(0) for x in h_chunks)
        tag = f"GPU-{worker_id}" if worker_id >= 0 else "GPU"
        print(
            f"[{tag} {done_count:>4}/{total_seqs}] batch_gen={len(batch_resp_toks):>4} toks ({tok_s:5.1f} tok/s) | "
            f"states={total_saved_states + buffered_states:,} | unique_14b_vocab={len(seen_vocab_set):,} | "
            f"ETA {int(eta_sec // 60)}m{int(eta_sec % 60):02d}s",
            flush=True,
        )

        if batch_counter % checkpoint_every_batches == 0 and h_chunks:
            n_flushed = _save_shard(
                shards_dir, next_shard_idx, h_chunks, win_chunks, seq_chunks, tidx_chunks, tprob_chunks,
                prefix=shard_prefix,
            )
            total_saved_states += n_flushed
            next_shard_idx += 1
            h_chunks.clear()
            win_chunks.clear()
            seq_chunks.clear()
            tidx_chunks.clear()
            tprob_chunks.clear()
            if usage_engine is not None and buffered_resp_tokens:
                usage_engine.record_14b_tokens(buffered_resp_tokens)
                buffered_resp_tokens.clear()
            sync_to_drive(drive_dir)

    if h_chunks:
        n_flushed = _save_shard(
            shards_dir, next_shard_idx, h_chunks, win_chunks, seq_chunks, tidx_chunks, tprob_chunks,
            prefix=shard_prefix,
        )
        total_saved_states += n_flushed
        h_chunks.clear()
        win_chunks.clear()
        seq_chunks.clear()
        tidx_chunks.clear()
        tprob_chunks.clear()
    if usage_engine is not None and buffered_resp_tokens:
        usage_engine.record_14b_tokens(buffered_resp_tokens)
        buffered_resp_tokens.clear()
    sync_to_drive(drive_dir)

    print(f"[{shard_prefix}] Total sharded states available: {total_saved_states:,} -> {shards_dir}", flush=True)
    return all_worker_tokens


def load_sharded_dataset(shards_dir: str, max_vocab: int = 24000, horizon: int = 4):
    """
    Load all shards into single pre-allocated CPU tensors (1.0x memory footprint,
    zero duplicate train/val slice allocation) and build compact vocab mapper.
    """
    shard_paths = list_shard_files(shards_dir)
    if not shard_paths:
        raise RuntimeError(f"No state shards found in {shards_dir}")

    meta_rows: List[Tuple[str, int, int, bool]] = []
    extra_counts: Dict[int, int] = {}
    d_model = 5120
    total_n = 0

    for sp in shard_paths:
        d = torch.load(sp, map_location="cpu", weights_only=False)
        n_s = int(d["h_norm"].size(0))
        if n_s == 0:
            continue
        d_model = int(d["h_norm"].size(1))
        has_teacher = ("teacher_ids" in d) and ("teacher_probs" in d)
        meta_rows.append((sp, n_s, int(d["tok_windows"].size(1)), has_teacher))
        for tid in d["tok_windows"].view(-1).tolist():
            if 0 <= tid < 151936:
                extra_counts[tid] = extra_counts.get(tid, 0) + 1
        total_n += n_s
        del d

    if total_n < 32:
        raise RuntimeError(f"Need >= 32 states to train, got {total_n}")

    mapper = EagleVocabMapper.build_from_empirical(max_vocab=max_vocab, extra_counts=extra_counts)
    idx_to_id_clean = [tid for tid in mapper.idx_to_id if tid == -1 or (0 <= tid < 151936)]
    mapper = EagleVocabMapper(idx_to_id_clean)

    h_all = torch.empty((total_n, d_model), dtype=torch.float16)
    win_compact = torch.empty((total_n, horizon + 1), dtype=torch.long)
    seq_ids = torch.empty((total_n,), dtype=torch.long)
    t_ids_compact = torch.zeros((total_n, horizon, TOP_K_TEACHER), dtype=torch.int32)
    t_probs_all = torch.zeros((total_n, horizon, TOP_K_TEACHER), dtype=torch.float16)

    offset = 0
    for sp, n_s, _, has_teacher in meta_rows:
        d = torch.load(sp, map_location="cpu", weights_only=False)
        end = offset + n_s
        h_all[offset:end].copy_(d["h_norm"].half())
        win_compact[offset:end].copy_(mapper.encode_tensor(d["tok_windows"].long()))
        seq_ids[offset:end].copy_(d["seq_ids"].long())
        if has_teacher:
            t_ids_compact[offset:end].copy_(mapper.encode_tensor(d["teacher_ids"].long()).to(torch.int32))
            t_probs_all[offset:end].copy_(d["teacher_probs"].half())
        offset = end
        del d

    return mapper, h_all, win_compact, seq_ids, t_ids_compact, t_probs_all


def build_and_save_svd_warmstart(
    model_14b,
    shards_dir: str,
    drive_dir: Optional[str],
    d_draft: int,
    max_vocab: int,
) -> Optional[str]:
    """Compute truncated SVD warm-start tensors on GPU right before unloading 14B."""
    shard_paths = list_shard_files(shards_dir)
    if not shard_paths:
        return None
    extra_counts: Dict[int, int] = {}
    d_model = 5120
    for sp in shard_paths:
        d = torch.load(sp, map_location="cpu", weights_only=False)
        if d["h_norm"].numel() > 0:
            d_model = int(d["h_norm"].size(1))
        for tid in d["tok_windows"].view(-1).tolist():
            if 0 <= tid < 151936:
                extra_counts[tid] = extra_counts.get(tid, 0) + 1
        del d

    mapper = EagleVocabMapper.build_from_empirical(max_vocab=max_vocab, extra_counts=extra_counts)
    mapper = EagleVocabMapper([tid for tid in mapper.idx_to_id if tid == -1 or (0 <= tid < 151936)])

    dev = model_14b.lm_head.weight.device
    temp_head = EagleMultiTokenHead(
        vocab_mapper=mapper, d_model=d_model, d_draft=d_draft, num_blocks=1, enable_feat_proj=True
    ).to(dev)
    temp_head.warm_start_from_14b(
        model_14b.lm_head.weight.detach(),
        model_14b.get_input_embeddings().weight.detach(),
        blend_embed=0.25,
    )
    svd_path = os.path.join(shards_dir, "svd_warmstart.pt")
    tmp_path = svd_path + ".tmp"
    torch.save(
        {
            "d_model": d_model,
            "d_draft": d_draft,
            "idx_to_id": mapper.idx_to_id,
            "proj_h": temp_head.proj_h.weight.detach().half().cpu(),
            "feat_proj": temp_head.feat_proj.weight.detach().half().cpu() if temp_head.feat_proj is not None else None,
            "tok_emb": temp_head.tok_emb.weight.detach().half().cpu(),
        },
        tmp_path,
    )
    os.replace(tmp_path, svd_path)
    if drive_dir:
        _copy_if_newer(svd_path, os.path.join(drive_dir, "svd_warmstart.pt"))
    print(f"[Warm-Start] Saved SVD manifold ({mapper.size:,} tokens, d_draft={d_draft}) -> {svd_path}", flush=True)
    del temp_head
    return svd_path


def train_eagle_v2_on_gpu(
    shards_dir: str,
    drive_dir: Optional[str] = None,
    svd_warmstart_path: Optional[str] = None,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 4e-4,
    d_draft: int = 768,
    num_blocks: int = 3,
    max_vocab: int = 24000,
    dropout: float = 0.20,
    weight_decay: float = 0.08,
    kl_weight: float = 0.5,
    feat_weight: float = 0.25,
    use_ctx_attn: bool = True,
    max_ctx_len: int = 8,
    h_noise_std: float = 0.10,
    h_input_drop: float = 0.20,
    svd_lr_scale: float = 0.15,
    dual_gpu: bool = False,
) -> Dict[str, float]:
    """Train EAGLE-V2.5 across shared CPU System RAM + GPU 0 (+ GPU 1 parallel replica when dual_gpu)."""
    use_two_gpus = bool(dual_gpu and torch.cuda.is_available() and torch.cuda.device_count() >= 2)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device_1 = torch.device("cuda:1") if use_two_gpus else None
    mapper, h_all, win_compact, seq_ids, t_ids_compact, t_probs_all = load_sharded_dataset(
        shards_dir, max_vocab=max_vocab, horizon=4
    )
    total_n = h_all.size(0)
    horizon = win_compact.size(1) - 1

    # Reconstruct 8-token left-padded causal context window ending at t_{i+1}
    ctx_compact = torch.zeros((total_n, max_ctx_len), dtype=torch.int32)
    t_in_col = win_compact[:, 0].to(torch.int32)
    ctx_compact[:, -1] = t_in_col
    for back in range(1, max_ctx_len):
        if total_n > back:
            same_seq = seq_ids[back:] == seq_ids[:-back]
            ctx_compact[back:, max_ctx_len - 1 - back] = torch.where(
                same_seq, t_in_col[:-back], torch.zeros(total_n - back, dtype=torch.int32)
            )

    # Precompute next-state alignment masks cleanly across contiguous sequence rows
    valid_next_h = torch.zeros((horizon, total_n), dtype=torch.bool)
    for k in range(horizon):
        shift = 1 + k
        if total_n > shift:
            valid_next_h[k, : total_n - shift] = seq_ids[: total_n - shift] == seq_ids[shift:]

    # Pin hot System RAM buffers for concurrent async PCIe streaming to both GPUs
    if torch.cuda.is_available():
        try:
            h_all = h_all.pin_memory()
            win_compact = win_compact.pin_memory()
            ctx_compact = ctx_compact.pin_memory()
        except Exception:
            pass

    unique_seqs = sorted(set(seq_ids.tolist()))
    rng = random.Random(42)
    rng.shuffle(unique_seqs)
    n_val_seqs = max(1, int(round(len(unique_seqs) * 0.10))) if len(unique_seqs) >= 10 else 1
    val_set = set(unique_seqs[:n_val_seqs])
    val_mask = torch.tensor([s in val_set for s in seq_ids.tolist()], dtype=torch.bool)
    train_indices = torch.nonzero(~val_mask, as_tuple=False).squeeze(1)
    val_indices = torch.nonzero(val_mask, as_tuple=False).squeeze(1)

    def _build_head(target_dev: torch.device) -> EagleMultiTokenHead:
        return EagleMultiTokenHead(
            vocab_mapper=mapper,
            d_model=h_all.size(1),
            d_draft=d_draft,
            dropout=dropout,
            num_blocks=num_blocks,
            enable_feat_proj=True,
            use_ctx_attn=use_ctx_attn,
            max_ctx_len=max_ctx_len,
        ).to(target_dev)

    model = _build_head(device)

    svd_candidate = svd_warmstart_path or os.path.join(shards_dir, "svd_warmstart.pt")
    if svd_candidate and os.path.isfile(svd_candidate):
        try:
            svd_d = torch.load(svd_candidate, map_location="cpu", weights_only=False)
            if (
                int(svd_d.get("d_draft", 0)) == d_draft
                and int(svd_d.get("d_model", 0)) == h_all.size(1)
                and list(svd_d.get("idx_to_id", [])) == mapper.idx_to_id
            ):
                with torch.no_grad():
                    model.proj_h.weight.copy_(svd_d["proj_h"].to(device=device, dtype=torch.float32))
                    model.tok_emb.weight.copy_(svd_d["tok_emb"].to(device=device, dtype=torch.float32))
                    if model.feat_proj is not None and svd_d.get("feat_proj") is not None:
                        model.feat_proj.weight.copy_(svd_d["feat_proj"].to(device=device, dtype=torch.float32))
                print(f"[Warm-Start] Applied Qwen-14B SVD initialization ({mapper.size:,} tokens).", flush=True)
        except Exception as exc:
            print(f"[Warm-Start] Skipped SVD cache ({exc}); using random init.", flush=True)

    model_1: Optional[EagleMultiTokenHead] = None
    if use_two_gpus and device_1 is not None:
        model_1 = _build_head(device_1)
        model_1.load_state_dict({k: v.to(device_1) for k, v in model.state_dict().items()})

    inf_params = sum(
        p.numel() for n, p in model.named_parameters()
        if not n.startswith("feat_proj.") and n != "lm_head.weight"
    )
    arch_tag = "EAGLE-V2.5 (CtxAttn+Noise)" if use_ctx_attn else "EAGLE-V2"
    dev_banner = f"{device} + {device_1} (Pinned Shared RAM + 2xGPU Parallel)" if use_two_gpus else f"{device}"
    print("=" * 88)
    print(f"  {arch_tag} GPU TRAINING ({dev_banner})")
    print("=" * 88)
    print(f"• Train={train_indices.size(0):,} | Val={val_indices.size(0):,} | Seqs={len(unique_seqs):,}")
    print(
        f"• Vocab={mapper.size:,} | d_draft={d_draft} | Blocks={num_blocks} | "
        f"Dropout={dropout:.2f} | Noise={h_noise_std:.2f} | LR={lr:.1e} (SVD x{svd_lr_scale:.2f})"
    )
    print(f"• Unique Inference Params={inf_params:,} (~{inf_params * 2 / (1024**2):.1f} MB FP16)", flush=True)

    step_weights = [1.0 / (1.25 ** k) for k in range(horizon)]
    w_sum = sum(step_weights)
    step_weights = [w / w_sum for w in step_weights]

    svd_params: List[torch.nn.Parameter] = []
    core_params: List[torch.nn.Parameter] = []
    seen_pids: Set[int] = set()
    for pname, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen_pids:
            continue
        seen_pids.add(id(param))
        if pname.startswith("proj_h.") or pname.startswith("tok_emb.") or pname.startswith("lm_head."):
            svd_params.append(param)
        else:
            core_params.append(param)
    param_groups = []
    if core_params:
        param_groups.append({"params": core_params, "lr": lr})
    if svd_params:
        param_groups.append({"params": svd_params, "lr": lr * svd_lr_scale})

    optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)
    global_batch = batch_size * (2 if use_two_gpus else 1)
    steps_per_epoch = max(1, math.ceil(train_indices.size(0) / global_batch))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(10, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    val_sample_idx = val_indices[: min(4096, val_indices.size(0))]
    h_val_dev = h_all[val_sample_idx].to(device)
    w_val_dev = win_compact[val_sample_idx].to(device)
    ctx_val_dev = ctx_compact[val_sample_idx].to(device).long() if use_ctx_attn else None

    def _compute_and_backward(
        m_gpu: EagleMultiTokenHead,
        t_dev: torch.device,
        idx: torch.Tensor,
        ss_prob: float,
        scale_div: float,
        out_loss: List[float],
    ) -> None:
        m_gpu.zero_grad(set_to_none=True)
        hb = h_all[idx].to(t_dev, non_blocking=True).float()
        wb = win_compact[idx].to(t_dev, non_blocking=True)
        ctx_b = ctx_compact[idx].to(t_dev, non_blocking=True).long() if use_ctx_attn else None

        logits_list, feats_list = m_gpu.forward_unrolled(
            hb,
            wb,
            scheduled_sample_prob=ss_prob,
            return_features=True,
            ctx_tokens=ctx_b,
            h_noise_std=h_noise_std,
            h_input_drop=h_input_drop,
        )
        loss = torch.tensor(0.0, device=t_dev)

        for k, step_logits in enumerate(logits_list):
            tgt = wb[:, k + 1]
            ce = F.cross_entropy(step_logits, tgt, ignore_index=0, label_smoothing=0.03)
            step_loss = ce if not torch.isnan(ce) else torch.tensor(0.0, device=t_dev)

            if kl_weight > 0.0:
                ti = t_ids_compact[idx, k, :].to(t_dev, non_blocking=True).long()
                tp = t_probs_all[idx, k, :].to(t_dev, non_blocking=True).float()
                valid_m = (ti > 0).float()
                tp_masked = tp * valid_m
                mass = tp_masked.sum(dim=-1, keepdim=True)
                has_t = mass.squeeze(-1) > 0.05
                if bool(has_t.any()):
                    norm_tp = tp_masked / mass.clamp(min=1e-6)
                    logits_m = step_logits.clone()
                    logits_m[:, 0] = -1e4
                    gathered_lp = F.log_softmax(logits_m, dim=-1).gather(-1, ti)
                    kl_rows = (norm_tp * (torch.log(norm_tp.clamp(min=1e-7)) - gathered_lp)).sum(dim=-1)
                    step_loss = step_loss + kl_weight * kl_rows[has_t].mean()

            if feat_weight > 0.0 and m_gpu.feat_proj is not None:
                mask_h = valid_next_h[k, idx].to(t_dev, non_blocking=True)
                if bool(mask_h.any()):
                    tgt_g_idx = (idx + 1 + k).clamp(max=total_n - 1)
                    h_tgt_k = h_all[tgt_g_idx].to(t_dev, non_blocking=True).float()[mask_h]
                    pred_h_k = m_gpu.feat_proj(feats_list[k][mask_h])
                    cos_l = (1.0 - F.cosine_similarity(pred_h_k, h_tgt_k, dim=-1)).mean()
                    l1_l = F.smooth_l1_loss(pred_h_k, h_tgt_k)
                    step_loss = step_loss + feat_weight * (0.5 * cos_l + 0.5 * l1_l)

            loss = loss + step_weights[k] * step_loss

        (loss / scale_div).backward()
        out_loss.append(float(loss.item()))

    params_0 = [p for p in model.parameters() if p.requires_grad]
    params_1 = [p for p in model_1.parameters() if p.requires_grad] if model_1 is not None else []

    best_top1 = -1.0
    best_val_loss = float("inf")
    best_metrics: Dict[str, float] = {}

    for ep in range(1, epochs + 1):
        model.train()
        if model_1 is not None:
            model_1.train()
        perm = train_indices[torch.randperm(train_indices.size(0))]
        ep_loss = 0.0
        n_batches = 0
        ss_prob = min(0.25, 0.25 * (ep - 1) / max(1, epochs - 1))

        for start in range(0, perm.size(0), global_batch):
            if model_1 is not None and device_1 is not None:
                chunk = perm[start : start + global_batch]
                half = (chunk.size(0) + 1) // 2
                idx0 = chunk[:half]
                idx1 = chunk[half:]
                if idx1.numel() == 0:
                    losses_0: List[float] = []
                    _compute_and_backward(model, device, idx0, ss_prob, 1.0, losses_0)
                    ep_loss += losses_0[0]
                else:
                    l0: List[float] = []
                    l1: List[float] = []
                    t0 = threading.Thread(target=_compute_and_backward, args=(model, device, idx0, ss_prob, 2.0, l0))
                    t1 = threading.Thread(target=_compute_and_backward, args=(model_1, device_1, idx1, ss_prob, 2.0, l1))
                    t0.start()
                    t1.start()
                    t0.join()
                    t1.join()
                    with torch.no_grad():
                        for p0, p1 in zip(params_0, params_1):
                            if p1.grad is not None:
                                g1_on_0 = p1.grad.to(device)
                                if p0.grad is None:
                                    p0.grad = g1_on_0
                                else:
                                    p0.grad.add_(g1_on_0)
                                p1.grad = None
                    ep_loss += 0.5 * (l0[0] + l1[0])
            else:
                idx = perm[start : start + batch_size]
                losses_s: List[float] = []
                _compute_and_backward(model, device, idx, ss_prob, 1.0, losses_s)
                ep_loss += losses_s[0]

            torch.nn.utils.clip_grad_norm_(params_0, 1.0)
            optimizer.step()
            scheduler.step()
            if model_1 is not None and device_1 is not None:
                with torch.no_grad():
                    for p0, p1 in zip(params_0, params_1):
                        p1.data.copy_(p0.data.to(device_1, non_blocking=True))
                torch.cuda.synchronize(device_1)

            n_batches += 1

        avg_loss = ep_loss / max(1, n_batches)
        val_m = evaluate_eagle(model, h_val_dev, w_val_dev, ctx_val=ctx_val_dev)

        improved = (
            ep == 1
            or val_m["step1_top1_pct"] > best_top1
            or (val_m["step1_top1_pct"] == best_top1 and val_m["val_loss"] < best_val_loss)
        )
        if improved:
            best_top1 = val_m["step1_top1_pct"]
            best_val_loss = val_m["val_loss"]
            best_metrics = {
                "arch_version": 3.0 if use_ctx_attn else 2.0,
                "epoch": float(ep),
                "train_loss": round(avg_loss, 4),
                **val_m,
                "train_samples": float(train_indices.size(0)),
                "val_samples": float(val_indices.size(0)),
                "vocab_size": float(mapper.size),
                "d_draft": float(d_draft),
                "num_blocks": float(num_blocks),
                "use_ctx_attn": bool(use_ctx_attn),
                "h_noise_std": float(h_noise_std),
            }
            model.save_checkpoint(EAGLE_MODEL_PATH, meta=best_metrics)
            sync_to_drive(drive_dir)

        print(
            f"[Epoch {ep:>2}/{epochs}] loss={avg_loss:.4f} | val_loss={val_m['val_loss']:.4f} | "
            f"step1_top1={val_m['step1_top1_pct']:5.1f}% | step1_top2={val_m['step1_top2_pct']:5.1f}% | "
            f"mean_accept={val_m['expected_accept_steps']:.2f}",
            flush=True,
        )

    print(f"\n[+] Saved {arch_tag} head -> {EAGLE_MODEL_PATH} (val step1_top1={best_top1:.1f}%)", flush=True)
    return best_metrics


def _launch_dual_gpu_workers(args, pending: List[Tuple[int, str, str]], shards_dir: str) -> None:
    """
    Pre-cache HF weights once, then extract across 2 independent GPU worker processes
    (CUDA_VISIBLE_DEVICES=0 and CUDA_VISIBLE_DEVICES=1) for ~2x extraction speed.
    """
    if not os.path.isdir(args.model_id):
        try:
            from huggingface_hub import snapshot_download
            print(f"[Dual-GPU] Ensuring model snapshot is cached before spawning 2 workers: {args.model_id}", flush=True)
            snapshot_download(repo_id=args.model_id)
        except Exception as exc:
            print(f"[Dual-GPU] snapshot_download skipped ({exc}); workers will load from cache.", flush=True)

    pending_file = os.path.join(shards_dir, "pending_prompts.json")
    ready_flag = os.path.join(shards_dir, "_w0_ready.flag")
    if os.path.isfile(ready_flag):
        os.remove(ready_flag)
    with open(pending_file, "w", encoding="utf-8") as f:
        json.dump(pending, f)

    n_workers = min(2, max(1, torch.cuda.device_count()))
    procs: List[Tuple[int, subprocess.Popen]] = []
    threads: List[threading.Thread] = []

    def _stream_pipe(wid: int, pipe) -> None:
        for line in iter(pipe.readline, ""):
            if line:
                print(line.rstrip(), flush=True)
        pipe.close()

    script_path = os.path.abspath(__file__)
    for wid in range(n_workers):
        if wid > 0:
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
            script_path,
            "--model-id", args.model_id,
            "--dataset", args.dataset,
            "--max-tokens", str(args.max_tokens),
            "--gen-batch-size", str(args.gen_batch_size),
            "--states-dir", shards_dir,
            "--prompts-file", pending_file,
            "--worker-id", str(wid),
            "--num-workers", str(n_workers),
            "--extract-only",
        ]
        p = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        procs.append((wid, p))
        t = threading.Thread(target=_stream_pipe, args=(wid, p.stdout), daemon=True)
        t.start()
        threads.append(t)

    failed = False
    for wid, p in procs:
        rc = p.wait()
        if rc != 0:
            print(f"[Dual-GPU] Worker {wid} exited with code {rc}", flush=True)
            failed = True
    for t in threads:
        t.join(timeout=5.0)
    if failed:
        raise RuntimeError("One or more dual-GPU extraction workers failed.")

    # Merge per-worker corpus files and update learned_14b_common.json once
    all_toks: List[int] = []
    os.makedirs(os.path.dirname(CORPUS_14B_FILE), exist_ok=True)
    for wid in range(n_workers):
        wc_path = os.path.join(os.path.dirname(CORPUS_14B_FILE), f"corpus_14b_w{wid}.jsonl")
        if os.path.isfile(wc_path):
            with open(wc_path, "r", encoding="utf-8") as rf, open(CORPUS_14B_FILE, "a", encoding="utf-8") as wf:
                for line in rf:
                    line_s = line.strip()
                    if not line_s:
                        continue
                    wf.write(line_s + "\n")
                    try:
                        rec = json.loads(line_s)
                        all_toks.extend(int(t) for t in rec.get("token_ids", []))
                    except Exception:
                        pass
            os.remove(wc_path)

    if all_toks:
        UsageTierEngine.get_instance().record_14b_tokens(all_toks)
    for tmpf in (pending_file, ready_flag):
        if os.path.isfile(tmpf):
            os.remove(tmpf)


def main() -> int:
    parser = argparse.ArgumentParser(description="Colab/Kaggle GPU EAGLE-V2 Collector & Trainer")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-Coder-14B-Instruct")
    parser.add_argument("--dataset", choices=["dolly-15k", "codealpaca", "both"], default="both")
    parser.add_argument("--num-prompts", type=int, default=3000, help="Prompts to collect & extract on GPU")
    parser.add_argument("--max-tokens", type=int, default=128, help="Max new tokens per prompt")
    parser.add_argument("--gen-batch-size", type=int, default=8, help="Generation batch size on GPU")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--weight-decay", type=float, default=0.08)
    parser.add_argument("--d-draft", type=int, default=768)
    parser.add_argument("--num-blocks", type=int, default=3)
    parser.add_argument("--max-vocab", type=int, default=24000)
    parser.add_argument("--kl-weight", type=float, default=0.5)
    parser.add_argument("--feat-weight", type=float, default=0.25)
    parser.add_argument("--h-noise", type=float, default=0.10, help="Gaussian noise std ratio on h_norm during training")
    parser.add_argument("--h-drop", type=float, default=0.20, help="Input dropout on 5120-d h_norm during training")
    parser.add_argument("--svd-lr-scale", type=float, default=0.15, help="Relative LR multiplier for SVD-initialized layers")
    parser.add_argument("--no-ctx-attn", action="store_true", help="Disable 8-token context cross-attention")
    parser.add_argument("--drive-dir", type=str, default=None, help="Optional Google Drive folder for auto-resume")
    parser.add_argument("--states-dir", type=str, default=None, help="Override shard cache directory")
    parser.add_argument("--dual-gpu", action="store_true", help="Run 2 parallel GPU workers on Kaggle T4 x2")
    parser.add_argument("--train-only", action="store_true", help="Skip 14B collection and train on existing shards")
    parser.add_argument("--reset-corpus", action="store_true", help="Reset corpus_14b.jsonl before collecting from a newly pruned/healed model")
    parser.add_argument("--worker-id", type=int, default=-1, help=argparse.SUPPRESS)
    parser.add_argument("--num-workers", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--prompts-file", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--extract-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("[!] CUDA GPU not detected. Turn on Colab T4 GPU or Kaggle GPU T4 x2.")
        return 1

    drive_dir, shards_dir = resolve_persistence_dirs(args.drive_dir, args.states_dir)
    if args.worker_id < 0:
        sync_from_drive(drive_dir)
        if drive_dir:
            print(f"[Drive Sync] Active persistence directory: {drive_dir}", flush=True)

    if args.reset_corpus and args.worker_id < 0 and not args.train_only:
        if os.path.isfile(CORPUS_14B_FILE):
            os.remove(CORPUS_14B_FILE)
            print(f"[Reset] Cleared old corpus -> {CORPUS_14B_FILE}", flush=True)
        svd_old = os.path.join(shards_dir, "svd_warmstart.pt")
        if os.path.isfile(svd_old):
            os.remove(svd_old)

    done_shard_indices = migrate_legacy_states_if_needed(shards_dir)

    pending: List[Tuple[int, str, str]] = []
    if args.prompts_file and os.path.isfile(args.prompts_file):
        with open(args.prompts_file, "r", encoding="utf-8") as f:
            raw_p = json.load(f)
        all_p = [(int(r[0]), str(r[1]), str(r[2])) for r in raw_p]
        if args.worker_id >= 0 and args.num_workers > 1:
            pending = [p for p in all_p[args.worker_id :: args.num_workers] if p[0] not in done_shard_indices]
        else:
            pending = [p for p in all_p if p[0] not in done_shard_indices]
    elif not args.train_only:
        download_public_dataset(args.dataset)
        with open(INTERNET_PROMPTS_FILE, "r", encoding="utf-8") as f:
            raw_ext = json.load(f)

        existing = load_corpus_records()
        done_prompts: Set[str] = {str(r.get("prompt", "")) for r in existing if r.get("prompt")}
        done_indices: Set[int] = {int(r["index"]) for r in existing if "index" in r} | done_shard_indices

        next_idx = max(done_indices | {99999}) + 1
        for cat, q in raw_ext:
            q_str = str(q)
            if q_str in done_prompts:
                continue
            pending.append((next_idx, str(cat), q_str))
            next_idx += 1
            if len(pending) >= args.num_prompts:
                break

    if args.dual_gpu and args.worker_id < 0 and pending:
        if torch.cuda.device_count() >= 2:
            print(f"[Dual-GPU] Launching 2 parallel T4 workers for {len(pending):,} prompts...", flush=True)
            _launch_dual_gpu_workers(args, pending, shards_dir)
            sync_to_drive(drive_dir)
            pending = []
        else:
            print("[Dual-GPU] Fewer than 2 GPUs detected; running single-GPU mode.", flush=True)

    svd_warmstart_path: Optional[str] = None
    svd_drive_file = os.path.join(drive_dir, "svd_warmstart.pt") if drive_dir else None
    svd_local_file = os.path.join(shards_dir, "svd_warmstart.pt")
    if svd_drive_file and os.path.isfile(svd_drive_file) and not os.path.isfile(svd_local_file):
        _copy_if_newer(svd_drive_file, svd_local_file)

    # Load 14B if collecting prompts OR to compute lightweight SVD warm-start cache on GPU
    if pending or (not args.train_only and not args.extract_only and not os.path.isfile(svd_local_file)):
        dev_map = {"": 0} if (args.worker_id >= 0 or torch.cuda.device_count() == 1) else "auto"
        model_14b, tok_14b, _ = load_hf_14b_gpu(args.model_id, device_map=dev_map)
        if pending:
            collect_and_extract_gpu(
                model_14b,
                tok_14b,
                pending,
                shards_dir=shards_dir,
                drive_dir=drive_dir if args.worker_id < 0 else None,
                max_new_tokens=args.max_tokens,
                horizon=4,
                gen_batch_size=args.gen_batch_size,
                worker_id=args.worker_id,
            )
        if args.extract_only:
            del model_14b
            torch.cuda.empty_cache()
            return 0
        try:
            svd_warmstart_path = build_and_save_svd_warmstart(
                model_14b,
                shards_dir=shards_dir,
                drive_dir=drive_dir,
                d_draft=args.d_draft,
                max_vocab=args.max_vocab,
            )
        except Exception as exc:
            print(f"[Warm-Start] Could not compute SVD warm-start ({exc}); falling back to random init.", flush=True)
            svd_warmstart_path = None

        del model_14b
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    elif os.path.isfile(svd_local_file):
        svd_warmstart_path = svd_local_file

    if args.extract_only:
        return 0

    train_eagle_v2_on_gpu(
        shards_dir=shards_dir,
        drive_dir=drive_dir,
        svd_warmstart_path=svd_warmstart_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        d_draft=args.d_draft,
        num_blocks=args.num_blocks,
        max_vocab=args.max_vocab,
        dropout=args.dropout,
        weight_decay=args.weight_decay,
        kl_weight=args.kl_weight,
        feat_weight=args.feat_weight,
        use_ctx_attn=not args.no_ctx_attn,
        h_noise_std=args.h_noise,
        h_input_drop=args.h_drop,
        svd_lr_scale=args.svd_lr_scale,
        dual_gpu=args.dual_gpu,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
