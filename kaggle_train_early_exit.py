"""
Kaggle Dual-GPU Multi-Language Early-Exit Bridge & Common-Token Collector
=========================================================================
Collects balanced prompts from Hugging Face datasets:
  - 1,000 normal instructions (`databricks/databricks-dolly-15k`)
  - 1,000 prompts per coding language (`m-a-p/CodeFeedback-Filtered-Instruction`)
    across Python, JavaScript/TS, C/C++, Java, Go, Rust, SQL, Bash (configurable)

Extracts untouched 48-layer Qwen2.5-Coder-14B-Instruct teacher states on Kaggle T4 x2:
  - Part 1 hidden states at Layer 23 (`--exit-layer 24`)
  - Full 48L normalized hidden states (`out_norm`), top-16 logits, and authentic tokens
  - Updates `data/tiers/learned_14b_common.json` across ALL sampled languages

Trains & calibrates `models/early_exit_part1_24l.pt` (~31.5 MB) so Part 1 (0..23)
exits early whenever calibrated confidence >= 0.90 and escalates to Part 2 Backup (24..47)
only when confidence < 0.90 — keeping all 48 layers 100% intact.

Usage on Kaggle (T4 x2):
    !pip install -q bitsandbytes accelerate transformers datasets safetensors
    !python kaggle_train_early_exit.py --dual-gpu --per-lang 1000 --max-tokens 96 --epochs 20
"""

import argparse
import gc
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
from typing import Dict, List, Optional, Sequence, Tuple

if os.path.isdir("/kaggle/temp") and "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = "/kaggle/temp/hf_cache"

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.early_exit import EARLY_EXIT_MODEL_PATH, Part1EarlyExitBridge
from core.usage_tiers import UsageTierEngine
from kaggle_train_eagle import load_hf_14b_gpu
from train_eagle_head import download_public_dataset

TOP_K_TEACHER = 16

LANG_RULES: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...]]] = {
    "python": (
        ("```python", "```py\n"),
        ("python", "pandas", "numpy", "pytorch", "django", "flask", "def "),
    ),
    "javascript": (
        ("```javascript", "```js\n", "```typescript", "```ts\n", "```jsx", "```tsx"),
        ("javascript", "typescript", "node.js", "react", "const ", "function "),
    ),
    "cpp": (
        ("```cpp", "```c++", "```c\n"),
        ("c++", "std::", "#include <iostream>", "#include <stdio.h>", "vector<"),
    ),
    "java": (
        ("```java",),
        ("java", "public static void main", "system.out.println", "arraylist"),
    ),
    "go": (
        ("```go", "```golang"),
        ("golang", "func main()", "package main", "fmt.println"),
    ),
    "rust": (
        ("```rust", "```rs\n"),
        ("rust", "fn main()", "let mut ", "println!", "impl "),
    ),
    "sql": (
        ("```sql",),
        ("sql", "select ", "group by", "inner join", "create table"),
    ),
    "bash": (
        ("```bash", "```sh\n", "```shell"),
        ("bash", "shell script", "#!/bin/bash", "awk ", "sed ", "grep "),
    ),
}


def _detect_lang(query: str, answer: str, target_langs: Sequence[str]) -> Optional[str]:
    a_low = (answer or "").lower()
    q_low = (query or "").lower()
    for lang in target_langs:
        fences, _ = LANG_RULES.get(lang, ((), ()))
        if any(f in a_low for f in fences):
            return lang
    for lang in target_langs:
        _, kws = LANG_RULES.get(lang, ((), ()))
        if any(kw in q_low for kw in kws):
            return lang
    return None


def build_multilang_prompts(
    prompts_path: str,
    langs: List[str],
    per_lang: int = 1000,
    normal_count: int = 1000,
) -> List[Tuple[int, str, str]]:
    """
    Collect `normal_count` prompts from databricks-dolly-15k and `per_lang` prompts
    per coding language from Hugging Face `m-a-p/CodeFeedback-Filtered-Instruction`.
    """
    if os.path.isfile(prompts_path):
        try:
            with open(prompts_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if isinstance(cached, list) and len(cached) > 0:
                print(f"[Dataset] Reusing cached multi-language prompts ({len(cached):,}) -> {prompts_path}", flush=True)
                return [(int(r[0]), str(r[1]), str(r[2])) for r in cached]
        except Exception:
            pass

    from datasets import load_dataset

    buckets: Dict[str, List[str]] = {"normal": []}
    for lang in langs:
        buckets[lang] = []
    seen_prompts = set()

    # 1. Normal instructions from Hugging Face `databricks/databricks-dolly-15k`
    print(f"[Dataset] Streaming {normal_count} normal prompts from databricks/databricks-dolly-15k ...", flush=True)
    try:
        ds_dolly = load_dataset("databricks/databricks-dolly-15k", split="train", streaming=True)
        for row in ds_dolly:
            inst = str(row.get("instruction", "")).strip()
            ctx = str(row.get("context", "")).strip()
            if not inst:
                continue
            q = f"{inst}\n\nContext: {ctx}" if ctx else inst
            if 12 <= len(q) <= 1200 and q not in seen_prompts:
                seen_prompts.add(q)
                buckets["normal"].append(q)
                if len(buckets["normal"]) >= normal_count:
                    break
    except Exception as e:
        print(f"[Dataset Warn] Streaming dolly failed ({e}); falling back to download_public_dataset...", flush=True)
        download_public_dataset("dolly-15k")
        dolly_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "datasets", "databricks-dolly-15k.jsonl")
        if os.path.isfile(dolly_file):
            with open(dolly_file, "r", encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line)
                    inst = str(row.get("instruction", "")).strip()
                    ctx = str(row.get("context", "")).strip()
                    q = f"{inst}\n\nContext: {ctx}" if ctx else inst
                    if 12 <= len(q) <= 1200 and q not in seen_prompts:
                        seen_prompts.add(q)
                        buckets["normal"].append(q)
                        if len(buckets["normal"]) >= normal_count:
                            break

    # 2. Multi-language coding instructions from Hugging Face `m-a-p/CodeFeedback-Filtered-Instruction`
    needed_langs = [l for l in langs if len(buckets[l]) < per_lang]
    print(f"[Dataset] Streaming {per_lang}/lang for {needed_langs} from m-a-p/CodeFeedback-Filtered-Instruction ...", flush=True)
    scanned = 0
    try:
        ds_code = load_dataset("m-a-p/CodeFeedback-Filtered-Instruction", split="train", streaming=True)
        for row in ds_code:
            scanned += 1
            q = str(row.get("query", "")).strip()
            a = str(row.get("answer", "")).strip()
            if not q or len(q) < 12 or len(q) > 1200 or q in seen_prompts:
                continue
            lang = _detect_lang(q, a, needed_langs)
            if lang and len(buckets[lang]) < per_lang:
                seen_prompts.add(q)
                buckets[lang].append(q)
                if len(buckets[lang]) >= per_lang:
                    needed_langs = [l for l in langs if len(buckets[l]) < per_lang]
                    if not needed_langs:
                        break
            if scanned % 25000 == 0:
                counts_str = ", ".join(f"{k}={len(buckets[k])}" for k in ["normal"] + langs)
                print(f"[Dataset] Scanned {scanned:,} rows -> {counts_str}", flush=True)
            if scanned >= 200000:
                break
    except Exception as e:
        print(f"[Dataset Warn] Streaming CodeFeedback failed ({e})", flush=True)

    # Flatten deterministically in interleaved order so shards are balanced across languages
    flat: List[Tuple[int, str, str]] = []
    max_len = max(len(v) for v in buckets.values()) if buckets else 0
    all_keys = ["normal"] + list(langs)
    idx_counter = 0
    for pos in range(max_len):
        for k in all_keys:
            if pos < len(buckets[k]):
                flat.append((idx_counter, k, buckets[k][pos]))
                idx_counter += 1

    os.makedirs(os.path.dirname(os.path.abspath(prompts_path)), exist_ok=True)
    with open(prompts_path, "w", encoding="utf-8") as f:
        json.dump(flat, f)

    counts_str = ", ".join(f"{k}={len(buckets[k])}" for k in all_keys)
    print(f"[Dataset] Balanced prompt set ready ({len(flat):,} total): {counts_str}", flush=True)
    return flat


def _done_indices(states_dir: str) -> set:
    done = set()
    for p in glob.glob(os.path.join(states_dir, "ee_shard_*.pt")):
        try:
            d = torch.load(p, map_location="cpu", weights_only=True)
        except TypeError:
            d = torch.load(p, map_location="cpu")
        for idx in d.get("prompt_indices", []):
            done.add(int(idx))
    return done


def _resolve_dirs(states_dir: Optional[str], prompts_file: Optional[str]) -> Tuple[str, str, str]:
    base_tmp = "/kaggle/temp" if os.path.isdir("/kaggle/temp") else "/tmp"
    s_dir = os.path.abspath(states_dir or os.path.join(base_tmp, "early_exit_shards"))
    p_file = os.path.abspath(prompts_file or os.path.join(base_tmp, "multilang_prompts.json"))
    lm_file = os.path.join(base_tmp, "qwen14b_lm_head.pt")
    os.makedirs(s_dir, exist_ok=True)
    return s_dir, p_file, lm_file


def extract_early_exit_shards(
    model_id: str,
    prompts: List[Tuple[int, str, str]],
    states_dir: str,
    lm_head_save_path: str,
    exit_layer: int = 24,
    max_new_tokens: int = 96,
    gen_batch_size: int = 8,
    worker_id: int = -1,
    device_map: object = "auto",
) -> None:
    model, tokenizer, _use_4bit = load_hf_14b_gpu(model_id, device_map=device_map)
    try:
        dev = model.get_input_embeddings().weight.device
    except Exception:
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if dev.type == "meta":
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    n_layers = int(getattr(model.config, "num_hidden_layers", 48))
    if exit_layer <= 0 or exit_layer >= n_layers:
        raise ValueError(f"exit_layer must be in 1..{n_layers - 1}, got {exit_layer}")

    # Save frozen FP16 lm_head once so training never needs to reload the 14B model
    if worker_id in (-1, 0) and not os.path.isfile(lm_head_save_path):
        with torch.no_grad():
            lm_w = model.lm_head.weight.detach().half().cpu().clone()
        torch.save(lm_w, lm_head_save_path + ".tmp")
        os.replace(lm_head_save_path + ".tmp", lm_head_save_path)
        print(f"[Extract] Saved FP16 lm_head ({lm_w.shape}) -> {lm_head_save_path}", flush=True)

    # Register forward hooks at Layer (exit_layer - 1) and final RMSNorm
    captured: Dict[str, torch.Tensor] = {}

    def _hook_part1(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured["part1"] = h.detach()

    def _hook_final_norm(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured["final_norm"] = h.detach()

    h1 = model.model.layers[exit_layer - 1].register_forward_hook(_hook_part1)
    h2 = model.model.norm.register_forward_hook(_hook_final_norm)

    tag = f"T4-{worker_id}" if worker_id >= 0 else "GPU"
    w_prefix = f"ee_shard_w{worker_id}_" if worker_id >= 0 else "ee_shard_"
    existing = sorted(glob.glob(os.path.join(states_dir, f"{w_prefix}*.pt")))
    shard_num = len(existing) + 1

    buf_p1: List[torch.Tensor] = []
    buf_fn: List[torch.Tensor] = []
    buf_tok: List[torch.Tensor] = []
    buf_top_id: List[torch.Tensor] = []
    buf_top_p: List[torch.Tensor] = []
    buf_idx: List[int] = []
    observed_tokens: List[int] = []

    usage_engine = UsageTierEngine.get_instance() if worker_id in (-1, 0) else None
    t0 = time.perf_counter()
    processed = 0

    def _flush():
        nonlocal shard_num, buf_p1, buf_fn, buf_tok, buf_top_id, buf_top_p, buf_idx, observed_tokens
        if not buf_p1:
            return
        sp = os.path.join(states_dir, f"{w_prefix}{shard_num:05d}.pt")
        payload = {
            "h_part1": torch.cat(buf_p1, dim=0),
            "h_final_norm": torch.cat(buf_fn, dim=0),
            "target_ids": torch.cat(buf_tok, dim=0),
            "top_ids": torch.cat(buf_top_id, dim=0),
            "top_probs": torch.cat(buf_top_p, dim=0),
            "prompt_indices": list(buf_idx),
        }
        torch.save(payload, sp + ".tmp")
        os.replace(sp + ".tmp", sp)
        shard_num += 1
        if usage_engine is not None and observed_tokens:
            usage_engine.record_14b_tokens(observed_tokens)
        buf_p1, buf_fn, buf_tok, buf_top_id, buf_top_p, buf_idx, observed_tokens = [], [], [], [], [], [], []

    try:
        tokenizer.padding_side = "left"
        for b_start in range(0, len(prompts), gen_batch_size):
            batch = prompts[b_start : b_start + gen_batch_size]
            chat_strs = [
                f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
                for _, _, q in batch
            ]
            enc = tokenizer(chat_strs, return_tensors="pt", padding=True, truncation=True, max_length=384).to(dev)
            in_len = int(enc["input_ids"].shape[1])

            with torch.inference_mode():
                gen_out = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            # Build dense non-padded sequences [prompt + generated] for clean teacher forward
            for r_i, (p_idx, _lang, _q) in enumerate(batch):
                row_ids = gen_out[r_i]
                # Find prompt start (non-pad)
                attn_row = enc["attention_mask"][r_i]
                p_start = int((attn_row == 0).sum().item())
                seq = row_ids[p_start:]
                # Trim trailing EOS/pad past first EOS
                gen_part = row_ids[in_len:]
                eos_mask = (gen_part == tokenizer.eos_token_id) | (gen_part == tokenizer.pad_token_id)
                if eos_mask.any():
                    first_stop = int(torch.nonzero(eos_mask, as_tuple=False)[0].item())
                    gen_len = max(1, first_stop + 1)
                    seq = torch.cat([row_ids[p_start:in_len], gen_part[:gen_len]], dim=0)
                else:
                    gen_len = int(gen_part.numel())

                if gen_len < 4:
                    buf_idx.append(p_idx)
                    continue

                seq_in = seq[:-1].unsqueeze(0)
                ans_start_pos = (in_len - p_start) - 1
                with torch.inference_mode():
                    captured.clear()
                    out = model(input_ids=seq_in, use_cache=False)
                    logits_ans = out.logits[0, ans_start_pos:].float()
                    h1_ans = captured["part1"][0, ans_start_pos:].half().cpu()
                    fn_ans = captured["final_norm"][0, ans_start_pos:].half().cpu()
                    probs = F.softmax(logits_ans, dim=-1)
                    top_p, top_id = torch.topk(probs, k=TOP_K_TEACHER, dim=-1)
                    tgt = seq[ans_start_pos + 1 :].to(torch.int32).cpu()

                buf_p1.append(h1_ans)
                buf_fn.append(fn_ans)
                buf_tok.append(tgt)
                buf_top_id.append(top_id.to(torch.int32).cpu())
                buf_top_p.append(top_p.half().cpu())
                buf_idx.append(p_idx)
                observed_tokens.extend(tgt.tolist())

            processed += len(batch)
            if len(buf_idx) >= 32:
                _flush()
            if processed % 64 == 0 or (b_start + gen_batch_size) >= len(prompts):
                elapsed_m = (time.perf_counter() - t0) / 60.0
                rate = processed / max(elapsed_m, 1e-3)
                eta_m = (len(prompts) - processed) / max(rate, 1e-3)
                print(f"[{tag} Extract {processed:4d}/{len(prompts)}] elapsed={elapsed_m:.1f}m | eta={eta_m:.1f}m", flush=True)
        _flush()
    finally:
        h1.remove()
        h2.remove()
        del model
        gc.collect()
        torch.cuda.empty_cache()


def _launch_dual_gpu_extract(args, pending: List[Tuple[int, str, str]], states_dir: str, lm_head_path: str) -> None:
    p_file = os.path.join(states_dir, "_pending_prompts.json")
    with open(p_file, "w", encoding="utf-8") as f:
        json.dump(pending, f)

    n_workers = min(2, torch.cuda.device_count())
    procs: List[Tuple[int, subprocess.Popen, threading.Thread]] = []

    def _stream(wid: int, pipe):
        for line in iter(pipe.readline, ""):
            print(f"[T4-{wid}] {line}", end="", flush=True)
        pipe.close()

    for wid in range(n_workers):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(wid)
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--stage", "extract",
            "--teacher-model", args.teacher_model,
            "--exit-layer", str(args.exit_layer),
            "--max-tokens", str(args.max_tokens),
            "--gen-batch-size", str(args.gen_batch_size),
            "--states-dir", states_dir,
            "--prompts-file", p_file,
            "--worker-id", str(wid),
            "--num-workers", str(n_workers),
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
        t = threading.Thread(target=_stream, args=(wid, proc.stdout), daemon=True)
        t.start()
        procs.append((wid, proc, t))

    failed = []
    for wid, proc, t in procs:
        rc = proc.wait()
        t.join(timeout=5.0)
        if rc != 0:
            failed.append((wid, rc))
    if failed:
        raise RuntimeError(f"Dual-GPU extraction worker(s) failed: {failed}")

    # Consolidate learned tokens from all shards into learned_14b_common.json
    ue = UsageTierEngine.get_instance()
    all_toks: List[int] = []
    for sp in sorted(glob.glob(os.path.join(states_dir, "ee_shard_*.pt"))):
        try:
            d = torch.load(sp, map_location="cpu", weights_only=True)
        except TypeError:
            d = torch.load(sp, map_location="cpu")
        all_toks.extend(d["target_ids"].tolist())
    if all_toks:
        ue.record_14b_tokens(all_toks)
        print(f"[Tiers] Updated learned_14b_common.json ({len(ue.learned_14b_set):,} unique tokens total)", flush=True)


def _ensure_lm_head(teacher_model: str, lm_head_path: str) -> torch.Tensor:
    if os.path.isfile(lm_head_path):
        try:
            return torch.load(lm_head_path, map_location="cpu", weights_only=True)
        except TypeError:
            return torch.load(lm_head_path, map_location="cpu")
    model, _, _ = load_hf_14b_gpu(teacher_model, device_map={"": 0})
    lm_w = model.lm_head.weight.detach().half().cpu().clone()
    torch.save(lm_w, lm_head_path)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return lm_w


def train_early_exit_bridge(
    states_dir: str,
    lm_head_path: str,
    teacher_model: str,
    exit_layer: int = 24,
    d_inner: int = 1024,
    epochs: int = 20,
    batch_size: int = 256,
    lr: float = 3e-4,
    save_path: str = EARLY_EXIT_MODEL_PATH,
) -> str:
    shard_paths = sorted(glob.glob(os.path.join(states_dir, "ee_shard_*.pt")))
    if not shard_paths:
        raise RuntimeError(f"No early-exit shards found in {states_dir}")

    p1_list, fn_list, tid_list, top_id_list, top_p_list = [], [], [], [], []
    for sp in shard_paths:
        try:
            d = torch.load(sp, map_location="cpu", weights_only=True)
        except TypeError:
            d = torch.load(sp, map_location="cpu")
        if d["h_part1"].numel() == 0:
            continue
        p1_list.append(d["h_part1"])
        fn_list.append(d["h_final_norm"])
        tid_list.append(d["target_ids"])
        top_id_list.append(d["top_ids"])
        top_p_list.append(d["top_probs"])

    H1 = torch.cat(p1_list, dim=0)
    HFN = torch.cat(fn_list, dim=0)
    TGT = torch.cat(tid_list, dim=0).long()
    TOP_ID = torch.cat(top_id_list, dim=0).long()
    TOP_P = torch.cat(top_p_list, dim=0)
    N = int(H1.size(0))
    d_model = int(H1.size(1))
    print(f"[Train] Loaded {N:,} multi-language states ({len(shard_paths)} shards, d_model={d_model})", flush=True)

    perm = torch.randperm(N, generator=torch.Generator().manual_seed(42))
    val_n = max(1024, min(N // 20, 8192))
    val_idx = perm[:val_n]
    tr_idx = perm[val_n:]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lm_head_w = _ensure_lm_head(teacher_model, lm_head_path).to(dev)
    if dev.type == "cpu":
        lm_head_w = lm_head_w.float()

    bridge = Part1EarlyExitBridge(d_model=d_model, d_inner=d_inner, exit_layer=exit_layer, dropout=0.05).to(dev)
    opt = torch.optim.AdamW(bridge.parameters(), lr=lr, weight_decay=0.02)
    steps_per_ep = max(1, math.ceil(tr_idx.numel() / batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * steps_per_ep), eta_min=lr * 0.05)

    best_val_top1 = -1.0
    for ep in range(1, epochs + 1):
        bridge.train()
        ep_perm = tr_idx[torch.randperm(tr_idx.numel())]
        tot_loss = 0.0
        n_b = 0
        for s in range(0, ep_perm.numel(), batch_size):
            b = ep_perm[s : s + batch_size]
            x1 = H1[b].to(dev, non_blocking=True).float()
            xf = HFN[b].to(dev, non_blocking=True).float()
            yt = TGT[b].to(dev, non_blocking=True)
            tid_k = TOP_ID[b].to(dev, non_blocking=True)
            tp_k = TOP_P[b].to(dev, non_blocking=True).float()

            h_exit = bridge(x1)
            cos_loss = (1.0 - F.cosine_similarity(h_exit, xf, dim=-1)).mean()
            h_in = h_exit.half() if dev.type == "cuda" else h_exit
            logits = F.linear(h_in, lm_head_w).float()
            log_probs = F.log_softmax(logits, dim=-1)
            ce_loss = F.nll_loss(log_probs, yt)
            kl_loss = -(tp_k * log_probs.gather(dim=-1, index=tid_k)).sum(dim=-1).mean()
            loss = 0.65 * kl_loss + 0.35 * ce_loss + 0.50 * cos_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_loss += float(loss.item())
            n_b += 1

        # Validation
        bridge.eval()
        val_hits = 0
        with torch.no_grad():
            for s in range(0, val_idx.numel(), batch_size):
                b = val_idx[s : s + batch_size]
                h_exit = bridge(H1[b].to(dev).float())
                h_in = h_exit.half() if dev.type == "cuda" else h_exit
                logits = F.linear(h_in, lm_head_w).float()
                preds = logits.argmax(dim=-1)
                val_hits += int((preds == TGT[b].to(dev)).sum().item())
        val_acc = val_hits / max(1, val_idx.numel())
        print(f"[Train Ep {ep:02d}/{epochs}] loss={tot_loss/max(n_b,1):.4f} | val_top1={val_acc*100:.2f}%", flush=True)
        if val_acc > best_val_top1:
            best_val_top1 = val_acc
            bridge.save_checkpoint(save_path, meta={"val_top1_pct": round(val_acc * 100.0, 2), "train_tokens": N})

    # Reload best & calibrate softmax temperature T on validation split so conf >= 0.90 means >= 90% real 48L accuracy
    best = Part1EarlyExitBridge.load_checkpoint(save_path).to(dev)
    best.eval()
    val_logits_list = []
    val_correct_list = []
    with torch.no_grad():
        for s in range(0, val_idx.numel(), batch_size):
            b = val_idx[s : s + batch_size]
            h_exit = best(H1[b].to(dev).float())
            h_in = h_exit.half() if dev.type == "cuda" else h_exit
            lg = F.linear(h_in, lm_head_w).float()
            val_logits_list.append(lg.cpu())
            val_correct_list.append((lg.argmax(dim=-1).cpu() == TGT[b]))

    v_lg = torch.cat(val_logits_list, dim=0)
    v_ok = torch.cat(val_correct_list, dim=0)
    chosen_T = 1.0
    best_cov = -1.0
    for cand_T in [0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.8, 2.1, 2.5]:
        probs = F.softmax(v_lg / cand_T, dim=-1)
        maxp = probs.max(dim=-1).values
        mask90 = maxp >= 0.90
        cov = float(mask90.float().mean().item())
        acc90 = float(v_ok[mask90].float().mean().item()) if mask90.any() else 0.0
        print(f"[Calib T={cand_T:.2f}] conf>=0.90 coverage={cov*100:.1f}% | precision={acc90*100:.1f}%", flush=True)
        if acc90 >= 0.90 and cov > best_cov:
            best_cov = cov
            chosen_T = cand_T

    best.calib_temperature.fill_(chosen_T)
    best.save_checkpoint(save_path, meta={
        "val_top1_pct": round(best_val_top1 * 100.0, 2),
        "calib_temperature": chosen_T,
        "cov_at_90pct": round(max(0.0, best_cov) * 100.0, 2),
        "train_tokens": N,
    })
    if os.path.isdir("/kaggle/working"):
        shutil.copy2(save_path, "/kaggle/working/early_exit_part1_24l.pt")
    print(f"[Done] Saved calibrated Part 1 Early-Exit Bridge (T={chosen_T:.2f}) -> {save_path}", flush=True)
    return save_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Kaggle Multi-Language Part-1 Early-Exit Bridge Trainer")
    parser.add_argument("--stage", choices=["all", "extract", "train"], default="all")
    parser.add_argument("--teacher-model", type=str, default="Qwen/Qwen2.5-Coder-14B-Instruct")
    parser.add_argument("--exit-layer", type=int, default=24, help="Part 1 layer count (default: 24 -> Layers 0..23)")
    parser.add_argument("--langs", type=str, default="python,javascript,cpp,java,sql,go", help="Comma-separated coding languages")
    parser.add_argument("--per-lang", type=int, default=1000, help="Questions per coding language")
    parser.add_argument("--normal-count", type=int, default=1000, help="Normal English questions from Dolly-15k")
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--gen-batch-size", type=int, default=8)
    parser.add_argument("--d-inner", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--dual-gpu", action="store_true")
    parser.add_argument("--states-dir", type=str, default=None)
    parser.add_argument("--prompts-file", type=str, default=None)
    parser.add_argument("--save-path", type=str, default=EARLY_EXIT_MODEL_PATH)
    parser.add_argument("--worker-id", type=int, default=-1, help=argparse.SUPPRESS)
    parser.add_argument("--num-workers", type=int, default=1, help=argparse.SUPPRESS)
    args = parser.parse_args()

    states_dir, default_prompts_file, lm_head_path = _resolve_dirs(args.states_dir, args.prompts_file)
    langs = [x.strip().lower() for x in args.langs.split(",") if x.strip()]

    if args.stage in ("all", "extract"):
        if not torch.cuda.is_available():
            print("[!] CUDA GPU required for extraction.", flush=True)
            return 1
        if args.prompts_file and os.path.isfile(args.prompts_file):
            with open(args.prompts_file, "r", encoding="utf-8") as f:
                raw_p = json.load(f)
            all_p = [(int(r[0]), str(r[1]), str(r[2])) for r in raw_p]
        else:
            all_p = build_multilang_prompts(default_prompts_file, langs=langs, per_lang=args.per_lang, normal_count=args.normal_count)

        done_ids = _done_indices(states_dir)
        if args.worker_id >= 0 and args.num_workers > 1:
            pending = [p for p in all_p[args.worker_id :: args.num_workers] if p[0] not in done_ids]
        else:
            pending = [p for p in all_p if p[0] not in done_ids]

        if args.dual_gpu and args.worker_id < 0 and pending and torch.cuda.device_count() >= 2:
            _launch_dual_gpu_extract(args, pending, states_dir, lm_head_path)
        elif pending:
            dev_map = {"": 0} if (args.worker_id >= 0 or torch.cuda.device_count() == 1) else "auto"
            extract_early_exit_shards(
                args.teacher_model,
                pending,
                states_dir=states_dir,
                lm_head_save_path=lm_head_path,
                exit_layer=args.exit_layer,
                max_new_tokens=args.max_tokens,
                gen_batch_size=args.gen_batch_size,
                worker_id=args.worker_id,
                device_map=dev_map,
            )
        if args.worker_id >= 0 or args.stage == "extract":
            return 0

    if args.stage in ("all", "train"):
        train_early_exit_bridge(
            states_dir=states_dir,
            lm_head_path=lm_head_path,
            teacher_model=args.teacher_model,
            exit_layer=args.exit_layer,
            d_inner=args.d_inner,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            save_path=args.save_path,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
