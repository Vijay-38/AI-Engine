"""
Option A: Collect 14B Trajectories, Extract Hidden States, & Train EAGLE Head
===========================================================================
Pipeline stages (each resume-safe and checkpointed on disk):
  Stage 1 (--collect N): Collect N (prompt, response_token_ids) trajectories from
    the 14B model into `data/tiers/corpus_14b.jsonl` (and learned vocab counts).
  Stage 2 (--extract-states): Run single-sweep causal batched passes through
    `UnifiedForwardEngine` (`model_14b_optimized.myai`) to extract exact 48-layer
    normalized hidden states h_norm (FP16) into `data/tiers/eagle_states.pt`.
  Stage 3 (--train): Train `EagleMultiTokenHead` over the active ~16K-20K
    empirical 14B vocabulary using multi-step horizon loss and scheduled sampling,
    saving `models/eagle_14b_head.pt`.

Example end-to-end run:
    python train_eagle_head.py --collect 15 --max-tokens 80 --extract-states --train --epochs 15 --threads 8
"""

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.eagle_head import (
    CORPUS_14B_FILE,
    EAGLE_MODEL_PATH,
    EAGLE_STATES_FILE,
    EagleMultiTokenHead,
    EagleVocabMapper,
)
from core.hardware import enable_all_cpu_cores
from core.tokenizer import get_tokenizer
from core.usage_tiers import UsageTierEngine

DATASETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "datasets")
INTERNET_PROMPTS_FILE = os.path.join(DATASETS_DIR, "internet_prompts.json")

HF_DATASET_URLS = {
    "dolly-15k": (
        "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl",
        "databricks-dolly-15k.jsonl",
    ),
    "codealpaca": (
        "https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k/resolve/main/code_alpaca_20k.json",
        "code_alpaca_20k.json",
    ),
}


def download_public_dataset(choice: str) -> List[Tuple[str, str]]:
    """Download public Hugging Face prompt datasets and save interleaved deduplicated prompts."""
    import requests

    os.makedirs(DATASETS_DIR, exist_ok=True)
    targets = ["dolly-15k", "codealpaca"] if choice == "both" else [choice]
    per_source: List[List[Tuple[str, str]]] = []
    seen: Set[str] = set()

    for name in targets:
        url, fname = HF_DATASET_URLS[name]
        local_path = os.path.join(DATASETS_DIR, fname)
        if not os.path.isfile(local_path):
            print(f"[Download] Fetching {name} from {url} ...", flush=True)
            with requests.get(url, stream=True, timeout=120) as resp:
                resp.raise_for_status()
                tmp_path = local_path + ".tmp"
                with open(tmp_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
                os.replace(tmp_path, local_path)
            print(f"[Download] Saved {local_path} ({os.path.getsize(local_path) / (1024**2):.2f} MB)", flush=True)
        else:
            print(f"[Download] Using cached {local_path}", flush=True)

        source_items: List[Tuple[str, str]] = []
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
                    cat = str(row.get("category", name)).strip() or name
                    if not instr:
                        continue
                    prompt = f"{instr}\n\nContext: {ctx[:600]}" if ctx else instr
                    if prompt not in seen:
                        seen.add(prompt)
                        source_items.append((cat, prompt))
        else:
            with open(local_path, "r", encoding="utf-8") as f:
                rows = json.load(f)
            for row in rows:
                instr = str(row.get("instruction", "")).strip()
                inp = str(row.get("input", "")).strip()
                if not instr:
                    continue
                prompt = f"{instr}\n\nInput: {inp[:600]}" if inp else instr
                if prompt not in seen:
                    seen.add(prompt)
                    source_items.append((name, prompt))
        per_source.append(source_items)

    # Interleave sources evenly (e.g., 50/50 dolly-15k + codealpaca) so partial runs stay balanced
    prompts_out: List[Tuple[str, str]] = []
    max_len = max((len(lst) for lst in per_source), default=0)
    for idx in range(max_len):
        for lst in per_source:
            if idx < len(lst):
                prompts_out.append(lst[idx])

    with open(INTERNET_PROMPTS_FILE, "w", encoding="utf-8") as f:
        json.dump(prompts_out, f)
    print(f"[Download] Indexed {len(prompts_out):,} balanced internet prompts -> {INTERNET_PROMPTS_FILE}", flush=True)
    return prompts_out


def load_corpus_records() -> List[Dict]:
    """Load existing 14B sequence records from corpus_14b.jsonl."""
    records: List[Dict] = []
    if not os.path.isfile(CORPUS_14B_FILE):
        return records
    with open(CORPUS_14B_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except Exception:
                pass
    return records


def collect_14b_corpus(
    num_prompts: int,
    max_tokens: int,
    threads: int,
    myai_path: str,
    backend_pref: str = "auto",
    use_internet_prompts: bool = False,
    target_model: Optional[str] = None,
    draft_model: Optional[str] = None,
) -> None:
    """Collect real 14B (prompt, token_ids) completions into corpus_14b.jsonl."""
    from profile_14b_vocab import (
        QUESTIONS_BANK,
        append_corpus_record,
        run_myai_question,
        run_speculative_question,
    )

    prompt_pool: List[Tuple[int, str, str]] = []
    if use_internet_prompts and os.path.isfile(INTERNET_PROMPTS_FILE):
        with open(INTERNET_PROMPTS_FILE, "r", encoding="utf-8") as f:
            raw_ext = json.load(f)
        prompt_pool.extend((100000 + i, str(cat), str(q)) for i, (cat, q) in enumerate(raw_ext))
    prompt_pool.extend((idx, cat, q) for idx, (cat, q) in enumerate(QUESTIONS_BANK))

    existing = load_corpus_records()
    done_indices: Set[int] = {int(r["index"]) for r in existing if "index" in r}
    pending = [(idx, cat, q) for idx, cat, q in prompt_pool if idx not in done_indices]
    if not pending or num_prompts <= 0:
        print(f"[Stage 1] Corpus already has {len(existing)} sequences (pending={len(pending)}).", flush=True)
        return

    batch = pending[:num_prompts]
    tokenizer = get_tokenizer()
    usage_engine = UsageTierEngine.get_instance()
    ctx_size = max(512, min(4096, max_tokens + 128))

    backend_mode = backend_pref
    started_server = False
    engine = None
    port = 11435

    if backend_mode in ("auto", "speculative"):
        from core.native_backend import (
            INDEPENDENT_PORT,
            is_backend_healthy,
            start_independent_runner,
            stop_independent_runner,
        )
        from core.generator import HF_14B_Q2_MODEL

        resolved_target = target_model or HF_14B_Q2_MODEL
        resolved_draft = draft_model or "qwen2.5-coder:0.5b"

        port = INDEPENDENT_PORT
        if is_backend_healthy(port):
            backend_mode = "speculative"
            print(f"[Stage 1] Reusing healthy Speculative C++ engine on port {port}.", flush=True)
        else:
            print(f"[Stage 1] Starting Speculative C++ engine for {len(batch)} sequences...", flush=True)
            url = start_independent_runner(
                resolved_target,
                port=port,
                ctx_size=ctx_size,
                threads=threads,
                draft_model=resolved_draft,
                wait_ready_sec=180.0,
            )
            if url:
                backend_mode = "speculative"
                started_server = True
            elif backend_mode == "speculative":
                raise RuntimeError("Failed to start native speculative runner.")
            else:
                print("[Stage 1] Speculative runner unavailable; falling back to .myai engine.", flush=True)
                backend_mode = "myai"

    if backend_mode == "myai":
        from core.unified_model import UnifiedForwardEngine

        engine = UnifiedForwardEngine(myai_path, max_context=ctx_size, threads=threads)

    try:
        for step_num, (q_idx, cat, question) in enumerate(batch, 1):
            if backend_mode == "speculative":
                gen_ids, elapsed, tok_s = run_speculative_question(question, max_tokens, port, tokenizer)
            else:
                gen_ids, elapsed, tok_s = run_myai_question(engine, question, max_tokens, tokenizer)
            append_corpus_record(q_idx, cat, question, gen_ids)
            usage_engine.record_14b_tokens(gen_ids)
            print(
                f"[Collect {step_num:>3}/{len(batch)} | Q{q_idx + 1:>4} | {cat:<12}] "
                f"len={len(gen_ids):>3} toks | {elapsed:5.1f}s ({tok_s:4.2f} tok/s)",
                flush=True,
            )
    finally:
        if started_server:
            from core.native_backend import stop_independent_runner
            stop_independent_runner()
        if engine is not None:
            engine.close()


def extract_hidden_states_cache(
    myai_path: str,
    threads: int,
    horizon: int = 4,
    max_seq_extract: int = 0,
) -> None:
    """
    Run single-sweep batched causal forward passes through UnifiedForwardEngine
    to extract authentic 48-layer normalized hidden states h_norm (FP16) aligned
    with multi-step targets [t_{i+1}, t_{i+2}, ..., t_{i+1+horizon}].
    """
    records = load_corpus_records()
    if not records:
        print("[Stage 2] No sequences found in corpus_14b.jsonl. Run --collect N first.", flush=True)
        return

    cached_h_chunks: List[torch.Tensor] = []
    cached_win_chunks: List[torch.Tensor] = []
    cached_seq_ids: List[torch.Tensor] = []
    done_indices: Set[int] = set()

    if os.path.isfile(EAGLE_STATES_FILE):
        try:
            old = torch.load(EAGLE_STATES_FILE, map_location="cpu", weights_only=False)
            done_indices = set(int(x) for x in old.get("done_indices", []))
            if old.get("h_norm") is not None and old["h_norm"].numel() > 0:
                cached_h_chunks.append(old["h_norm"])
                cached_win_chunks.append(old["tok_windows"])
                cached_seq_ids.append(old["seq_ids"])
        except Exception:
            done_indices = set()

    pending = [r for r in records if int(r.get("index", -1)) not in done_indices and len(r.get("token_ids", [])) > horizon + 2]
    if max_seq_extract > 0:
        pending = pending[:max_seq_extract]

    if not pending:
        total_samples = sum(t.size(0) for t in cached_h_chunks)
        print(f"[Stage 2] All {len(done_indices)} sequences already extracted ({total_samples:,} training samples).", flush=True)
        return

    from core.unified_model import UnifiedForwardEngine

    tokenizer = get_tokenizer()
    max_seq_len = max(
        len(tokenizer.encode(f"<|im_start|>user\n{r['prompt']}<|im_end|>\n<|im_start|>assistant\n")) + len(r["token_ids"])
        for r in pending
    )
    engine = UnifiedForwardEngine(myai_path, max_context=min(max(512, max_seq_len + 16), 2048), threads=threads)

    try:
        for step_i, rec in enumerate(pending, 1):
            q_idx = int(rec["index"])
            chatml_prompt = f"<|im_start|>user\n{rec['prompt']}<|im_end|>\n<|im_start|>assistant\n"
            prompt_ids = tokenizer.encode(chatml_prompt)
            resp_ids = [int(t) for t in rec["token_ids"]]
            full_ids = prompt_ids + resp_ids
            p_len = len(prompt_ids)

            t0 = time.perf_counter()
            h_all = engine.extract_causal_hidden_states(full_ids)  # (L, 5120) FP16
            elapsed = time.perf_counter() - t0
            usable_end = min(h_all.size(0), len(full_ids)) - (horizon + 1)
            start_i = max(0, p_len - 1)
            if usable_end <= start_i:
                done_indices.add(q_idx)
                continue

            h_slices = []
            win_rows = []
            for pos in range(start_i, usable_end):
                h_slices.append(h_all[pos])
                # [input tok t_{pos+1}, target_1 t_{pos+2}, ..., target_H t_{pos+1+H}]
                win_rows.append(full_ids[pos + 1 : pos + 2 + horizon])

            h_tensor = torch.stack(h_slices, dim=0).half().cpu()
            w_tensor = torch.tensor(win_rows, dtype=torch.long)
            s_tensor = torch.full((h_tensor.size(0),), q_idx, dtype=torch.long)

            cached_h_chunks.append(h_tensor)
            cached_win_chunks.append(w_tensor)
            cached_seq_ids.append(s_tensor)
            done_indices.add(q_idx)

            print(
                f"[Extract {step_i:>3}/{len(pending)} | Q{q_idx + 1:>4}] "
                f"extracted {h_tensor.size(0):>3} states (full len={len(full_ids):>3}) in {elapsed:5.2f}s",
                flush=True,
            )

            # Checkpoint every 5 sequences cleanly
            if step_i % 5 == 0 or step_i == len(pending):
                _save_states_cache(done_indices, cached_h_chunks, cached_win_chunks, cached_seq_ids)
    finally:
        engine.close()


def _save_states_cache(
    done_indices: Set[int],
    h_chunks: List[torch.Tensor],
    win_chunks: List[torch.Tensor],
    seq_chunks: List[torch.Tensor],
) -> None:
    os.makedirs(os.path.dirname(EAGLE_STATES_FILE), exist_ok=True)
    payload = {
        "done_indices": sorted(list(done_indices)),
        "h_norm": torch.cat(h_chunks, dim=0) if h_chunks else torch.empty(0, dtype=torch.float16),
        "tok_windows": torch.cat(win_chunks, dim=0) if win_chunks else torch.empty(0, dtype=torch.long),
        "seq_ids": torch.cat(seq_chunks, dim=0) if seq_chunks else torch.empty(0, dtype=torch.long),
    }
    tmp = EAGLE_STATES_FILE + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, EAGLE_STATES_FILE)


def train_eagle_model(
    epochs: int = 18,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    d_draft: int = 512,
    max_vocab: int = 20000,
    threads: int = 8,
) -> Dict[str, float]:
    """Train EagleMultiTokenHead on extracted 14B hidden states and save models/eagle_14b_head.pt."""
    if not os.path.isfile(EAGLE_STATES_FILE):
        raise FileNotFoundError(f"Missing {EAGLE_STATES_FILE}. Run --extract-states first.")

    torch.set_num_threads(max(1, threads))
    data = torch.load(EAGLE_STATES_FILE, map_location="cpu", weights_only=False)
    h_all: torch.Tensor = data["h_norm"]
    win_raw: torch.Tensor = data["tok_windows"]
    seq_ids: torch.Tensor = data["seq_ids"]

    total_n = h_all.size(0)
    if total_n < 32:
        raise RuntimeError(f"Need at least 32 hidden-state samples to train, got {total_n}.")

    # Build empirical vocab counts combining learned_14b_common.json + extracted target tokens
    extra_counts: Dict[int, int] = {}
    for tid in win_raw.view(-1).tolist():
        if tid >= 0:
            extra_counts[tid] = extra_counts.get(tid, 0) + 1
    mapper = EagleVocabMapper.build_from_empirical(max_vocab=max_vocab, extra_counts=extra_counts)
    win_compact = mapper.encode_tensor(win_raw)

    # Sequence-level 90/10 train/val split so validation tests unseen answers
    unique_seqs = sorted(set(seq_ids.tolist()))
    rng = random.Random(42)
    rng.shuffle(unique_seqs)
    if len(unique_seqs) >= 5:
        n_val_seqs = max(1, int(round(len(unique_seqs) * 0.15)))
        val_seq_set = set(unique_seqs[:n_val_seqs])
        val_mask = torch.tensor([s in val_seq_set for s in seq_ids.tolist()], dtype=torch.bool)
        train_mask = ~val_mask
    else:
        n_val = max(1, total_n // 10)
        perm = torch.randperm(total_n)
        val_mask = torch.zeros(total_n, dtype=torch.bool)
        val_mask[perm[:n_val]] = True
        train_mask = ~val_mask

    h_train, w_train = h_all[train_mask], win_compact[train_mask]
    h_val, w_val = h_all[val_mask], win_compact[val_mask]

    model = EagleMultiTokenHead(
        vocab_mapper=mapper,
        d_model=h_all.size(1),
        d_draft=d_draft,
    )
    param_count = sum(p.numel() for p in model.parameters())
    print("=" * 84)
    print("  EAGLE-14B HIDDEN-STATE PREDICTOR TRAINING")
    print("=" * 84)
    print(f"• Samples: train={h_train.size(0):,} | val={h_val.size(0):,} | seqs={len(unique_seqs)}")
    print(f"• Active Compact Vocab: {mapper.size:,} tokens | d_model={h_all.size(1)} -> d_draft={d_draft}")
    print(f"• Model Parameters:     {param_count:,} (~{param_count * 2 / (1024 ** 2):.1f} MB FP16)", flush=True)

    horizon = w_train.size(1) - 1
    step_weights = [1.0 / (1.3 ** k) for k in range(horizon)]
    weight_norm = sum(step_weights)
    step_weights = [w / weight_norm for w in step_weights]

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    total_steps = max(1, epochs * math.ceil(h_train.size(0) / batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.05)

    best_val_top1 = -1.0
    best_metrics: Dict[str, float] = {}

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(h_train.size(0))
        epoch_loss = 0.0
        n_batches = 0
        # Ramp scheduled sampling from 0 -> 0.25 over training
        ss_prob = min(0.25, 0.25 * (ep - 1) / max(1, epochs - 1))

        for start in range(0, h_train.size(0), batch_size):
            idx = perm[start : start + batch_size]
            hb = h_train[idx].float()
            wb = w_train[idx]

            logits_list = model.forward_unrolled(hb, wb, scheduled_sample_prob=ss_prob)
            loss = torch.tensor(0.0)
            for k, step_logits in enumerate(logits_list):
                tgt = wb[:, k + 1]
                # Mask <unk> (0) targets cleanly
                ce = F.cross_entropy(step_logits, tgt, ignore_index=0, label_smoothing=0.05)
                if not torch.isnan(ce):
                    loss = loss + step_weights[k] * ce

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            epoch_loss += float(loss.item())
            n_batches += 1

        avg_train_loss = epoch_loss / max(1, n_batches)
        val_metrics = evaluate_eagle(model, h_val, w_val)

        if ep == 1 or val_metrics["step1_top1_pct"] >= best_val_top1:
            best_val_top1 = val_metrics["step1_top1_pct"]
            best_metrics = {
                "epoch": float(ep),
                "train_loss": round(avg_train_loss, 4),
                **val_metrics,
                "train_samples": float(h_train.size(0)),
                "val_samples": float(h_val.size(0)),
                "vocab_size": float(mapper.size),
            }
            model.save_checkpoint(EAGLE_MODEL_PATH, meta=best_metrics)

        print(
            f"[Epoch {ep:>2}/{epochs}] loss={avg_train_loss:.4f} | "
            f"val_loss={val_metrics['val_loss']:.4f} | "
            f"step1_top1={val_metrics['step1_top1_pct']:5.1f}% | "
            f"step1_top2={val_metrics['step1_top2_pct']:5.1f}% | "
            f"mean_accept_steps={val_metrics['expected_accept_steps']:.2f}",
            flush=True,
        )

    print(f"\n[+] Saved best EAGLE-14B head to {EAGLE_MODEL_PATH} (best val step1_top1={best_val_top1:.1f}%)", flush=True)
    return best_metrics


@torch.no_grad()
def evaluate_eagle(
    model: EagleMultiTokenHead,
    h_val: torch.Tensor,
    w_val: torch.Tensor,
    ctx_val: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Evaluate next-token accuracy & consecutive multi-step draft acceptance on validation states."""
    model.eval()
    hb = h_val.float()
    logits_list = model.forward_unrolled(
        hb, w_val, scheduled_sample_prob=0.0, ctx_tokens=ctx_val
    )
    # Step 1 top-1 and top-2 accuracy (on valid non-zero targets)
    tgt1 = w_val[:, 1]
    valid1 = tgt1 > 0
    if bool(valid1.any()):
        val_loss = float(F.cross_entropy(logits_list[0], w_val[:, 1], ignore_index=0).item())
    else:
        val_loss = 0.0
    logits1 = logits_list[0].clone()
    logits1[:, 0] = -1e9
    top2 = logits1.topk(2, dim=-1).indices
    top1_hit = (top2[:, 0] == tgt1) & valid1
    top2_hit = ((top2[:, 0] == tgt1) | (top2[:, 1] == tgt1)) & valid1

    n_valid = max(1, int(valid1.sum().item()))
    top1_pct = (float(top1_hit.sum().item()) / n_valid) * 100.0
    top2_pct = (float(top2_hit.sum().item()) / n_valid) * 100.0

    # True autoregressive greedy consecutive acceptance (prefix match across H=4)
    state = model.init_state(hb)
    curr_in = w_val[:, 0]
    ctx_win = ctx_val
    still_matching = torch.ones(hb.size(0), dtype=torch.bool, device=hb.device)
    accepted_sum = torch.zeros(hb.size(0), dtype=torch.float32, device=hb.device)
    horizon = w_val.size(1) - 1
    for k in range(horizon):
        state, step_logits = model.step(state, curr_in, ctx_window=ctx_win)
        step_logits[:, 0] = -1e9
        pred = step_logits.argmax(dim=-1)
        matched = (pred == w_val[:, k + 1]) & (w_val[:, k + 1] > 0)
        still_matching = still_matching & matched
        accepted_sum += still_matching.float()
        curr_in = pred
        if ctx_win is not None:
            ctx_win = torch.cat([ctx_win[:, 1:], curr_in.unsqueeze(1)], dim=1)

    return {
        "val_loss": round(val_loss, 4),
        "step1_top1_pct": round(top1_pct, 2),
        "step1_top2_pct": round(top2_pct, 2),
        "expected_accept_steps": round(float(accepted_sum.mean().item()), 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Option A EAGLE-14B Hidden-State Multi-Token Head")
    parser.add_argument("--download-dataset", choices=["dolly-15k", "codealpaca", "both"], default=None,
                        help="Download public HuggingFace prompt datasets into data/datasets/")
    parser.add_argument("--use-internet-prompts", action="store_true",
                        help="Prioritize downloaded internet prompts when collecting 14B answers")
    parser.add_argument("--target-model", type=str, default=None, help="Override 14B GGUF path or Ollama tag")
    parser.add_argument("--draft-model", type=str, default=None, help="Override 0.5B draft GGUF path or Ollama tag")
    parser.add_argument("--collect", type=int, default=0, help="Collect N 14B sequence trajectories into corpus_14b.jsonl")
    parser.add_argument("--extract-states", action="store_true", help="Extract causal 48-layer hidden states into eagle_states.pt")
    parser.add_argument("--train", action="store_true", help="Train EagleMultiTokenHead and save models/eagle_14b_head.pt")
    parser.add_argument("--all", action="store_true", help="Run collect (default 25 if needed) + extract-states + train")
    parser.add_argument("--myai", type=str, default="model_14b_optimized.myai", help="Path to unified .myai container")
    parser.add_argument("--backend", choices=["auto", "speculative", "myai"], default="auto")
    parser.add_argument("--max-tokens", type=int, default=80, help="Tokens per collected prompt")
    parser.add_argument("--max-seq-extract", type=int, default=0, help="Limit sequences extracted in one run (0 = all)")
    parser.add_argument("--epochs", type=int, default=18, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size")
    parser.add_argument("--lr", type=float, default=1.5e-3, help="AdamW learning rate")
    parser.add_argument("--d-draft", type=int, default=512, help="Draft hidden dimension")
    parser.add_argument("--max-vocab", type=int, default=20000, help="Compact output vocabulary cap")
    parser.add_argument("--threads", type=int, default=None, help="CPU threads (default all physical cores)")
    args = parser.parse_args()

    threads = args.threads if args.threads else enable_all_cpu_cores()

    do_collect = args.collect
    do_extract = args.extract_states
    do_train = args.train
    if args.all:
        if do_collect == 0 and not os.path.isfile(CORPUS_14B_FILE):
            do_collect = 25
        do_extract = True
        do_train = True

    if not (args.download_dataset or do_collect or do_extract or do_train):
        parser.print_help()
        return 0

    if args.download_dataset:
        download_public_dataset(args.download_dataset)

    if do_collect > 0:
        collect_14b_corpus(
            do_collect,
            args.max_tokens,
            threads,
            args.myai,
            args.backend,
            use_internet_prompts=args.use_internet_prompts or bool(args.download_dataset),
            target_model=args.target_model,
            draft_model=args.draft_model,
        )

    if do_extract:
        extract_hidden_states_cache(args.myai, threads, horizon=4, max_seq_extract=args.max_seq_extract)

    if do_train:
        train_eagle_model(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            d_draft=args.d_draft,
            max_vocab=args.max_vocab,
            threads=threads,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
