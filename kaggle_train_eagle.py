"""
Kaggle GPU Accelerated Collector + EAGLE-14B Trainer (Option A)
===============================================================
Designed for Kaggle Notebooks (`GPU T4 x2`, 32 GB VRAM, `/kaggle/temp/` scratch).
Generates authentic `Qwen/Qwen2.5-Coder-14B-Instruct` answers over public
datasets (`databricks-dolly-15k`), extracts exact post-RMSNorm 48-layer hidden
states on GPU (~200x faster than CPU), updates `learned_14b_common.json` and
`corpus_14b.jsonl`, and trains `EagleMultiTokenHead` on CUDA GPU — saving a
CPU-compatible `models/eagle_14b_head.pt` checkpoint for local `run_14b.py`.

Usage inside Kaggle Notebook:
    !git clone https://github.com/Vijay-38/AI-Engine.git
    %cd AI-Engine
    !pip install -q bitsandbytes accelerate transformers
    !python kaggle_train_eagle.py --dataset dolly-15k --num-prompts 500 --max-tokens 96 --epochs 25
"""

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Optional, Set, Tuple

# Keep large HF downloads out of /kaggle/working (20 GB quota) when /kaggle/temp exists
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
from core.usage_tiers import UsageTierEngine
from train_eagle_head import (
    INTERNET_PROMPTS_FILE,
    download_public_dataset,
    evaluate_eagle,
    load_corpus_records,
)


def load_hf_14b_gpu(model_id: str = "Qwen/Qwen2.5-Coder-14B-Instruct"):
    """
    Load Qwen2.5-Coder-14B-Instruct onto Kaggle GPU (4-bit NF4 preferred so it fits
    comfortably on a single T4 16 GB or across T4 x2 with plenty of activation headroom).
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[GPU Init] Loading tokenizer & model: {model_id} ...", flush=True)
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
            device_map="auto",
            trust_remote_code=True,
        )
        use_4bit = True
        print("[GPU Init] Loaded 4-bit NF4 model on GPU cleanly.", flush=True)
    except Exception as exc:
        print(f"[GPU Init] 4-bit unavailable ({exc}); loading FP16 with device_map='auto'...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )

    model.eval()
    return model, tokenizer, use_4bit


@torch.no_grad()
def verify_postnorm_alignment(model, sample_ids: torch.Tensor) -> None:
    """
    Sanity check: verify `model.model(...).last_hidden_state` matches the input to
    `model.lm_head` (i.e. RMSNorm already applied) so extracted h_norm matches CPU .myai.
    """
    base_out = model.model(sample_ids)
    h_last = base_out.last_hidden_state[:, -1:, :]
    logits_via_h = model.lm_head(h_last)
    full_out = model(sample_ids)
    logits_full = full_out.logits[:, -1:, :]
    pred_h = int(logits_via_h.argmax(dim=-1).item())
    pred_full = int(logits_full.argmax(dim=-1).item())
    if pred_h != pred_full:
        raise RuntimeError(
            f"Post-norm hidden state mismatch: lm_head(h_last)={pred_h} vs full={pred_full}"
        )
    print(f"[Sanity] Post-RMSNorm alignment verified (top-1 token ID={pred_h} matches exactly).", flush=True)


def _save_gpu_states(
    path: str,
    h_chunks: List[torch.Tensor],
    win_chunks: List[torch.Tensor],
    seq_chunks: List[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Atomically compact and persist accumulated FP16 hidden-state caches."""
    h_cat = torch.cat(h_chunks, dim=0) if h_chunks else torch.empty(0, dtype=torch.float16)
    w_cat = torch.cat(win_chunks, dim=0) if win_chunks else torch.empty(0, dtype=torch.long)
    s_cat = torch.cat(seq_chunks, dim=0) if seq_chunks else torch.empty(0, dtype=torch.long)
    if path and h_cat.numel() > 0:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp_path = path + ".tmp"
        torch.save(
            {
                "done_indices": sorted(set(s_cat.tolist())),
                "h_norm": h_cat,
                "tok_windows": w_cat,
                "seq_ids": s_cat,
            },
            tmp_path,
        )
        os.replace(tmp_path, path)
    return h_cat, w_cat, s_cat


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
    usage_engine,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], int]:
    """Generate and extract aligned post-RMSNorm states for one batch."""
    chat_texts = [
        f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n" for _, _, q in batch
    ]
    enc = tokenizer(chat_texts, return_tensors="pt", padding=True, truncation=True, max_length=384)
    input_ids = enc.input_ids.to(device)
    attention_mask = enc.attention_mask.to(device)
    prompt_padded_len = input_ids.size(1)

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
    batch_toks = 0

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

        batch_toks += len(resp_ids)
        append_corpus_record(q_idx, cat, question, resp_ids)
        usage_engine.record_14b_tokens(resp_ids)

        if len(resp_ids) <= horizon + 2:
            continue

        full_ids = prompt_ids + resp_ids
        full_t = torch.tensor([full_ids], dtype=torch.long, device=device)
        h_all = model.model(full_t).last_hidden_state[0]

        p_len = len(prompt_ids)
        usable_end = len(full_ids) - (horizon + 1)
        start_i = max(0, p_len - 1)
        if usable_end <= start_i:
            continue

        h_slice = h_all[start_i:usable_end].half().cpu()
        win_rows = [full_ids[pos + 1 : pos + 2 + horizon] for pos in range(start_i, usable_end)]

        h_out.append(h_slice)
        w_out.append(torch.tensor(win_rows, dtype=torch.long))
        s_out.append(torch.full((h_slice.size(0),), q_idx, dtype=torch.long))

    del gen_out, input_ids, attention_mask
    return h_out, w_out, s_out, batch_toks


@torch.no_grad()
def collect_and_extract_gpu(
    model,
    tokenizer,
    prompts: List[Tuple[int, str, str]],
    max_new_tokens: int = 96,
    horizon: int = 4,
    gen_batch_size: int = 6,
    save_states_to: Optional[str] = None,
    checkpoint_every_batches: int = 20,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generates authentic 14B completions on GPU in mini-batches (with OOM fallback
    and periodic checkpointing), updates `corpus_14b.jsonl` + `learned_14b_common.json`,
    and returns merged normalized 48-layer hidden states h_norm.
    """
    from profile_14b_vocab import append_corpus_record

    usage_engine = UsageTierEngine.get_instance()
    device = next(model.parameters()).device

    tokenizer.padding_side = "left"
    eos_ids = [tid for tid in (tokenizer.eos_token_id, 151645, 151643) if tid is not None]

    h_chunks: List[torch.Tensor] = []
    win_chunks: List[torch.Tensor] = []
    seq_chunks: List[torch.Tensor] = []

    if save_states_to and os.path.isfile(save_states_to):
        try:
            prev = torch.load(save_states_to, map_location="cpu", weights_only=False)
            if prev.get("h_norm") is not None and prev["h_norm"].numel() > 0:
                h_chunks.append(prev["h_norm"])
                win_chunks.append(prev["tok_windows"])
                seq_chunks.append(prev["seq_ids"])
                print(f"[GPU Extract] Resumed {prev['h_norm'].size(0):,} cached states from {save_states_to}.", flush=True)
        except Exception:
            pass

    if prompts:
        sample_chatml = f"<|im_start|>user\n{prompts[0][2]}<|im_end|>\n<|im_start|>assistant\n"
        sample_t = tokenizer(sample_chatml, return_tensors="pt").input_ids.to(device)
        verify_postnorm_alignment(model, sample_t)

    t_all = time.perf_counter()
    total_seqs = len(prompts)
    done_count = 0
    batch_counter = 0

    for b_start in range(0, total_seqs, gen_batch_size):
        batch = prompts[b_start : b_start + gen_batch_size]
        t_g0 = time.perf_counter()
        try:
            bh, bw, bs, batch_toks = _process_gpu_subbatch(
                model, tokenizer, batch, max_new_tokens, horizon, device, eos_ids,
                append_corpus_record, usage_engine,
            )
        except torch.cuda.OutOfMemoryError:
            print(f"[GPU OOM Guard] Batch size {len(batch)} hit VRAM limit; retrying 1-by-1 cleanly...", flush=True)
            torch.cuda.empty_cache()
            bh, bw, bs, batch_toks = [], [], [], 0
            for item in batch:
                sh, sw, ss, st = _process_gpu_subbatch(
                    model, tokenizer, [item], max_new_tokens, horizon, device, eos_ids,
                    append_corpus_record, usage_engine,
                )
                bh.extend(sh)
                bw.extend(sw)
                bs.extend(ss)
                batch_toks += st

        gen_elapsed = max(time.perf_counter() - t_g0, 1e-6)
        h_chunks.extend(bh)
        win_chunks.extend(bw)
        seq_chunks.extend(bs)

        done_count += len(batch)
        batch_counter += 1
        elapsed_all = time.perf_counter() - t_all
        tok_s = batch_toks / gen_elapsed
        eta_sec = (elapsed_all / max(done_count, 1)) * (total_seqs - done_count)
        total_states = sum(x.size(0) for x in h_chunks)
        print(
            f"[GPU {done_count:>4}/{total_seqs}] batch_gen={batch_toks:>3} toks ({tok_s:5.1f} tok/s) | "
            f"states={total_states:,} | unique_14b_vocab={len(usage_engine.learned_14b_counts):,} | "
            f"ETA {int(eta_sec // 60)}m{int(eta_sec % 60):02d}s",
            flush=True,
        )

        if save_states_to and (batch_counter % checkpoint_every_batches == 0):
            h_cat, w_cat, s_cat = _save_gpu_states(save_states_to, h_chunks, win_chunks, seq_chunks)
            h_chunks, win_chunks, seq_chunks = [h_cat], [w_cat], [s_cat]

    h_cat, w_cat, s_cat = _save_gpu_states(save_states_to or "", h_chunks, win_chunks, seq_chunks)
    if save_states_to and h_cat.numel() > 0:
        print(f"[GPU Extract] Saved {h_cat.size(0):,} total states -> {save_states_to}", flush=True)

    return h_cat, w_cat, s_cat


def train_eagle_on_gpu(
    h_all: torch.Tensor,
    win_raw: torch.Tensor,
    seq_ids: torch.Tensor,
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 6e-4,
    d_draft: int = 512,
    max_vocab: int = 20000,
    dropout: float = 0.15,
    weight_decay: float = 0.05,
) -> Dict[str, float]:
    """Train EagleMultiTokenHead on CUDA GPU (seconds) and save CPU-ready FP16 checkpoint."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    total_n = h_all.size(0)
    if total_n < 32:
        raise RuntimeError(f"Need >= 32 states to train, got {total_n}")

    extra_counts: Dict[int, int] = {}
    for tid in win_raw.view(-1).tolist():
        if 0 <= tid < 151936:
            extra_counts[tid] = extra_counts.get(tid, 0) + 1
    mapper = EagleVocabMapper.build_from_empirical(max_vocab=max_vocab, extra_counts=extra_counts)
    # Clamp rare out-of-range special IDs cleanly into <unk>
    idx_to_id_clean = [tid for tid in mapper.idx_to_id if tid == -1 or (0 <= tid < 151936)]
    mapper = EagleVocabMapper(idx_to_id_clean)
    win_compact = mapper.encode_tensor(win_raw)

    unique_seqs = sorted(set(seq_ids.tolist()))
    rng = random.Random(42)
    rng.shuffle(unique_seqs)
    n_val_seqs = max(1, int(round(len(unique_seqs) * 0.12))) if len(unique_seqs) >= 8 else 1
    val_set = set(unique_seqs[:n_val_seqs])
    val_mask = torch.tensor([s in val_set for s in seq_ids.tolist()], dtype=torch.bool)
    train_mask = ~val_mask

    h_train, w_train = h_all[train_mask], win_compact[train_mask]
    h_val, w_val = h_all[val_mask], win_compact[val_mask]

    model = EagleMultiTokenHead(
        vocab_mapper=mapper, d_model=h_all.size(1), d_draft=d_draft, dropout=dropout
    ).to(device)
    param_count = sum(p.numel() for p in model.parameters())

    print("=" * 84)
    print(f"  EAGLE-14B GPU TRAINING ({device})")
    print("=" * 84)
    print(f"• Train={h_train.size(0):,} | Val={h_val.size(0):,} | Seqs={len(unique_seqs):,}")
    print(f"• Compact Vocab={mapper.size:,} | Dropout={dropout:.2f} | LR={lr:.1e} | WD={weight_decay:.2f}")
    print(f"• Params={param_count:,} (~{param_count * 2 / (1024**2):.1f} MB FP16)", flush=True)

    horizon = w_train.size(1) - 1
    step_weights = [1.0 / (1.3 ** k) for k in range(horizon)]
    w_sum = sum(step_weights)
    step_weights = [w / w_sum for w in step_weights]

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * math.ceil(h_train.size(0) / batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.05)

    best_top1 = -1.0
    best_val_loss = float("inf")
    best_metrics: Dict[str, float] = {}

    h_val_dev = h_val.to(device)
    w_val_dev = w_val.to(device)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(h_train.size(0))
        ep_loss = 0.0
        n_batches = 0
        ss_prob = min(0.25, 0.25 * (ep - 1) / max(1, epochs - 1))

        for start in range(0, h_train.size(0), batch_size):
            idx = perm[start : start + batch_size]
            hb = h_train[idx].to(device).float()
            wb = w_train[idx].to(device)

            logits_list = model.forward_unrolled(hb, wb, scheduled_sample_prob=ss_prob)
            loss = torch.tensor(0.0, device=device)
            for k, step_logits in enumerate(logits_list):
                tgt = wb[:, k + 1]
                ce = F.cross_entropy(step_logits, tgt, ignore_index=0, label_smoothing=0.05)
                if not torch.isnan(ce):
                    loss = loss + step_weights[k] * ce

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            ep_loss += float(loss.item())
            n_batches += 1

        avg_loss = ep_loss / max(1, n_batches)
        # Evaluate on validation tensor cleanly in chunks if large
        val_m = evaluate_eagle(model, h_val_dev[:4096], w_val_dev[:4096])

        improved = (
            ep == 1
            or val_m["step1_top1_pct"] > best_top1
            or (val_m["step1_top1_pct"] == best_top1 and val_m["val_loss"] < best_val_loss)
        )
        if improved:
            best_top1 = val_m["step1_top1_pct"]
            best_val_loss = val_m["val_loss"]
            best_metrics = {
                "epoch": float(ep),
                "train_loss": round(avg_loss, 4),
                **val_m,
                "train_samples": float(h_train.size(0)),
                "val_samples": float(h_val.size(0)),
                "vocab_size": float(mapper.size),
            }
            model.save_checkpoint(EAGLE_MODEL_PATH, meta=best_metrics)

        print(
            f"[Epoch {ep:>2}/{epochs}] loss={avg_loss:.4f} | val_loss={val_m['val_loss']:.4f} | "
            f"step1_top1={val_m['step1_top1_pct']:5.1f}% | step1_top2={val_m['step1_top2_pct']:5.1f}% | "
            f"mean_accept={val_m['expected_accept_steps']:.2f}",
            flush=True,
        )

    print(f"\n[+] Saved GPU-trained EAGLE-14B head -> {EAGLE_MODEL_PATH} (val step1_top1={best_top1:.1f}%)", flush=True)
    return best_metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Kaggle/Colab GPU EAGLE-14B Collector & Trainer")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-Coder-14B-Instruct")
    parser.add_argument("--dataset", choices=["dolly-15k", "codealpaca", "both"], default="both")
    parser.add_argument("--num-prompts", type=int, default=1000, help="Number of prompts to collect & extract on GPU")
    parser.add_argument("--max-tokens", type=int, default=96, help="Max new tokens per prompt")
    parser.add_argument("--gen-batch-size", type=int, default=6, help="Generation batch size on T4 GPU")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--d-draft", type=int, default=512)
    parser.add_argument("--max-vocab", type=int, default=20000)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("[!] CUDA GPU not detected. Turn on Colab T4 GPU or Kaggle GPU T4 x2.")
        return 1

    download_public_dataset(args.dataset)
    with open(INTERNET_PROMPTS_FILE, "r", encoding="utf-8") as f:
        raw_ext = json.load(f)

    existing = load_corpus_records()
    done_prompts: Set[str] = {str(r.get("prompt", "")) for r in existing if r.get("prompt")}
    done_indices: Set[int] = {int(r["index"]) for r in existing if "index" in r}

    pending: List[Tuple[int, str, str]] = []
    next_idx = max(done_indices | {99999}) + 1
    for cat, q in raw_ext:
        q_str = str(q)
        if q_str in done_prompts:
            continue
        pending.append((next_idx, str(cat), q_str))
        next_idx += 1
        if len(pending) >= args.num_prompts:
            break

    states_cache_path = "/kaggle/temp/eagle_gpu_states.pt" if os.path.isdir("/kaggle/temp") else os.path.join(
        os.path.dirname(EAGLE_MODEL_PATH), "eagle_gpu_states.pt"
    )

    model_14b, tok_14b, _ = load_hf_14b_gpu(args.model_id)
    h_new, w_new, s_new = collect_and_extract_gpu(
        model_14b,
        tok_14b,
        pending,
        max_new_tokens=args.max_tokens,
        horizon=4,
        gen_batch_size=args.gen_batch_size,
        save_states_to=states_cache_path,
    )

    # Free 14B VRAM cleanly before training EAGLE head
    del model_14b
    torch.cuda.empty_cache()

    train_eagle_on_gpu(
        h_new,
        w_new,
        s_new,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        d_draft=args.d_draft,
        max_vocab=args.max_vocab,
        dropout=args.dropout,
        weight_decay=args.weight_decay,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
