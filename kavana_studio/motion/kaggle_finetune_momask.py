"""Fine-tune MoMask's pretrained Mask Transformer on a Hugging Face 263-dim motion dataset.

Why this approach fits a free Kaggle T4 (15 GB VRAM):
- Keeps the pretrained RVQ-VAE (`rvq_nq6_dc512_nc512_noshare_qdp0.2`) FROZEN
  so we preserve crisp 3D motion quality and use only ~4-6 GB VRAM.
- Initializes the Mask Transformer from MoMask's pretrained HumanML3D checkpoint
  (`t2m_nlayer8_nhead6_ld384_ff1024_cdp0.1_rvq6ns`) instead of starting from zero.
- Streams samples directly from Hugging Face (default: `RoMoDataset/RoMo-HML-263`)
  so you don't fill up Kaggle disk space.
- Saves the fine-tuned weights back in MoMask's native checkpoint format so
  `gen_t2m.py` can generate motions from your fine-tuned model immediately.

Usage on Kaggle (after running kavana_momask_kaggle.ipynb Cell 3 once):
    # 1. Inspect the dataset schema & shapes first (fast, downloads ~10 samples)
    python motion/kaggle_finetune_momask.py --inspect-only

    # 2. Fine-tune on 1,000 streamed samples (~10-15 min on T4)
    python motion/kaggle_finetune_momask.py \
        --hf-dataset RoMoDataset/RoMo-HML-263 \
        --max-samples 1000 \
        --epochs 3 \
        --batch-size 16 \
        --lr 2e-5 \
        --out-name t2m_kavana_ft
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from kaggle_t2m_momask import patch_momask_for_modern_env


def _detect_keys(sample: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """Best-effort detection of (motion_key, text_key) in a HF dataset row."""
    motion_candidates = ["motion", "new_joint_vecs", "features", "vecs", "pose", "data", "array"]
    text_candidates = [
        "caption_l1", "caption_l2", "caption_l0",
        "text", "caption", "captions", "description", "descriptions", "prompt",
    ]
    skip_text_keys = {"sample_id", "id", "split", "representation", "name", "filename", "path"}

    m_key = next((k for k in motion_candidates if k in sample), None)
    if m_key is None:
        for k, v in sample.items():
            if isinstance(v, (list, np.ndarray)):
                arr = np.asarray(v, dtype=np.float32) if not isinstance(v, np.ndarray) else v
                if arr.ndim == 2 and arr.shape[-1] in (263, 251, 272):
                    m_key = k
                    break

    t_key = next((k for k in text_candidates if k in sample), None)
    if t_key is None:
        for k, v in sample.items():
            if k in skip_text_keys:
                continue
            if isinstance(v, str) and len(v) > 3:
                t_key = k
                break
            if isinstance(v, list) and v and isinstance(v[0], str):
                t_key = k
                break
    return m_key, t_key


def _extract_caption(val: Any) -> str:
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, list) and val:
        first = val[0]
        if isinstance(first, str):
            return first.strip()
        if isinstance(first, dict):
            return str(first.get("text") or first.get("caption") or "").strip()
    if isinstance(val, dict):
        return str(val.get("text") or val.get("caption") or "").strip()
    return ""


def _extract_motion(val: Any) -> Optional[np.ndarray]:
    if val is None:
        return None
    if isinstance(val, dict) and "array" in val:
        val = val["array"]
    arr = np.asarray(val, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 263:
        return None
    return arr


def inspect_hf_dataset(dataset_name: str, split: str = "train", limit: int = 3) -> None:
    from datasets import load_dataset

    print(f"[INFO] Streaming {limit} sample(s) from {dataset_name} ({split})...")
    ds = load_dataset(dataset_name, split=split, streaming=True)
    for i, row in enumerate(ds):
        if i >= limit:
            break
        print(f"\n--- Sample {i} ---")
        print("Keys:", list(row.keys()))
        m_key, t_key = _detect_keys(row)
        print(f"Detected motion_key={m_key!r}, text_key={t_key!r}")
        for k, v in row.items():
            if isinstance(v, (list, np.ndarray)):
                try:
                    a = np.asarray(v)
                    print(f"  {k}: array shape={a.shape}, dtype={a.dtype}")
                except Exception:
                    print(f"  {k}: list len={len(v)}, sample={str(v[:1])[:120]}")
            else:
                print(f"  {k}: {str(v)[:140]}")


def load_momask_models(repo_dir: Path, device: Any, vq_name: str, trans_name: str):
    """Load frozen RVQ-VAE + pretrained Mask Transformer from momask-codes."""
    import torch

    patch_momask_for_modern_env(repo_dir)
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    from models.mask_transformer.transformer import MaskTransformer
    from models.vq.model import RVQVAE
    from utils.get_opt import get_opt

    vq_opt_path = repo_dir / "checkpoints" / "t2m" / vq_name / "opt.txt"
    trans_opt_path = repo_dir / "checkpoints" / "t2m" / trans_name / "opt.txt"

    vq_opt = get_opt(str(vq_opt_path), device)
    vq_opt.dim_pose = 263
    vq_opt.joints_num = 22

    vq_model = RVQVAE(
        vq_opt,
        vq_opt.dim_pose,
        vq_opt.nb_code,
        vq_opt.code_dim,
        vq_opt.output_emb_width,
        vq_opt.down_t,
        vq_opt.stride_t,
        vq_opt.width,
        vq_opt.depth,
        vq_opt.dilation_growth_rate,
        vq_opt.vq_act,
        vq_opt.vq_norm,
    )
    vq_ckpt = torch.load(
        repo_dir / "checkpoints" / "t2m" / vq_name / "model" / "net_best_fid.tar",
        map_location="cpu",
        weights_only=False,
    )
    vq_model_key = "vq_model" if "vq_model" in vq_ckpt else "net"
    if vq_model_key not in vq_ckpt:
        raise KeyError(f"Could not find VQ weights in checkpoint keys: {list(vq_ckpt.keys())}")
    vq_model.load_state_dict(vq_ckpt[vq_model_key])
    vq_model.to(device).eval()
    for p in vq_model.parameters():
        p.requires_grad = False

    trans_opt = get_opt(str(trans_opt_path), device)
    trans_opt.num_tokens = vq_opt.nb_code
    t2m_transformer = MaskTransformer(
        code_dim=vq_opt.code_dim,
        cond_mode="text",
        latent_dim=trans_opt.latent_dim,
        ff_size=trans_opt.ff_size,
        num_layers=trans_opt.n_layers,
        num_heads=trans_opt.n_heads,
        dropout=trans_opt.dropout,
        clip_dim=512,
        cond_drop_prob=trans_opt.cond_drop_prob,
        clip_version="ViT-B/32",
        opt=trans_opt,
    )
    trans_ckpt = torch.load(
        repo_dir / "checkpoints" / "t2m" / trans_name / "model" / "latest.tar",
        map_location="cpu",
        weights_only=False,
    )
    trans_model_key = "t2m_transformer" if "t2m_transformer" in trans_ckpt else "net"
    if trans_model_key not in trans_ckpt:
        raise KeyError(f"Could not find transformer weights in checkpoint keys: {list(trans_ckpt.keys())}")
    t2m_transformer.load_state_dict(trans_ckpt[trans_model_key], strict=False)
    t2m_transformer.to(device).train()

    meta_dir = repo_dir / "checkpoints" / "t2m" / vq_name / "meta"
    mean = np.load(meta_dir / "mean.npy").astype(np.float32)
    std = np.load(meta_dir / "std.npy").astype(np.float32)
    return vq_model, t2m_transformer, vq_opt, trans_opt, mean, std, trans_ckpt


def collect_samples(
    dataset_name: str,
    split: str,
    max_samples: int,
    max_len: int,
    motion_key_override: Optional[str],
    text_key_override: Optional[str],
) -> List[Tuple[np.ndarray, str]]:
    from datasets import load_dataset

    print(f"[INFO] Collecting up to {max_samples} valid 263-dim samples from {dataset_name}...")
    ds = load_dataset(dataset_name, split=split, streaming=True)
    pairs: List[Tuple[np.ndarray, str]] = []
    m_key, t_key = motion_key_override, text_key_override

    for row in ds:
        if m_key is None or t_key is None:
            dm, dt = _detect_keys(row)
            m_key = m_key or dm
            t_key = t_key or dt
            if m_key is None or t_key is None:
                raise ValueError(
                    f"Could not detect motion/text keys in {list(row.keys())}. "
                    "Run with --inspect-only and pass --motion-key / --text-key."
                )
            print(f"[INFO] Using motion_key={m_key!r}, text_key={t_key!r}")

        arr = _extract_motion(row.get(m_key))
        cap = _extract_caption(row.get(t_key))
        if arr is None or not cap:
            continue
        # Resample to MoMask's 20 FPS if dataset stores 30 FPS (like RoMo-HML-263)
        src_fps = row.get("fps")
        if isinstance(src_fps, (int, float)) and src_fps > 20.5 and len(arr) >= 8:
            target_len = max(1, int(round(len(arr) * (20.0 / float(src_fps)))))
            idx = np.linspace(0, len(arr) - 1, target_len).round().astype(np.int64)
            arr = arr[idx]
        if len(arr) < 20:
            continue
        # Crop to max_len and align to multiple of 4 (MoMask unit_length=4)
        arr = arr[:max_len]
        trimmed = (len(arr) // 4) * 4
        if trimmed < 20:
            continue
        pairs.append((arr[:trimmed], cap))
        if len(pairs) >= max_samples:
            break

    print(f"[OK] Collected {len(pairs)} valid motion-text pairs.")
    if not pairs:
        raise RuntimeError(
            "Collected 0 valid 263-dim motion samples. Run with --inspect-only to verify dataset format."
        )
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune MoMask Mask Transformer using a HF dataset")
    parser.add_argument("--repo", type=Path, default=Path("/kaggle/working/momask-codes"))
    parser.add_argument("--hf-dataset", type=str, default="RoMoDataset/RoMo-HML-263")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--motion-key", type=str, default=None)
    parser.add_argument("--text-key", type=str, default=None)
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--max-samples", type=int, default=1000)
    parser.add_argument("--max-len", type=int, default=196)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--vq-name", type=str, default="rvq_nq6_dc512_nc512_noshare_qdp0.2")
    parser.add_argument("--base-trans", type=str, default="t2m_nlayer8_nhead6_ld384_ff1024_cdp0.1_rvq6ns")
    parser.add_argument("--out-name", type=str, default="t2m_kavana_ft")
    args = parser.parse_args()

    if args.inspect_only:
        inspect_hf_dataset(args.hf_dataset, split=args.split)
        return

    import torch
    from torch.optim import AdamW

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    pairs = collect_samples(
        args.hf_dataset,
        args.split,
        args.max_samples,
        args.max_len,
        args.motion_key,
        args.text_key,
    )

    vq_model, t2m_trans, vq_opt, trans_opt, mean, std, base_ckpt = load_momask_models(
        args.repo, device, args.vq_name, args.base_trans
    )

    optimizer = AdamW(t2m_trans.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    # Tokenize motions once with frozen RVQ-VAE (base quantizer layer 0 = Mask Transformer target)
    rng = np.random.default_rng(42)
    step = 0
    print(f"[INFO] Starting fine-tuning: epochs={args.epochs}, bs={args.batch_size}, lr={args.lr}")

    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(pairs))
        epoch_losses: List[float] = []

        for start in range(0, len(order), args.batch_size):
            idxs = order[start : start + args.batch_size]
            batch_m = [pairs[i][0] for i in idxs]
            batch_t = [pairs[i][1] for i in idxs]

            max_t = max(m.shape[0] for m in batch_m)
            max_t = ((max_t + 3) // 4) * 4
            padded = np.zeros((len(batch_m), max_t, 263), dtype=np.float32)
            lengths = np.zeros(len(batch_m), dtype=np.int64)
            for b, m in enumerate(batch_m):
                norm_m = (m - mean) / (std + 1e-8)
                padded[b, : m.shape[0]] = norm_m
                lengths[b] = m.shape[0]

            motions_t = torch.from_numpy(padded).to(device)
            m_lens = torch.from_numpy(lengths // (2 ** vq_opt.down_t)).to(device)

            with torch.no_grad():
                code_idx, _ = vq_model.encode(motions_t)  # [B, T', num_quantizers]
                target_ids = code_idx[..., 0]  # base layer for MaskTransformer

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                ce_loss, acc, _ = t2m_trans(target_ids, batch_t, m_lens)

            scaler.scale(ce_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(t2m_trans.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            epoch_losses.append(float(ce_loss.item()))
            step += 1
            if step % 20 == 0:
                acc_val = float(acc.detach().float().mean().item()) if hasattr(acc, "detach") else float(acc)
                print(f"  [Epoch {epoch}/{args.epochs} | Step {step}] loss={ce_loss.item():.4f} acc={acc_val:.3f}")

        avg_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0
        print(f"[EPOCH {epoch}/{args.epochs}] avg_loss={avg_loss:.4f}")

    # Save in native MoMask checkpoint layout so gen_t2m.py uses it directly
    out_dir = args.repo / "checkpoints" / "t2m" / args.out_name
    out_model_dir = out_dir / "model"
    out_model_dir.mkdir(parents=True, exist_ok=True)
    src_opt = args.repo / "checkpoints" / "t2m" / args.base_trans / "opt.txt"
    shutil.copy2(src_opt, out_dir / "opt.txt")

    save_ckpt = dict(base_ckpt)
    save_ckpt["t2m_transformer"] = t2m_trans.state_dict()
    save_ckpt["ep"] = int(base_ckpt.get("ep", 464)) + args.epochs
    save_path = out_model_dir / "latest.tar"
    torch.save(save_ckpt, save_path)
    print(f"[OK] Saved fine-tuned MoMask checkpoint -> {save_path}")
    print(f"[NEXT] Generate with: python gen_t2m.py --gpu_id 0 --name {args.out_name} --ext kavana_ft_test --text_prompt 'a person steps back in shock'")


if __name__ == "__main__":
    main()
