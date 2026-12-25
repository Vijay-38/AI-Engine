"""Stage 2: Train your own TinyKavanaUNet (~35-50M params) FROM SCRATCH on saved latents.

Zero SDXL dependency during training or inference!
Saves:
  - `<out>/tiny_kavana_unet_fp16.pt` : your custom FP16 model weights (~80-110 MB)
  - `<out>/config.json`              : architecture & conditioning vocab metadata
  - `<out>/samples_final.png`        : sample grid decoded with tiny ~5 MB TAESDXL
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import List

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model import (
    CHARACTERS,
    EMOTIONS,
    LinearNoiseSchedule,
    SHOTS,
    TinyKavanaUNet,
    count_params,
)


def _decode_and_save_grid(latents, out_path: Path, device, cols: int = 4, encoder_type: str = "taesdxl") -> None:
    import torch
    from diffusers import AutoencoderKL, AutoencoderTiny
    from PIL import Image

    if encoder_type == "vae":
        ae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float32).to(device).eval()
        with torch.no_grad():
            dec = ae.decode(latents.to(device, dtype=torch.float32) / ae.config.scaling_factor).sample
    else:
        ae = AutoencoderTiny.from_pretrained("madebyollin/taesdxl", torch_dtype=torch.float32).to(device).eval()
        with torch.no_grad():
            dec = ae.decode(latents.to(device, dtype=torch.float32)).sample

    imgs: List[Image.Image] = []
    dec = (dec.clamp(-1.0, 1.0) + 1.0) * 0.5
    for i in range(dec.shape[0]):
        arr = (dec[i].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype("uint8")
        imgs.append(Image.fromarray(arr))
    del ae
    torch.cuda.empty_cache()

    w, h = imgs[0].size
    rows = (len(imgs) + cols - 1) // cols
    grid = Image.new("RGB", (cols * w, rows * h), (18, 14, 22))
    for i, im in enumerate(imgs):
        r, c = divmod(i, cols)
        grid.paste(im, (c * w, r * h))
    grid.save(out_path)
    print(f"[SAMPLE] Saved decoded preview grid ({encoder_type}) -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Train TinyKavanaUNet from scratch")
    parser.add_argument("--data", type=Path, default=Path("/kaggle/working/tiny_kavana_data/dataset_latents.pt"))
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/tiny_kavana_model_v2"))
    parser.add_argument("--base-ch", type=int, default=192, help="192 -> ~55M params (~110 MB FP16), 128 -> ~24.5M (~47 MB)")
    parser.add_argument("--cond-dim", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--cfg-drop", type=float, default=0.10, help="Unconditional dropout for CFG")
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--flip-aug", action="store_true", help="Random horizontal flip in latent space (2x free data)")
    parser.add_argument("--save-every", type=int, default=250, help="Save preview grid + checkpoint every N epochs")
    parser.add_argument("--sample-steps", type=int, default=48)
    parser.add_argument("--sample-cfg", type=float, default=2.0, help="CFG scale for previews (2.0 avoids overshoot)")
    parser.add_argument("--resume", type=Path, default=None, help="Optional checkpoint .pt to continue training")
    parser.add_argument("--multi-gpu", action="store_true", help="Use DataParallel across all visible GPUs (2x T4)")
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    blob = torch.load(args.data, map_location="cpu", weights_only=False)
    latents = blob["latents"].float()
    char_ids = blob["char_ids"].long()
    emo_ids = blob["emo_ids"].long()
    shot_ids = blob["shot_ids"].long()
    lh, lw = latents.shape[-2], latents.shape[-1]
    encoder_type = str(blob.get("encoder_type", "taesdxl"))

    # Normalize latents per channel for stable fast training from scratch
    lat_mean = latents.mean(dim=(0, 2, 3), keepdim=True)
    lat_std = latents.std(dim=(0, 2, 3), keepdim=True).clamp(min=1e-4)
    latents_norm = (latents - lat_mean) / lat_std

    print(f"[INFO] Dataset: {len(latents)} latents | shape={tuple(latents.shape)} | encoder={encoder_type} | device={device}")

    ds = TensorDataset(latents_norm, char_ids, emo_ids, shot_ids)
    loader = DataLoader(ds, batch_size=min(args.batch_size, len(ds)), shuffle=True, drop_last=False)

    model = TinyKavanaUNet(
        in_channels=latents.shape[1],
        base_ch=args.base_ch,
        cond_dim=args.cond_dim,
        num_chars=len(CHARACTERS),
        num_emos=len(EMOTIONS),
        num_shots=len(SHOTS),
    ).to(device)
    if args.resume and args.resume.exists():
        resumed = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict({k: v.float() for k, v in resumed.items()})
        print(f"[INFO] Resumed weights from {args.resume}")
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = count_params(model)
    print(f"[INFO] TinyKavanaUNet params: {n_params:,} (~{n_params * 2 / (1024**2):.1f} MB in FP16)")

    train_model = model
    if args.multi_gpu and device.type == "cuda" and torch.cuda.device_count() > 1:
        print(f"[MULTI-GPU] Enabling DataParallel across {torch.cuda.device_count()} GPUs!")
        train_model = torch.nn.DataParallel(model)

    schedule = LinearNoiseSchedule(num_steps=1000, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    test_pairs = [
        (0, 1, 0), (0, 2, 0), (0, 4, 0), (0, 5, 0),  # aanya: happy, angry, crying, shocked
        (1, 1, 0), (1, 2, 0), (1, 3, 0), (1, 5, 0),  # rohan: happy, angry, jealous, shocked
        (2, 1, 0), (2, 2, 0), (2, 4, 0), (2, 6, 0),  # ranbir: happy, angry, crying, shy
    ]
    c_test = torch.tensor([x[0] for x in test_pairs], device=device)
    e_test = torch.tensor([x[1] for x in test_pairs], device=device)
    s_test = torch.tensor([x[2] for x in test_pairs], device=device)

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_losses: List[float] = []
        for x0, cid, eid, sid in loader:
            x0 = x0.to(device)
            cid = cid.to(device)
            eid = eid.to(device)
            sid = sid.to(device)
            b = x0.shape[0]

            # Horizontal flip augmentation in latent space (free 2x data)
            if args.flip_aug:
                flip_mask = torch.rand(b, device=device) < 0.5
                if flip_mask.any():
                    x0 = x0.clone()
                    x0[flip_mask] = torch.flip(x0[flip_mask], dims=[-1])

            # Classifier-Free Guidance conditioning dropout
            if args.cfg_drop > 0:
                drop_mask = torch.rand(b, device=device) < args.cfg_drop
                cid = torch.where(drop_mask, torch.full_like(cid, model.num_chars), cid)
                eid = torch.where(drop_mask, torch.full_like(eid, model.num_emos), eid)
                sid = torch.where(drop_mask, torch.full_like(sid, model.num_shots), sid)

            t = torch.randint(0, schedule.num_steps, (b,), device=device).long()
            noise = torch.randn_like(x0)
            xt = schedule.add_noise(x0, noise, t)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pred = train_model(xt, t, cid, eid, sid)
                raw_mse = F.mse_loss(pred.float(), noise.float(), reduction="none").mean(dim=(1, 2, 3))
                alpha = schedule.alphas_cumprod[t]
                snr = alpha / (1.0 - alpha).clamp(min=1e-6)
                w = torch.minimum(snr, torch.full_like(snr, 5.0)) / snr.clamp(min=1e-6)
                loss = (raw_mse * w).mean()

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            # EMA with warmup so initial random weights don't slow convergence
            global_step += 1
            decay = min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(decay).add_(pm, alpha=1.0 - decay)

            ep_losses.append(float(raw_mse.mean().item()))

        scheduler.step()
        if epoch == 1 or epoch % 40 == 0 or epoch == args.epochs:
            avg_mse = sum(ep_losses) / max(1, len(ep_losses))
            print(f"  [Epoch {epoch:03d}/{args.epochs} | step {global_step}] mse={avg_mse:.4f} lr={scheduler.get_last_lr()[0]:.2e}")

        if args.save_every > 0 and epoch % args.save_every == 0 and epoch < args.epochs:
            fp16_tmp = {k: v.half().cpu() for k, v in ema_model.state_dict().items()}
            torch.save(fp16_tmp, args.out / f"tiny_kavana_ep{epoch:04d}.pt")
            ema_model.eval()
            samp_norm = schedule.sample_ddim(
                ema_model, (len(test_pairs), latents.shape[1], lh, lw),
                c_test, e_test, s_test, steps=args.sample_steps, cfg_scale=args.sample_cfg, seed=42,
            )
            _decode_and_save_grid(
                samp_norm * lat_std.to(device) + lat_mean.to(device),
                args.out / f"samples_ep{epoch:04d}.png", device, cols=4, encoder_type=encoder_type,
            )

    # Save compact FP16 model + config
    cfg = {
        "in_channels": int(latents.shape[1]),
        "base_ch": args.base_ch,
        "cond_dim": args.cond_dim,
        "latent_height": int(lh),
        "latent_width": int(lw),
        "student_height": int(blob.get("student_height", lh * 8)),
        "student_width": int(blob.get("student_width", lw * 8)),
        "encoder_type": encoder_type,
        "characters": CHARACTERS,
        "emotions": EMOTIONS,
        "shots": SHOTS,
        "params": n_params,
        "lat_mean": lat_mean.squeeze().tolist(),
        "lat_std": lat_std.squeeze().tolist(),
    }
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    fp16_state = {k: v.half().cpu() for k, v in ema_model.state_dict().items()}
    ckpt_path = args.out / "tiny_kavana_unet_fp16.pt"
    torch.save(fp16_state, ckpt_path)
    print(f"[OK] Saved custom student model -> {ckpt_path} ({ckpt_path.stat().st_size / (1024**2):.1f} MB)")

    # Generate 12 sample images (3 chars x 4 key emotions) to inspect visually
    ema_model.eval()
    test_pairs = [
        (0, 1, 0), (0, 2, 0), (0, 4, 0), (0, 5, 0),  # aanya: happy, angry, crying, shocked
        (1, 1, 0), (1, 2, 0), (1, 3, 0), (1, 5, 0),  # rohan: happy, angry, jealous, shocked
        (2, 1, 0), (2, 2, 0), (2, 4, 0), (2, 6, 0),  # ranbir: happy, angry, crying, shy
    ]
    c_t = torch.tensor([x[0] for x in test_pairs], device=device)
    e_t = torch.tensor([x[1] for x in test_pairs], device=device)
    s_t = torch.tensor([x[2] for x in test_pairs], device=device)
    samp_norm = schedule.sample_ddim(
        ema_model,
        (len(test_pairs), latents.shape[1], lh, lw),
        c_t, e_t, s_t,
        steps=args.sample_steps,
        cfg_scale=args.sample_cfg,
        seed=42,
    )
    samp_lat = samp_norm * lat_std.to(device) + lat_mean.to(device)
    _decode_and_save_grid(samp_lat, args.out / "samples_final.png", device, cols=4, encoder_type=encoder_type)


if __name__ == "__main__":
    main()
