"""Stage 3: Run your own TinyKavanaUNet anywhere (CPU or GPU, ZERO SDXL required!).

Loads only:
  - `tiny_kavana_unet_fp16.pt` (~76-110 MB, 100% your own trained weights)
  - `madebyollin/taesdxl` (~5 MB tiny decoder)

Usage:
    # Generate one custom image on CPU or GPU:
    python tiny_diffusion/infer_tiny_kavana.py \
        --model-dir /kaggle/working/tiny_kavana_model \
        --character aanya \
        --emotion crying \
        --shot closeup \
        --out aanya_crying.png

    # Export your UNet to ONNX for mobile / web / MyAi engine:
    python tiny_diffusion/infer_tiny_kavana.py \
        --model-dir /kaggle/working/tiny_kavana_model \
        --export-onnx /kaggle/working/tiny_kavana_model/tiny_kavana_unet.onnx
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model import CHAR_TO_ID, EMO_TO_ID, LinearNoiseSchedule, SHOT_TO_ID, TinyKavanaUNet


def load_student(model_dir: Path, device):
    import torch

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    model = TinyKavanaUNet(
        in_channels=cfg["in_channels"],
        base_ch=cfg["base_ch"],
        cond_dim=cfg["cond_dim"],
        num_chars=len(cfg["characters"]),
        num_emos=len(cfg["emotions"]),
        num_shots=len(cfg["shots"]),
    ).to(device)
    state = torch.load(model_dir / "tiny_kavana_unet_fp16.pt", map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.float() for k, v in state.items()})
    model.eval()
    return model, cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Inference & ONNX export for TinyKavanaUNet")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--character", choices=list(CHAR_TO_ID.keys()), default="ranbir")
    parser.add_argument("--emotion", choices=list(EMO_TO_ID.keys()), default="happy")
    parser.add_argument("--shot", choices=list(SHOT_TO_ID.keys()), default="closeup")
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--cfg", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--upscale", action="store_true", help="2x sharpen/upscale (Real-ESRGAN if installed, else Lanczos+Unsharp)")
    parser.add_argument("--out", type=Path, default=Path("out_tiny.png"))
    parser.add_argument("--export-onnx", type=Path, default=None)
    args = parser.parse_args()

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_student(args.model_dir, device)

    if args.export_onnx:
        model_cpu = model.to("cpu").eval()
        lh, lw = cfg["latent_height"], cfg["latent_width"]
        dummy_x = torch.randn(1, cfg["in_channels"], lh, lw)
        dummy_t = torch.tensor([500], dtype=torch.long)
        dummy_c = torch.tensor([0], dtype=torch.long)
        dummy_e = torch.tensor([0], dtype=torch.long)
        dummy_s = torch.tensor([0], dtype=torch.long)
        args.export_onnx.parent.mkdir(parents=True, exist_ok=True)
        try:
            torch.onnx.export(
                model_cpu,
                (dummy_x, dummy_t, dummy_c, dummy_e, dummy_s),
                str(args.export_onnx),
                input_names=["latent", "timestep", "char_id", "emo_id", "shot_id"],
                output_names=["noise_pred"],
                opset_version=17,
                dynamo=False,
            )
        except TypeError:
            torch.onnx.export(
                model_cpu,
                (dummy_x, dummy_t, dummy_c, dummy_e, dummy_s),
                str(args.export_onnx),
                input_names=["latent", "timestep", "char_id", "emo_id", "shot_id"],
                output_names=["noise_pred"],
                opset_version=17,
            )
        print(f"[OK] Exported ONNX -> {args.export_onnx} ({args.export_onnx.stat().st_size / (1024**2):.1f} MB)")
        return

    from diffusers import AutoencoderKL, AutoencoderTiny
    from PIL import Image, ImageFilter

    schedule = LinearNoiseSchedule(num_steps=1000, device=device)
    cid = torch.tensor([CHAR_TO_ID[args.character]], device=device)
    eid = torch.tensor([EMO_TO_ID[args.emotion]], device=device)
    sid = torch.tensor([SHOT_TO_ID[args.shot]], device=device)

    lat_norm = schedule.sample_ddim(
        model,
        (1, cfg["in_channels"], cfg["latent_height"], cfg["latent_width"]),
        cid, eid, sid,
        steps=args.steps,
        cfg_scale=args.cfg,
        seed=args.seed,
    )
    lat_mean = torch.tensor(cfg["lat_mean"], device=device).view(1, -1, 1, 1)
    lat_std = torch.tensor(cfg["lat_std"], device=device).view(1, -1, 1, 1)
    lat = lat_norm * lat_std + lat_mean

    encoder_type = cfg.get("encoder_type", "taesdxl")
    if encoder_type == "vae":
        ae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float32).to(device).eval()
        with torch.no_grad():
            dec = ae.decode(lat / ae.config.scaling_factor).sample
    else:
        ae = AutoencoderTiny.from_pretrained("madebyollin/taesdxl", torch_dtype=torch.float32).to(device).eval()
        with torch.no_grad():
            dec = ae.decode(lat).sample

    dec = (dec.clamp(-1.0, 1.0) + 1.0) * 0.5
    arr = (dec[0].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype("uint8")
    img = Image.fromarray(arr)

    if args.upscale:
        try:
            from realesrgan import RealESRGANer
            from basicsr.archs.rrdbnet_arch import RRDBNet
            import numpy as np
            model_up = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32, scale=4)
            upsampler = RealESRGANer(
                scale=4,
                model_path="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
                model=model_up, tile=0, tile_pad=10, pre_pad=0, half=(device.type == "cuda"),
            )
            bgr = arr[:, :, ::-1].copy()
            out_bgr, _ = upsampler.enhance(bgr, outscale=2)
            img = Image.fromarray(out_bgr[:, :, ::-1])
            print("[UPSCALE] Applied Real-ESRGAN anime 2x")
        except Exception as exc:
            print(f"[UPSCALE] Fallback Lanczos+gentle unsharp ({exc})")
            img = img.resize((img.width * 2, img.height * 2), Image.Resampling.LANCZOS)
            img = img.filter(ImageFilter.UnsharpMask(radius=1.0, percent=45, threshold=4))

    img.save(args.out)
    print(f"[OK] Generated {args.character}/{args.emotion}/{args.shot} ({img.width}x{img.height}, {encoder_type}) on {device} -> {args.out}")


if __name__ == "__main__":
    main()
