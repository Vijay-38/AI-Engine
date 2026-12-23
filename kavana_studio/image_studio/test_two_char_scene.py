"""Stress-test SDXL-Base-1.0 on a difficult two-character romantic scene.

Generates TWO side-by-side variants so you can honestly compare:
  1. `couple_sdxl_only.png`   : Pure prompt-driven SDXL-Base-1.0 (512x896)
  2. `couple_ip_aanya.png`    : Same prompt + IP-Adapter (scale=0.35) using Aanya's hero ref

Usage on Kaggle (T4 GPU):
    python image_studio/test_two_char_scene.py \
        --prompt "Pixar Disney 3D animated movie still, romantic tender kiss between a handsome young Indian man in a black shirt and a pretty young Indian woman in a pink top, eyes closed, warm golden hour college hallway bokeh, cinematic movie lighting" \
        --hero-image /kaggle/working/ep01_v2/refs/aanya_hero.png \
        --out /kaggle/working/couple_test
"""

from __future__ import annotations

import argparse
from pathlib import Path

NEGATIVE_PROMPT = (
    "blurry, merged faces, deformed faces, extra heads, extra limbs, bad anatomy, "
    "extra fingers, mutated hands, ugly, creepy, nsfw, explicit, photorealistic, "
    "lowres, watermark, text, logo"
)


def main() -> None:
    import torch
    from diffusers import AutoPipelineForText2Image
    from PIL import Image

    parser = argparse.ArgumentParser(description="Test difficult 2-character romantic scene on SDXL")
    parser.add_argument(
        "--prompt",
        type=str,
        default=(
            "Pixar Disney 3D animated movie still, romantic tender kiss between a handsome young "
            "Indian college man in a black shirt and a pretty young Indian college woman in a "
            "pastel pink top, eyes closed, gentle affectionate pose, warm golden hour college "
            "hallway bokeh, dramatic movie lighting"
        ),
    )
    parser.add_argument("--hero-image", type=Path, default=Path("/kaggle/working/ep01_v2/refs/aanya_hero.png"))
    parser.add_argument("--ip-scale", type=float, default=0.35)
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/couple_test"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    ).to("cuda")

    # 1. Pure SDXL-Base-1.0 (no IP-Adapter)
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    img_plain = pipe(
        prompt=args.prompt,
        negative_prompt=NEGATIVE_PROMPT,
        width=512,
        height=896,
        num_inference_steps=30,
        guidance_scale=7.5,
        generator=gen,
    ).images[0]
    p1 = args.out / "couple_sdxl_only.png"
    img_plain.save(p1)
    print(f"[TEST 1] Saved {p1}")

    # 2. Same prompt + IP-Adapter (if hero image exists)
    if args.hero_image.exists():
        hero = Image.open(args.hero_image).convert("RGB")
        pipe.load_ip_adapter(
            "h94/IP-Adapter",
            subfolder="sdxl_models",
            weight_name="ip-adapter_sdxl.bin",
        )
        pipe.set_ip_adapter_scale(args.ip_scale)
        gen = torch.Generator(device="cuda").manual_seed(args.seed)
        img_ip = pipe(
            prompt=args.prompt,
            negative_prompt=NEGATIVE_PROMPT,
            ip_adapter_image=hero,
            width=512,
            height=896,
            num_inference_steps=30,
            guidance_scale=7.5,
            generator=gen,
        ).images[0]
        p2 = args.out / "couple_ip_locked.png"
        img_ip.save(p2)
        print(f"[TEST 2] Saved {p2} (ip_scale={args.ip_scale})")
    else:
        print(f"[SKIP] Hero image not found at {args.hero_image}; ran SDXL-only test.")

    del pipe
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
