"""Train a consistent Pixar-3D Character LoRA for Kavana on a free Kaggle T4.

Fits comfortably inside 15 GB VRAM using:
- `stabilityai/sdxl-turbo` (fast 4-step inference) OR `stabilityai/stable-diffusion-xl-base-1.0`
- LoRA rank 16 on UNet attention layers (`to_k`, `to_q`, `to_v`, `to_out.0`)
- FP16 mixed precision + gradient checkpointing + 8-bit AdamW (fallback to AdamW)

Usage:
    # 1. Bootstrap starter portraits for one character (pick best ones later)
    python image_studio/kaggle_train_character_lora.py \
        --mode bootstrap \
        --character ranbir_kavana \
        --prompt "Pixar Disney 3D animated young Indian man, wavy dark hair, warm brown eyes, white open-collar shirt, golden hour college hallway" \
        --out /kaggle/working/char_data/ranbir_kavana \
        --num-images 12

    # 2. Train LoRA on a folder of character images (.png/.jpg)
    python image_studio/kaggle_train_character_lora.py \
        --mode train \
        --character ranbir_kavana \
        --data-dir /kaggle/working/char_data/ranbir_kavana \
        --out /kaggle/working/lora_ranbir_kavana \
        --steps 300 \
        --lr 1e-4

    # 3. Test trained LoRA across different emotions & scenes
    python image_studio/kaggle_train_character_lora.py \
        --mode test \
        --character ranbir_kavana \
        --lora-dir /kaggle/working/lora_ranbir_kavana \
        --out /kaggle/working/lora_test_ranbir
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import List

EMOTION_SHOTS = [
    ("happy", "close-up of {tok}, smiling warmly, soft golden hour sunlight, blurred college hallway"),
    ("angry", "close-up of {tok}, angry furrowed brows, jaw clenched, tense hallway background"),
    ("shocked", "close-up of {tok}, wide shocked eyes, mouth open in disbelief, warm indoor light"),
    ("crying", "close-up of {tok}, sad heartbroken expression with glistening tears, soft bokeh"),
]


def mode_bootstrap(args: argparse.Namespace) -> None:
    import torch
    from diffusers import AutoPipelineForText2Image

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe = AutoPipelineForText2Image.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        variant="fp16",
    ).to("cuda")

    base_prompt = args.prompt.strip()
    if args.character not in base_prompt:
        base_prompt = f"{args.character}, {base_prompt}"

    angles = [
        "front close-up portrait, neutral soft smile",
        "three-quarter view portrait, gentle smile",
        "slight side angle, calm thoughtful gaze",
        "close-up looking slightly left, warm lighting",
        "close-up looking slightly right, soft bokeh",
        "medium shot standing in sunlit corridor",
    ]
    for i in range(args.num_images):
        seed = 1000 + i * 37
        gen = torch.Generator(device="cuda").manual_seed(seed)
        prompt = f"{base_prompt}, {angles[i % len(angles)]}"
        img = pipe(
            prompt=prompt,
            width=576,
            height=1024,
            num_inference_steps=4 if "turbo" in args.base_model.lower() else 25,
            guidance_scale=0.0 if "turbo" in args.base_model.lower() else 7.0,
            generator=gen,
        ).images[0]
        img_path = out_dir / f"{args.character}_{i:02d}.png"
        img.save(img_path)
        cap_path = out_dir / f"{args.character}_{i:02d}.txt"
        cap_path.write_text(prompt, encoding="utf-8")
        print(f"[BOOTSTRAP] Saved {img_path.name}")

    del pipe
    torch.cuda.empty_cache()


def _load_image_caption_pairs(data_dir: Path, trigger: str, resolution: int):
    from PIL import Image
    from torchvision import transforms

    tfm = transforms.Compose([
        transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(resolution),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    files = sorted(p for p in data_dir.iterdir() if p.suffix.lower() in exts)
    if not files:
        raise FileNotFoundError(f"No images found in {data_dir}")

    pairs = []
    for img_path in files:
        img = Image.open(img_path).convert("RGB")
        cap_file = img_path.with_suffix(".txt")
        if cap_file.exists():
            cap = cap_file.read_text(encoding="utf-8").strip()
        else:
            cap = f"Pixar Disney 3D animated portrait of {trigger}, cinematic lighting"
        if trigger not in cap:
            cap = f"{trigger}, {cap}"
        pairs.append((tfm(img), cap))
    return pairs


def _bypass_incompatible_torchao() -> None:
    """Guard against Kaggle's preinstalled torchao==0.10.0 breaking peft."""
    import importlib.util
    import sys

    try:
        import torchao  # noqa: F401
        if tuple(int(x) for x in torchao.__version__.split(".")[:2] if x.isdigit()) < (0, 16):
            sys.modules["torchao"] = None
            _orig_find_spec = importlib.util.find_spec

            def _patched_find_spec(name, *a, **kw):
                if name == "torchao" or name.startswith("torchao."):
                    return None
                return _orig_find_spec(name, *a, **kw)

            importlib.util.find_spec = _patched_find_spec
    except Exception:
        pass


def mode_train(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel

    _bypass_incompatible_torchao()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, CLIPTextModel, CLIPTextModelWithProjection

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight_dtype = torch.float16 if device.type == "cuda" else torch.float32
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = _load_image_caption_pairs(data_dir, args.character, args.resolution)
    print(f"[INFO] Loaded {len(pairs)} training image(s) for '{args.character}' @ {args.resolution}px")

    # Load frozen encoders + VAE
    tokenizer_1 = AutoTokenizer.from_pretrained(args.base_model, subfolder="tokenizer")
    tokenizer_2 = AutoTokenizer.from_pretrained(args.base_model, subfolder="tokenizer_2")
    text_enc_1 = CLIPTextModel.from_pretrained(
        args.base_model, subfolder="text_encoder", torch_dtype=weight_dtype
    ).to(device).eval()
    text_enc_2 = CLIPTextModelWithProjection.from_pretrained(
        args.base_model, subfolder="text_encoder_2", torch_dtype=weight_dtype
    ).to(device).eval()
    vae = AutoencoderKL.from_pretrained(
        args.base_model, subfolder="vae", torch_dtype=torch.float32
    ).to(device).eval()
    noise_scheduler = DDPMScheduler.from_pretrained(args.base_model, subfolder="scheduler")

    unet = UNet2DConditionModel.from_pretrained(
        args.base_model, subfolder="unet", torch_dtype=weight_dtype
    ).to(device)
    unet.requires_grad_(False)
    unet.enable_gradient_checkpointing()

    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank,
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        lora_dropout=0.05,
    )
    unet = get_peft_model(unet, lora_cfg)
    unet.print_trainable_parameters()

    # Precompute latents + text embeddings once to save huge VRAM & time on T4
    print("[INFO] Precomputing latents & CLIP text embeddings...")
    cached = []
    add_time_ids = torch.tensor(
        [[args.resolution, args.resolution, 0, 0, args.resolution, args.resolution]],
        device=device,
        dtype=weight_dtype,
    )
    with torch.no_grad():
        for img_t, cap in pairs:
            lat = vae.encode(img_t.unsqueeze(0).to(device, dtype=torch.float32)).latent_dist.sample()
            lat = (lat * vae.config.scaling_factor).to(dtype=weight_dtype)

            tok1 = tokenizer_1(cap, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids.to(device)
            tok2 = tokenizer_2(cap, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids.to(device)
            out1 = text_enc_1(tok1, output_hidden_states=True)
            out2 = text_enc_2(tok2, output_hidden_states=True)
            prompt_embeds = torch.cat([out1.hidden_states[-2], out2.hidden_states[-2]], dim=-1)
            pooled_embeds = out2[0]
            cached.append((lat.cpu(), prompt_embeds.cpu(), pooled_embeds.cpu()))

    # Free encoders + VAE before optimizer step
    del vae, text_enc_1, text_enc_2
    torch.cuda.empty_cache()

    trainable_params = [p for p in unet.parameters() if p.requires_grad]
    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(trainable_params, lr=args.lr, weight_decay=1e-2)
        print("[INFO] Using 8-bit AdamW")
    except Exception:
        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-2)
        print("[INFO] Using standard AdamW")

    unet.train()
    losses: List[float] = []
    for step in range(1, args.steps + 1):
        lat_cpu, pe_cpu, pool_cpu = random.choice(cached)
        latents = lat_cpu.to(device)
        prompt_embeds = pe_cpu.to(device)
        pooled_embeds = pool_cpu.to(device)

        noise = torch.randn_like(latents)
        t = torch.randint(0, noise_scheduler.config.num_train_timesteps, (1,), device=device).long()
        noisy_latents = noise_scheduler.add_noise(latents, noise, t)

        added_cond = {"text_embeds": pooled_embeds, "time_ids": add_time_ids}
        pred = unet(noisy_latents, t, encoder_hidden_states=prompt_embeds, added_cond_kwargs=added_cond).sample
        loss = F.mse_loss(pred.float(), noise.float(), reduction="mean")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()

        losses.append(float(loss.item()))
        if step % 25 == 0 or step == 1 or step == args.steps:
            avg = sum(losses[-25:]) / len(losses[-25:])
            print(f"  [Step {step:03d}/{args.steps}] loss={loss.item():.4f} (avg25={avg:.4f})")

    # Save PEFT LoRA adapter cleanly
    unet.save_pretrained(str(out_dir))
    (out_dir / "trigger.txt").write_text(args.character, encoding="utf-8")
    print(f"[OK] Saved SDXL Character LoRA -> {out_dir}")


def mode_test(args: argparse.Namespace) -> None:
    import torch
    from diffusers import AutoPipelineForText2Image
    _bypass_incompatible_torchao()
    from peft import PeftModel

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe = AutoPipelineForText2Image.from_pretrained(
        args.base_model,
        torch_dtype=torch.float16,
        variant="fp16",
    ).to("cuda")
    pipe.unet = PeftModel.from_pretrained(pipe.unet, args.lora_dir)

    for emo, tmpl in EMOTION_SHOTS:
        prompt = f"Pixar Disney 3D animated style, {tmpl.format(tok=args.character)}"
        gen = torch.Generator(device="cuda").manual_seed(777)
        img = pipe(
            prompt=prompt,
            width=576,
            height=1024,
            num_inference_steps=4 if "turbo" in args.base_model.lower() else 25,
            guidance_scale=0.0 if "turbo" in args.base_model.lower() else 7.0,
            generator=gen,
        ).images[0]
        p = out_dir / f"{args.character}_{emo}.png"
        img.save(p)
        print(f"[TEST] Saved {p.name} | prompt='{prompt}'")

    del pipe
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Kavana SDXL Character LoRA Studio")
    parser.add_argument("--mode", choices=["bootstrap", "train", "test"], required=True)
    parser.add_argument("--base-model", type=str, default="stabilityai/sdxl-turbo")
    parser.add_argument("--character", type=str, default="ranbir_kavana")
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--data-dir", type=str, default="")
    parser.add_argument("--lora-dir", type=str, default="")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--num-images", type=int, default=12)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    if args.mode == "bootstrap":
        mode_bootstrap(args)
    elif args.mode == "train":
        mode_train(args)
    elif args.mode == "test":
        mode_test(args)


if __name__ == "__main__":
    main()
