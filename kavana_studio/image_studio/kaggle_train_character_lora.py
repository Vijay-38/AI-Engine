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

NEGATIVE_PROMPT = (
    "blurry, soft focus, stretched face, elongated nose, deformed, double eyebrows, "
    "bad anatomy, cross-eyed, photorealistic, creepy, ugly, lowres, watermark, text, logo"
)

EMOTION_SHOTS = [
    ("happy", "medium close-up of {tok}, smiling warmly, bright expressive eyes, golden hour sunlit college hallway"),
    ("angry", "medium close-up of {tok}, angry furrowed brows, sharp glare, jaw clenched, dramatic hallway lighting"),
    ("shocked", "medium close-up of {tok}, wide shocked eyes, eyebrows raised, mouth open in disbelief, warm indoor light"),
    ("crying", "medium close-up of {tok}, sad heartbroken expression with glistening tears, soft bokeh background"),
]


def _make_pipe(base_model: str):
    import torch
    from diffusers import AutoPipelineForText2Image

    kwargs = {"torch_dtype": torch.float16, "variant": "fp16", "use_safetensors": True}
    try:
        pipe = AutoPipelineForText2Image.from_pretrained(base_model, **kwargs).to("cuda")
    except Exception:
        kwargs.pop("variant", None)
        pipe = AutoPipelineForText2Image.from_pretrained(base_model, **kwargs).to("cuda")
    # Note: do NOT call enable_attention_slicing() — it installs SlicedAttnProcessor
    # which breaks pipe.load_ip_adapter() in diffusers. SDPA handles T4 VRAM natively.
    return pipe


def _save_contact_sheet(image_paths: List[Path], out_path: Path, cols: int = 4) -> None:
    from PIL import Image

    if not image_paths:
        return
    thumbs = [Image.open(p).convert("RGB").resize((240, 420), Image.Resampling.LANCZOS) for p in image_paths]
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 240, rows * 420), (18, 14, 22))
    for idx, im in enumerate(thumbs):
        r, c = divmod(idx, cols)
        sheet.paste(im, (c * 240, r * 420))
    sheet.save(out_path)
    print(f"[OK] Saved contact sheet -> {out_path}")


def mode_bootstrap(args: argparse.Namespace) -> None:
    import torch
    from PIL import Image

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe = _make_pipe(args.base_model)
    is_turbo = "turbo" in args.base_model.lower()

    hero_img = None
    if args.hero_image:
        hero_path = Path(args.hero_image)
        if not hero_path.exists():
            raise FileNotFoundError(f"Hero image not found: {hero_path}")
        hero_img = Image.open(hero_path).convert("RGB")
        print(f"[IP-ADAPTER] Loading h94/IP-Adapter (ip-adapter_sdxl.bin) for {hero_path.name}...")
        pipe.load_ip_adapter(
            "h94/IP-Adapter",
            subfolder="sdxl_models",
            weight_name="ip-adapter_sdxl.bin",
        )
        pipe.set_ip_adapter_scale(args.ip_scale)
        print(f"[IP-ADAPTER] Locked to hero image with scale={args.ip_scale}")

    base_prompt = args.prompt.strip()
    if args.character not in base_prompt:
        base_prompt = f"{args.character}, {base_prompt}"

    variations = [
        "front medium close-up portrait, gentle confident smile",
        "three-quarter left view, warm friendly smile",
        "three-quarter right view, calm thoughtful gaze",
        "front medium close-up, happy laughing expression",
        "front medium close-up, angry furrowed brows, jaw clenched",
        "front medium close-up, shocked wide eyes, mouth slightly open",
        "front medium close-up, sad heartbroken expression with soft tears",
        "front medium close-up, jealous intense glare, looking aside",
        "front medium close-up, shy bashful smile, eyes looking slightly down",
        "waist-up shot standing in warm sunlit college hallway",
        "medium portrait, serious calm protective expression",
        "medium close-up, warm golden rim lighting, soft bokeh",
    ]

    saved_paths: List[Path] = []
    for i in range(args.num_images):
        seed = args.seed + i * 7
        gen = torch.Generator(device="cuda").manual_seed(seed)
        prompt = f"{base_prompt}, {variations[i % len(variations)]}"
        call_kwargs = {
            "prompt": prompt,
            "negative_prompt": None if is_turbo else NEGATIVE_PROMPT,
            "width": args.width,
            "height": args.height,
            "num_inference_steps": 4 if is_turbo else args.infer_steps,
            "guidance_scale": 0.0 if is_turbo else args.guidance_scale,
            "generator": gen,
        }
        if hero_img is not None:
            call_kwargs["ip_adapter_image"] = hero_img
        img = pipe(**call_kwargs).images[0]
        img_path = out_dir / f"{args.character}_{i:02d}.png"
        img.save(img_path)
        cap_path = out_dir / f"{args.character}_{i:02d}.txt"
        cap_path.write_text(prompt, encoding="utf-8")
        saved_paths.append(img_path)
        tag = "IP-LOCKED" if hero_img is not None else "BOOTSTRAP"
        print(f"[{tag}] Saved {img_path.name} ({args.width}x{args.height}, seed={seed})")

    _save_contact_sheet(saved_paths, out_dir / "_contact_sheet.png", cols=4)
    del pipe
    torch.cuda.empty_cache()


def _load_image_caption_pairs(data_dir: Path, trigger: str, width: int, height: int):
    from PIL import Image, ImageOps
    from torchvision import transforms

    tfm = transforms.Compose([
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
        # Preserve portrait aspect ratio without stretching or squashing faces
        img = ImageOps.fit(img, (width, height), method=Image.Resampling.LANCZOS)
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

    pairs = _load_image_caption_pairs(data_dir, args.character, args.width, args.height)
    print(f"[INFO] Loaded {len(pairs)} training image(s) for '{args.character}' @ {args.width}x{args.height}")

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
        [[args.height, args.width, 0, 0, args.height, args.width]],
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
    alphas_cumprod = noise_scheduler.alphas_cumprod.to(device)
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
        # Min-SNR weighting (gamma=5.0) improves sharpness & stabilizes emotion fidelity
        raw_loss = F.mse_loss(pred.float(), noise.float(), reduction="mean")
        alpha = alphas_cumprod[t].float()
        snr = alpha / (1.0 - alpha).clamp(min=1e-6)
        snr_weight = (torch.minimum(snr, torch.full_like(snr, 5.0)) / snr.clamp(min=1e-6)).mean()
        loss = raw_loss * snr_weight

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()

        losses.append(float(raw_loss.item()))
        if step % 25 == 0 or step == 1 or step == args.steps:
            avg = sum(losses[-25:]) / len(losses[-25:])
            print(f"  [Step {step:03d}/{args.steps}] mse={raw_loss.item():.4f} (avg25={avg:.4f})")

    # Save PEFT LoRA adapter cleanly
    unet.save_pretrained(str(out_dir))
    (out_dir / "trigger.txt").write_text(args.character, encoding="utf-8")
    print(f"[OK] Saved SDXL Character LoRA -> {out_dir}")


def mode_test(args: argparse.Namespace) -> None:
    import torch
    _bypass_incompatible_torchao()
    from peft import PeftModel

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe = _make_pipe(args.base_model)
    pipe.unet = PeftModel.from_pretrained(pipe.unet, args.lora_dir)
    is_turbo = "turbo" in args.base_model.lower()

    for emo, tmpl in EMOTION_SHOTS:
        prompt = f"Pixar Disney 3D animated movie still, {tmpl.format(tok=args.character)}"
        gen = torch.Generator(device="cuda").manual_seed(args.seed)
        img = pipe(
            prompt=prompt,
            negative_prompt=None if is_turbo else NEGATIVE_PROMPT,
            width=args.width,
            height=args.height,
            num_inference_steps=4 if is_turbo else args.infer_steps,
            guidance_scale=0.0 if is_turbo else args.guidance_scale,
            generator=gen,
        ).images[0]
        p = out_dir / f"{args.character}_{emo}.png"
        img.save(p)
        print(f"[TEST] Saved {p.name} ({args.width}x{args.height}) | prompt='{prompt}'")

    del pipe
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Kavana SDXL Character LoRA Studio")
    parser.add_argument("--mode", choices=["bootstrap", "train", "test"], required=True)
    parser.add_argument("--base-model", type=str, default="stabilityai/stable-diffusion-xl-base-1.0")
    parser.add_argument("--character", type=str, default="ranbir_kavana")
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--data-dir", type=str, default="")
    parser.add_argument("--lora-dir", type=str, default="")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--num-images", type=int, default=12)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=896)
    parser.add_argument("--infer-steps", type=int, default=28)
    parser.add_argument("--guidance-scale", type=float, default=7.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hero-image", type=str, default="", help="Single hero portrait for IP-Adapter face-locked bootstrap")
    parser.add_argument("--ip-scale", type=float, default=0.65, help="IP-Adapter identity lock strength (0.5-0.8)")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--steps", type=int, default=400)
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
