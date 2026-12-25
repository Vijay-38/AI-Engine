"""Stage 1: Generate compact labeled latent dataset for TinyKavanaUNet (Kaggle T4).

Uses your proven teacher pipeline (`SDXL-Base-1.0` + `h94/IP-Adapter`) to generate
balanced Pixar-3D images across (character x emotion x shot) with:
  - Dynamic negative prompts so angry/jealous/crying/shocked REALLY emote
  - Lower ip_scale (0.42) on intense emotions so brows/mouth act freely
  - Encoding via tiny `madebyollin/taesdxl` (~5 MB) so Stage 2 & 3 NEVER need SDXL!

Outputs:
  - `<out>/dataset_latents.pt` : compact dict {latents, char_ids, emo_ids, shot_ids, height, width}
  - `<out>/_contact_sheet.png` : quick visual preview grid of teacher images
  - `<out>/refs/*.png`         : locked hero portraits per character
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from model import CHARACTERS, CHAR_TO_ID, EMO_TO_ID, EMOTIONS, SHOTS, SHOT_TO_ID

BASE_NEGATIVE = (
    "blurry, soft focus, stretched face, elongated nose, deformed, double eyebrows, "
    "bad anatomy, cross-eyed, photorealistic, creepy, ugly, lowres, watermark, text, logo"
)
NO_SMILE_NEG = "smiling, grin, happy, cheerful, laughing, smirk, "

CHAR_APPEARANCE: Dict[str, str] = {
    "aanya": "young Indian college woman, big brown eyes, long wavy dark hair, pastel pink top",
    "rohan": "young Indian college man, thick dark messy hair, sharp eyebrows, black shirt, dark backpack",
    "ranbir": "young Indian college man, wavy dark hair, warm brown eyes, white open-collar shirt",
}

EMOTION_DESC: Dict[str, str] = {
    "neutral": "calm relaxed neutral expression",
    "happy": "bright warm happy smile, joyful eyes",
    "angry": "angry furrowed brows, sharp glare, clenched jaw, upset",
    "jealous": "intense jealous side glare, narrowed eyes, tense jaw",
    "crying": "heartbroken crying face, glistening tears on cheeks, sad eyes",
    "shocked": "wide shocked eyes, eyebrows raised high, open mouth in disbelief",
    "shy": "shy bashful gentle smile, eyes glancing slightly down, soft blush",
    "defensive": "irritated defensive frown, furrowed brows, tense posture",
}

INTENSE_EMOTIONS = {"angry", "jealous", "crying", "shocked", "defensive"}

SHOT_DESC: Dict[str, str] = {
    "closeup": "tight medium close-up portrait",
    "medium": "waist-up medium shot",
    "three_quarter": "three-quarter angle portrait",
}


def _save_grid(images: List, out_path: Path, cols: int = 6) -> None:
    from PIL import Image

    if not images:
        return
    thumbs = [im.resize((160, 280), Image.Resampling.LANCZOS) for im in images]
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 160, rows * 280), (18, 14, 22))
    for i, im in enumerate(thumbs):
        r, c = divmod(i, cols)
        sheet.paste(im, (c * 160, r * 280))
    sheet.save(out_path)
    print(f"[OK] Saved contact sheet -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Generate TinyKavana teacher latents")
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/tiny_kavana_data_v3"))
    parser.add_argument("--samples-per-combo", type=int, default=6, help="Images per (char, emotion, shot). 3*8*3*6=432")
    parser.add_argument("--gen-width", type=int, default=512)
    parser.add_argument("--gen-height", type=int, default=896)
    parser.add_argument("--student-width", type=int, default=320, help="Student target width (divisible by 16)")
    parser.add_argument("--student-height", type=int, default=576, help="Student target height (divisible by 16)")
    parser.add_argument("--encoder", choices=["vae", "taesdxl"], default="vae", help="vae = sharper eyes/lips, taesdxl = tiny 5MB")
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--gpu-id", type=int, default=0, help="CUDA device index (0 or 1)")
    parser.add_argument("--shard-id", type=int, default=0, help="Worker shard index for multi-GPU")
    parser.add_argument("--num-shards", type=int, default=1, help="Total parallel workers (e.g. 2 for dual T4)")
    parser.add_argument("--heroes-only", action="store_true", help="Ensure all character hero portraits exist then exit")
    parser.add_argument("--merge-only", action="store_true", help="Merge shard_*.pt files into dataset_latents.pt")
    args = parser.parse_args()

    import torch

    if args.merge_only:
        shards = sorted(args.out.glob("dataset_shard_*.pt"))
        if not shards:
            raise FileNotFoundError(f"No dataset_shard_*.pt files found in {args.out}")
        blobs = [torch.load(s, map_location="cpu", weights_only=False) for s in shards]
        merged = dict(blobs[0])
        merged["latents"] = torch.cat([b["latents"] for b in blobs], dim=0)
        merged["char_ids"] = torch.cat([b["char_ids"] for b in blobs], dim=0)
        merged["emo_ids"] = torch.cat([b["emo_ids"] for b in blobs], dim=0)
        merged["shot_ids"] = torch.cat([b["shot_ids"] for b in blobs], dim=0)
        out_pt = args.out / "dataset_latents.pt"
        torch.save(merged, out_pt)
        mb = out_pt.stat().st_size / (1024 * 1024)
        print(f"[MERGED] {len(shards)} shards -> {tuple(merged['latents'].shape)} at {out_pt} ({mb:.1f} MB)")
        return

    from diffusers import AutoPipelineForText2Image, AutoencoderKL, AutoencoderTiny
    from PIL import Image
    from torchvision import transforms

    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    args.out.mkdir(parents=True, exist_ok=True)
    refs_dir = args.out / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    repo_refs_dir = SCRIPT_DIR.parent / "image_studio" / "refs"

    # Load teacher SDXL-Base-1.0 (do NOT enable attention slicing so IP-Adapter works!)
    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    ).to(device)

    # Ensure 1 neutral hero portrait per character
    hero_imgs: Dict[str, Image.Image] = {}
    for ch in CHARACTERS:
        local_ref = refs_dir / f"{ch}_hero.png"
        repo_ref = repo_refs_dir / f"{ch}_hero.png"
        if local_ref.exists():
            hero_imgs[ch] = Image.open(local_ref).convert("RGB")
        elif repo_ref.exists():
            hero_imgs[ch] = Image.open(repo_ref).convert("RGB")
            hero_imgs[ch].save(local_ref)
            print(f"[REF] Loaded bundled hero {repo_ref.name}")
        else:
            prompt = (
                f"Pixar Disney 3D animated movie still, calm neutral expression, "
                f"medium close-up portrait of {CHAR_APPEARANCE[ch]}, golden hour college hallway bokeh"
            )
            gen = torch.Generator(device=device).manual_seed(42)
            im = pipe(
                prompt=prompt,
                negative_prompt=BASE_NEGATIVE,
                width=args.gen_width,
                height=args.gen_height,
                num_inference_steps=28,
                guidance_scale=7.0,
                generator=gen,
            ).images[0]
            im.save(local_ref)
            hero_imgs[ch] = im
            print(f"[REF] Generated hero -> {local_ref.name}")

    if args.heroes_only:
        del pipe
        torch.cuda.empty_cache()
        print("[OK] All character hero portraits ready.")
        return

    pipe.load_ip_adapter(
        "h94/IP-Adapter",
        subfolder="sdxl_models",
        weight_name="ip-adapter_sdxl.bin",
    )

    # Load autoencoder matching SDXL latent space (vae = crispest eyes/skin, taesdxl = tiny 5MB)
    if args.encoder == "vae":
        encoder_model = AutoencoderKL.from_pretrained(
            "madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16
        ).to(device).eval()
        print("[ENCODER] Using madebyollin/sdxl-vae-fp16-fix (sharp latent encoding)")
    else:
        encoder_model = AutoencoderTiny.from_pretrained(
            "madebyollin/taesdxl", torch_dtype=torch.float16
        ).to(device).eval()
        print("[ENCODER] Using madebyollin/taesdxl (~5 MB tiny autoencoder)")
    to_tensor = transforms.Compose([
        transforms.Resize((args.student_height, args.student_width), interpolation=transforms.InterpolationMode.LANCZOS),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])

    latents_list: List[torch.Tensor] = []
    char_ids: List[int] = []
    emo_ids: List[int] = []
    shot_ids: List[int] = []
    preview_imgs: List[Image.Image] = []

    all_jobs = [
        (ch, emo, shot, k)
        for ch in CHARACTERS
        for emo in EMOTIONS
        for shot in SHOTS
        for k in range(args.samples_per_combo)
    ]
    my_jobs = [
        (idx, job)
        for idx, job in enumerate(all_jobs)
        if idx % args.num_shards == args.shard_id
    ]
    total = len(my_jobs)
    print(
        f"[INFO] Shard {args.shard_id}/{args.num_shards} on {device}: "
        f"{total} / {len(all_jobs)} teacher image(s) -> {args.student_width}x{args.student_height} latents"
    )
    count = 0
    current_emo = None
    for global_idx, (ch, emo, shot, k) in my_jobs:
        is_intense = emo in INTENSE_EMOTIONS
        ip_scale = 0.42 if is_intense else 0.58
        neg = (NO_SMILE_NEG + BASE_NEGATIVE) if is_intense else BASE_NEGATIVE
        if emo != current_emo:
            pipe.set_ip_adapter_scale(ip_scale)
            current_emo = emo

        count += 1
        seed = args.seed + (global_idx + 1) * 17
        prompt = (
            f"Pixar Disney 3D animated movie still, {EMOTION_DESC[emo]}, "
            f"{SHOT_DESC[shot]} of {CHAR_APPEARANCE[ch]}, golden hour college hallway bokeh"
        )
        gen = torch.Generator(device=device).manual_seed(seed)
        im = pipe(
            prompt=prompt,
            negative_prompt=neg,
            ip_adapter_image=hero_imgs[ch],
            width=args.gen_width,
            height=args.gen_height,
            num_inference_steps=args.steps,
            guidance_scale=7.0,
            generator=gen,
        ).images[0]

        with torch.no_grad():
            pix = to_tensor(im).unsqueeze(0).to(device, dtype=torch.float16)
            if args.encoder == "vae":
                lat = encoder_model.encode(pix).latent_dist.sample() * encoder_model.config.scaling_factor
                lat = lat.float().cpu()
            else:
                lat = encoder_model.encode(pix).latents.float().cpu()

        latents_list.append(lat)
        char_ids.append(CHAR_TO_ID[ch])
        emo_ids.append(EMO_TO_ID[emo])
        shot_ids.append(SHOT_TO_ID[shot])

        if len(preview_imgs) < 24 and k == 0 and shot == "closeup":
            preview_imgs.append(im)

        if count % 12 == 0 or count == total:
            print(f"  [shard {args.shard_id} | {count:03d}/{total}] {ch}/{emo}/{shot} latent={tuple(lat.shape)}")

    del pipe, encoder_model
    torch.cuda.empty_cache()

    lat_tensor = torch.cat(latents_list, dim=0)
    payload = {
        "latents": lat_tensor,
        "char_ids": torch.tensor(char_ids, dtype=torch.long),
        "emo_ids": torch.tensor(emo_ids, dtype=torch.long),
        "shot_ids": torch.tensor(shot_ids, dtype=torch.long),
        "student_width": args.student_width,
        "student_height": args.student_height,
        "encoder_type": args.encoder,
        "characters": CHARACTERS,
        "emotions": EMOTIONS,
        "shots": SHOTS,
    }
    if args.num_shards > 1:
        out_pt = args.out / f"dataset_shard_{args.shard_id}.pt"
    else:
        out_pt = args.out / "dataset_latents.pt"
    torch.save(payload, out_pt)
    mb = out_pt.stat().st_size / (1024 * 1024)
    print(f"[OK] Saved {tuple(lat_tensor.shape)} -> {out_pt} ({mb:.1f} MB)")
    sheet_name = f"_contact_sheet_s{args.shard_id}.png" if args.num_shards > 1 else "_contact_sheet.png"
    _save_grid(preview_imgs, args.out / sheet_name, cols=6)


if __name__ == "__main__":
    main()
