"""Kavana Reusable Movie-Grade Pixar-3D Library Generator (Kaggle T4 / Dual T4).

Generates a crisp, face-locked, reusable `.webp` asset library ONCE using
`stabilityai/stable-diffusion-xl-base-1.0` + `h94/IP-Adapter` locked to your
3 bundled hero portraits (`image_studio/refs/{aanya,rohan,ranbir}_hero.png`).

Outputs:
  - `<out>/webp/<char>/<emotion>.webp`     : crisp 720x1280 portraits (~50-100 KB each)
  - `<out>/webp/scenes/<scene>.webp`       : 4 cinematic campus backgrounds
  - `<out>/webp/couples/<couple>.webp`     : 2 romantic/dramatic couple key shots
  - `<out>/sheets/sheet_<char>.png`        : contact sheet per character for visual review
  - `<out>/library_manifest.json`          : index consumed directly by kavana_studio/player/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

CHARACTERS: List[str] = ["aanya", "rohan", "ranbir"]
EMOTIONS: List[str] = [
    "neutral",
    "happy",
    "angry",
    "jealous",
    "crying",
    "shocked",
    "shy",
    "defensive",
]

CHAR_APPEARANCE: Dict[str, str] = {
    "aanya": "young Indian college woman, big expressive brown eyes, long wavy dark brown hair, pastel pink fitted top, gold earrings",
    "rohan": "handsome young Indian college man, thick dark messy hair, sharp eyebrows, black open-collar shirt, dark backpack",
    "ranbir": "charming young Indian college man, wavy dark hair, warm brown eyes, crisp white open-collar shirt",
}

EMOTION_SPECS: Dict[str, Dict[str, object]] = {
    "neutral":   {"desc": "calm relaxed neutral expression, soft natural gaze", "ip_scale": 0.60, "no_smile": False},
    "happy":     {"desc": "radiant genuine happy smile, warm sparkling eyes", "ip_scale": 0.60, "no_smile": False},
    "angry":     {"desc": "angry furrowed brows, fierce intense glare, clenched jaw, tense face", "ip_scale": 0.40, "no_smile": True},
    "jealous":   {"desc": "intense jealous side glare, narrowed suspicious eyes, tightened lips", "ip_scale": 0.40, "no_smile": True},
    "crying":    {"desc": "heartbroken crying face, glistening tears rolling down cheeks, red watery eyes, trembling lips", "ip_scale": 0.40, "no_smile": True},
    "shocked":   {"desc": "wide shocked eyes, eyebrows raised high, mouth open in stunned disbelief", "ip_scale": 0.40, "no_smile": True},
    "shy":       {"desc": "shy bashful gentle smile, soft pink blush, eyes glancing slightly down", "ip_scale": 0.56, "no_smile": False},
    "defensive": {"desc": "irritated defensive frown, angled brows, arms slightly tense, frustrated expression", "ip_scale": 0.42, "no_smile": True},
}

BASE_NEGATIVE = (
    "blurry, soft focus, lowres, stretched face, elongated nose, double eyebrows, "
    "bad anatomy, cross-eyed, mutated hands, extra fingers, photorealistic, creepy, "
    "ugly, watermark, text, logo, signature, borders"
)
NO_SMILE_PREFIX = "smiling, grin, happy, cheerful, laughing, smirk, joyful, "

SCENES: Dict[str, str] = {
    "hallway_golden": "empty sunlit Indian college corridor hallway, arched windows, warm golden hour sunbeams, bokeh depth of field, movie background",
    "canteen": "cozy sunlit university cafe canteen interior, wooden tables, warm pendant lights, soft bokeh background, animated movie set",
    "library_rain": "warm college library window seat during gentle rain outside, bookshelves, soft amber desk lamp, raindrops on glass, bokeh",
    "rooftop_sunset": "romantic college rooftop terrace at golden orange sunset, fairy lights, blurred city skyline, warm movie sky",
}

COUPLES: Dict[str, str] = {
    "ranbir_aanya_close": "romantic tender close-up of a handsome young Indian college man in a white shirt and a pretty young Indian college woman in a pastel pink top smiling softly face to face, golden hour college hallway bokeh",
    "rohan_aanya_clash": "dramatic confrontation between a jealous young Indian college man in a black shirt and an upset young Indian college woman in a pastel pink top in a sunlit college hallway, emotional tension, movie still",
}

STYLE_PREFIX = (
    "feature film Pixar Disney 3D animated movie still, ultra detailed skin texture and hair strands, "
    "volumetric golden hour rim lighting, cinematic shallow depth of field, crisp expressive eyes"
)


def save_sheet(items: List[tuple], out_path: Path, cols: int = 4) -> None:
    from PIL import Image, ImageDraw

    if not items:
        return
    tw, th = 220, 390
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * (th + 28)), (18, 14, 22))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, im) in enumerate(items):
        r, c = divmod(idx, cols)
        thumb = im.resize((tw, th), Image.Resampling.LANCZOS)
        x, y = c * tw, r * (th + 28)
        sheet.paste(thumb, (x, y))
        draw.text((x + 8, y + th + 6), label, fill=(245, 240, 248))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    print(f"[SHEET] Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build reusable Pixar-3D Kavana WebP library")
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working/kavana_library"))
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=1280)
    parser.add_argument("--gen-width", type=int, default=576)
    parser.add_argument("--gen-height", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--chars", type=str, default="aanya,rohan,ranbir")
    parser.add_argument("--include-scenes", action="store_true")
    parser.add_argument("--webp-quality", type=int, default=88)
    parser.add_argument("--manifest-only", action="store_true")
    args = parser.parse_args()

    webp_root = args.out / "webp"
    png_root = args.out / "png"
    sheet_root = args.out / "sheets"

    if args.manifest_only:
        manifest: Dict[str, object] = {"characters": {}, "scenes": {}, "couples": {}}
        for ch in CHARACTERS:
            ch_map: Dict[str, str] = {}
            for emo in EMOTIONS:
                rel = f"{ch}/{emo}.webp"
                if (webp_root / rel).exists():
                    ch_map[emo] = rel
            if ch_map:
                manifest["characters"][ch] = ch_map
        for sc in SCENES:
            rel = f"scenes/{sc}.webp"
            if (webp_root / rel).exists():
                manifest["scenes"][sc] = rel
        for cp in COUPLES:
            rel = f"couples/{cp}.webp"
            if (webp_root / rel).exists():
                manifest["couples"][cp] = rel
        m_path = args.out / "library_manifest.json"
        m_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[OK] Wrote {m_path}")
        return

    import torch
    from diffusers import AutoPipelineForText2Image
    from PIL import Image

    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    repo_refs = Path(__file__).resolve().parent.parent / "image_studio" / "refs"
    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
    ).to(device)

    def save_pair(im: Image.Image, rel_no_ext: str) -> Image.Image:
        out_png = png_root / f"{rel_no_ext}.png"
        out_webp = webp_root / f"{rel_no_ext}.webp"
        out_png.parent.mkdir(parents=True, exist_ok=True)
        out_webp.parent.mkdir(parents=True, exist_ok=True)
        final_im = im.resize((args.width, args.height), Image.Resampling.LANCZOS)
        final_im.save(out_png)
        final_im.save(out_webp, "WEBP", quality=args.webp_quality, method=6)
        return final_im

    # Optional: scenes & couples (pure SDXL, no IP-Adapter needed)
    if args.include_scenes:
        for i, (name, desc) in enumerate(SCENES.items()):
            prompt = f"{STYLE_PREFIX}, {desc}"
            gen = torch.Generator(device=device).manual_seed(args.seed + 500 + i * 11)
            im = pipe(
                prompt=prompt, negative_prompt=BASE_NEGATIVE,
                width=args.gen_width, height=args.gen_height,
                num_inference_steps=args.steps, guidance_scale=7.0, generator=gen,
            ).images[0]
            save_pair(im, f"scenes/{name}")
            print(f"[SCENE] Saved scenes/{name}.webp")

        for i, (name, desc) in enumerate(COUPLES.items()):
            prompt = f"{STYLE_PREFIX}, {desc}"
            gen = torch.Generator(device=device).manual_seed(args.seed + 900 + i * 13)
            im = pipe(
                prompt=prompt, negative_prompt=BASE_NEGATIVE,
                width=args.gen_width, height=args.gen_height,
                num_inference_steps=args.steps, guidance_scale=7.2, generator=gen,
            ).images[0]
            save_pair(im, f"couples/{name}")
            print(f"[COUPLE] Saved couples/{name}.webp")

    # Load IP-Adapter for face-locked character emotions
    target_chars = [c.strip() for c in args.chars.split(",") if c.strip() in CHARACTERS]
    if target_chars:
        pipe.load_ip_adapter(
            "h94/IP-Adapter",
            subfolder="sdxl_models",
            weight_name="ip-adapter_sdxl.bin",
        )
        for ch in target_chars:
            hero_path = repo_refs / f"{ch}_hero.png"
            if not hero_path.exists():
                raise FileNotFoundError(f"Missing hero portrait: {hero_path}")
            hero_im = Image.open(hero_path).convert("RGB")
            sheet_items: List[tuple] = []

            for e_idx, emo in enumerate(EMOTIONS):
                spec = EMOTION_SPECS[emo]
                ip_scale = float(spec["ip_scale"])
                neg = (NO_SMILE_PREFIX + BASE_NEGATIVE) if spec["no_smile"] else BASE_NEGATIVE
                prompt = (
                    f"{STYLE_PREFIX}, {spec['desc']}, medium close-up of "
                    f"{CHAR_APPEARANCE[ch]}, warm golden college hallway bokeh"
                )
                pipe.set_ip_adapter_scale(ip_scale)
                gen = torch.Generator(device=device).manual_seed(args.seed + e_idx * 17)
                im = pipe(
                    prompt=prompt, negative_prompt=neg,
                    ip_adapter_image=hero_im,
                    width=args.gen_width, height=args.gen_height,
                    num_inference_steps=args.steps, guidance_scale=7.2, generator=gen,
                ).images[0]
                final_im = save_pair(im, f"{ch}/{emo}")
                sheet_items.append((f"{ch} / {emo}", final_im))
                print(f"[LIB] Saved {ch}/{emo}.webp (ip_scale={ip_scale})")

            save_sheet(sheet_items, sheet_root / f"sheet_{ch}.png", cols=4)

    del pipe
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
