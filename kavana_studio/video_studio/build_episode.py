"""Kavana Offline 9:16 Video Episode Studio.

Turns a polished episode script JSON (`sample_episode_script.json`) into crisp,
shippable 9:16 MP4 clips served instantaneously by the Kavana player.

Stages (run sequentially so free Kaggle T4 VRAM never overflows):
  1. keyframes : Consistent 9:16 Pixar-style character frames (`refs/` + SDXL/API)
  2. audio     : Emotional Hinglish voiceover (Edge TTS free / Sarvam AI / ElevenLabs)
  3. video     : Image-to-Video animation (LTX-Video / Wan2.1 / fal.ai API)
  4. lipsync   : Audio-driven lip-sync onto video clips (MuseTalk / LatentSync / API)
  5. manifest  : Export playable episode JSON pointing to final `clips/*.mp4`

Example usage:
  # Free voiceovers right now (no GPU needed):
  python build_episode.py --script sample_episode_script.json --out out_ep01 --stage audio --tts-provider edge

  # Export final manifest for the 9:16 player:
  python build_episode.py --script sample_episode_script.json --out out_ep01 --stage manifest

  # Check exact prompts & missing assets:
  python build_episode.py --script sample_episode_script.json --out out_ep01 --stage plan
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Dict, List


def iter_beats(episode: Dict[str, Any]):
    for scene in episode.get("scenes", []):
        for beat in scene.get("beats", []):
            yield scene, beat


def full_image_prompt(episode: Dict[str, Any], beat: Dict[str, Any]) -> str:
    style = episode.get("style_prefix", "")
    speaker = beat.get("speaker", "")
    char = episode.get("characters", {}).get(speaker, {})
    appearance = char.get("appearance", "")
    shot = beat.get("image_prompt", "")
    return ", ".join(p for p in [style, appearance, shot] if p)


def stage_plan(episode: Dict[str, Any], out_dir: Path) -> None:
    beats = list(iter_beats(episode))
    print(f"=== EPISODE PLAN: {episode.get('title')} ({len(beats)} beats) ===")
    for i, (scene, beat) in enumerate(beats, 1):
        cid = beat["clip_id"]
        kf = out_dir / "keyframes" / f"{cid}.png"
        au = out_dir / "audio" / f"{cid}.mp3"
        raw_v = out_dir / "video_raw" / f"{cid}.mp4"
        fin_v = out_dir / "clips" / f"{cid}.mp4"
        print(
            f"{i:02d}. {cid} [{beat['speaker']}/{beat['emotion']}] "
            f"kf={'OK' if kf.exists() else '--'} "
            f"audio={'OK' if au.exists() else '--'} "
            f"raw_vid={'OK' if raw_v.exists() else '--'} "
            f"final={'OK' if fin_v.exists() else '--'}"
        )


async def _edge_tts_one(text: str, voice: str, out_path: Path) -> None:
    import edge_tts

    comm = edge_tts.Communicate(text=text, voice=voice, rate="+0%")
    await comm.save(str(out_path))


def _sarvam_tts_one(text: str, speaker: str, out_path: Path, api_key: str) -> None:
    url = "https://api.sarvam.ai/text-to-speech"
    payload = {
        "inputs": [text],
        "target_language_code": "hi-IN",
        "speaker": speaker,
        "pace": 1.0,
        "speech_sample_rate": 24000,
        "enable_preprocessing": True,
        "model": "bulbul:v2",
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "api-subscription-key": api_key},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    import base64

    audio_b64 = data["audios"][0]
    out_path.write_bytes(base64.b64decode(audio_b64))


def stage_audio(episode: Dict[str, Any], out_dir: Path, provider: str) -> None:
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    chars = episode.get("characters", {})

    for _, beat in iter_beats(episode):
        line = (beat.get("line") or "").strip()
        if not line or line == "...":
            continue
        cid = beat["clip_id"]
        char = chars.get(beat["speaker"], {})
        if provider == "edge":
            out_path = audio_dir / f"{cid}.mp3"
            voice = char.get("edge_tts_voice", "hi-IN-SwaraNeural")
            asyncio.run(_edge_tts_one(line, voice, out_path))
            print(f"[AUDIO/edge] {out_path.name} ({voice})")
        elif provider == "sarvam":
            api_key = os.environ.get("SARVAM_API_KEY", "")
            if not api_key:
                raise RuntimeError("Set SARVAM_API_KEY environment variable for Sarvam AI TTS.")
            out_path = audio_dir / f"{cid}.wav"
            speaker = char.get("sarvam_speaker", "anushka")
            _sarvam_tts_one(line, speaker, out_path, api_key)
            print(f"[AUDIO/sarvam] {out_path.name} ({speaker})")
        else:
            raise ValueError(f"Unsupported --tts-provider: {provider}")


def stage_keyframes_sdxl(episode: Dict[str, Any], out_dir: Path) -> None:
    """Generate 9:16 Pixar-style keyframes using SDXL (fits on a single Kaggle T4)."""
    import torch
    from diffusers import AutoPipelineForText2Image

    kf_dir = out_dir / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)

    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sdxl-turbo",
        torch_dtype=torch.float16,
        variant="fp16",
    ).to("cuda")

    w, h = episode.get("resolution", [720, 1280])
    # SDXL-friendly portrait dims divisible by 8
    gen_w, gen_h = (576, 1024) if w <= 720 else (w, h)

    for _, beat in iter_beats(episode):
        cid = beat["clip_id"]
        out_path = kf_dir / f"{cid}.png"
        if out_path.exists():
            print(f"[KF] Skipping existing {out_path.name}")
            continue
        prompt = full_image_prompt(episode, beat)
        img = pipe(
            prompt=prompt,
            width=gen_w,
            height=gen_h,
            num_inference_steps=4,
            guidance_scale=0.0,
        ).images[0]
        img.save(out_path)
        print(f"[KF] Saved {out_path.name}")

    del pipe
    torch.cuda.empty_cache()


def stage_video_fallback_kenburns(episode: Dict[str, Any], out_dir: Path) -> None:
    """Fast CPU/FFmpeg fallback: turns 9:16 keyframes + audio into smooth cinematic MP4s."""
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    for _, beat in iter_beats(episode):
        cid = beat["clip_id"]
        kf = out_dir / "keyframes" / f"{cid}.png"
        if not kf.exists():
            print(f"[VID/skip] Missing keyframe {kf}")
            continue
        audio = out_dir / "audio" / f"{cid}.mp3"
        if not audio.exists():
            audio = out_dir / "audio" / f"{cid}.wav"
        out_mp4 = clips_dir / f"{cid}.mp4"
        if audio.exists():
            cmd = [
                "ffmpeg", "-y", "-loop", "1", "-i", str(kf), "-i", str(audio),
                "-vf", "scale=720:1280:force_original_aspect_ratio=increase,crop=720:1280,"
                       "zoompan=z='min(zoom+0.0012,1.08)':d=125:s=720x1280:fps=25",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                "-shortest", str(out_mp4),
            ]
        else:
            cmd = [
                "ffmpeg", "-y", "-loop", "1", "-i", str(kf), "-t", "3.0",
                "-vf", "scale=720:1280:force_original_aspect_ratio=increase,crop=720:1280,"
                       "zoompan=z='min(zoom+0.0015,1.08)':d=75:s=720x1280:fps=25",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_mp4),
            ]
        subprocess.run(cmd, check=True)
        print(f"[VID/kenburns] Saved {out_mp4.name}")


def stage_manifest(episode: Dict[str, Any], out_dir: Path) -> Path:
    """Export playable episode JSON with final MP4 URLs for the 9:16 player."""
    out_dir.mkdir(parents=True, exist_ok=True)
    playable = json.loads(json.dumps(episode))
    for _, beat in iter_beats(playable):
        cid = beat["clip_id"]
        beat["video_url"] = f"clips/{cid}.mp4"
        audio_mp3 = out_dir / "audio" / f"{cid}.mp3"
        audio_wav = out_dir / "audio" / f"{cid}.wav"
        if audio_mp3.exists():
            beat["audio_url"] = f"audio/{cid}.mp3"
        elif audio_wav.exists():
            beat["audio_url"] = f"audio/{cid}.wav"
    out_path = out_dir / "episode_playable.json"
    out_path.write_text(json.dumps(playable, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Wrote playable manifest -> {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Kavana Offline 9:16 Video Episode Studio")
    parser.add_argument("--script", type=Path, default=Path(__file__).resolve().parent / "sample_episode_script.json")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "out_ep01")
    parser.add_argument("--stage", choices=["plan", "keyframes", "audio", "kenburns", "manifest"], default="plan")
    parser.add_argument("--tts-provider", choices=["edge", "sarvam"], default="edge")
    args = parser.parse_args()

    episode = json.loads(args.script.read_text(encoding="utf-8"))
    if args.stage == "plan":
        stage_plan(episode, args.out)
    elif args.stage == "audio":
        stage_audio(episode, args.out, args.tts_provider)
    elif args.stage == "keyframes":
        stage_keyframes_sdxl(episode, args.out)
    elif args.stage == "kenburns":
        stage_video_fallback_kenburns(episode, args.out)
    elif args.stage == "manifest":
        stage_manifest(episode, args.out)


if __name__ == "__main__":
    main()
