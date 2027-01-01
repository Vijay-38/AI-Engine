import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory

BASE_DIR = Path(__file__).resolve().parent
JOB_DIR = BASE_DIR / "job_build"
DOWNLOAD_DIR = BASE_DIR / "downloads"
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
JOB_DIR.mkdir(parents=True, exist_ok=True)

KERNEL_SLUG = os.environ.get("KAVANA_KAGGLE_SLUG", "kavana-remote-job")

app = Flask(__name__)

STATE = {
    "status": "idle",       # idle | pushing | running | downloading | complete | error
    "message": "Ready. Enter a prompt and click Generate on Kaggle.",
    "kernel_ref": "",
    "prompt": "",
    "character": "aanya",
    "mode": "image",
    "started_at": None,
    "last_files": [],
    "error": "",
}
LOCK = threading.Lock()


def _kaggle_username() -> str | None:
    """Read username only (never reads or exposes the API key)."""
    env_user = os.environ.get("KAGGLE_USERNAME", "").strip()
    if env_user:
        return env_user
    cfg = Path.home() / ".kaggle" / "kaggle.json"
    if cfg.exists():
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
            return data.get("username")
        except Exception:
            return None
    return None


def _run_cmd(args: list[str], timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout)


def _build_kernel_files(username: str, prompt: str, character: str, mode: str) -> str:
    """Write kernel-metadata.json + run_job.ipynb into JOB_DIR."""
    if JOB_DIR.exists():
        shutil.rmtree(JOB_DIR)
    JOB_DIR.mkdir(parents=True, exist_ok=True)

    kernel_ref = f"{username}/{KERNEL_SLUG}"
    metadata = {
        "id": kernel_ref,
        "title": "Kavana Remote Job",
        "code_file": "run_job.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (JOB_DIR / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    safe_prompt = json.dumps(prompt)
    safe_char = json.dumps(character)
    safe_ts = str(int(time.time()))

    if mode == "image":
        code = f"""import os, subprocess, torch
from PIL import Image

PROMPT = {safe_prompt}
CHAR = {safe_char}
OUT_FILE = "/kaggle/working/kavana_{safe_ts}.webp"

subprocess.run("pip install -q diffusers accelerate safetensors", shell=True, check=True)
repo = "/kaggle/working/AI-Engine"
if not os.path.exists(repo):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Vijay-38/AI-Engine.git", repo], check=True)

from diffusers import StableDiffusionXLPipeline
pipe = StableDiffusionXLPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    torch_dtype=torch.float16,
    variant="fp16",
    use_safetensors=True,
).to("cuda")

ref_path = f"{{repo}}/kavana_studio/image_studio/refs/{{CHAR}}_hero.png"
ip_scale = 0.0
if CHAR in ("aanya", "rohan", "ranbir") and os.path.exists(ref_path):
    try:
        pipe.load_ip_adapter("h94/IP-Adapter", subfolder="sdxl_models", weight_name="ip-adapter_sdxl.bin")
        ip_scale = 0.55
        pipe.set_ip_adapter_scale(ip_scale)
    except Exception as ex:
        print("IP-Adapter skipped:", ex)

full_prompt = f"Pixar 3D animated Indian college story, {{PROMPT}}, expressive eyes, soft cinematic bokeh, high detail"
neg = "blurry, ugly, distorted face, extra limbs, watermark, text, photorealistic, photo"
kwargs = dict(prompt=full_prompt, negative_prompt=neg, num_inference_steps=28, guidance_scale=6.5, width=768, height=1344)
if ip_scale > 0:
    kwargs["ip_adapter_image"] = Image.open(ref_path).convert("RGB")

img = pipe(**kwargs).images[0].resize((720, 1280))
img.save(OUT_FILE, "WEBP", quality=92)
print("[DONE]", OUT_FILE, os.path.getsize(OUT_FILE))
"""
    else:
        code = f"""import os, gc, subprocess, torch
from PIL import Image

PROMPT = {safe_prompt}
CHAR = {safe_char}
OUT_FILE = "/kaggle/working/kavana_{safe_ts}.mp4"

subprocess.run('pip install -q --upgrade "diffusers>=0.32.0" transformers accelerate sentencepiece imageio imageio-ffmpeg "protobuf>=5.29.1"', shell=True, check=True)
repo = "/kaggle/working/AI-Engine"
if not os.path.exists(repo):
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Vijay-38/AI-Engine.git", repo], check=True)

src_img = f"{{repo}}/kavana_studio/player/library/{{CHAR}}/neutral.webp"
if not os.path.exists(src_img):
    src_img = f"{{repo}}/kavana_studio/player/library/aanya/neutral.webp"

from diffusers import LTXImageToVideoPipeline
from diffusers.utils import export_to_video

neg = "blurry, melting face, distorted face, extra limbs, extra hands, flicker, static, watermark, text, ugly"
enc = LTXImageToVideoPipeline.from_pretrained("Lightricks/LTX-Video", transformer=None, vae=None, dtype=torch.float16, low_cpu_mem_usage=True).to("cuda:0")
with torch.no_grad():
    pe, pm, ne, nm = enc.encode_prompt(prompt=PROMPT, negative_prompt=neg, device="cuda:0")
    pe, pm, ne, nm = pe.clone(), pm.clone(), ne.clone(), nm.clone()
del enc; gc.collect(); torch.cuda.empty_cache()

pipe = LTXImageToVideoPipeline.from_pretrained("Lightricks/LTX-Video", text_encoder=None, tokenizer=None, dtype=torch.float16, low_cpu_mem_usage=True).to("cuda:0")
pipe.vae.enable_tiling()
pipe.vae.enable_slicing()
img = Image.open(src_img).convert("RGB").resize((480, 704))
frames = pipe(
    image=img, prompt_embeds=pe, prompt_attention_mask=pm,
    negative_prompt_embeds=ne, negative_prompt_attention_mask=nm,
    width=480, height=704, num_frames=97, num_inference_steps=18, guidance_scale=2.2,
).frames[0]
export_to_video(frames, OUT_FILE, fps=24)
print("[DONE]", OUT_FILE, os.path.getsize(OUT_FILE))
"""

    notebook = {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in code.splitlines()],
            }
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    (JOB_DIR / "run_job.ipynb").write_text(json.dumps(notebook, indent=2), encoding="utf-8")
    return kernel_ref


def _run_kaggle_job_bg(username: str, prompt: str, character: str, mode: str) -> None:
    try:
        with LOCK:
            STATE.update(status="pushing", message="Building notebook & pushing to Kaggle GPU...", error="")
        kernel_ref = _build_kernel_files(username, prompt, character, mode)
        with LOCK:
            STATE["kernel_ref"] = kernel_ref

        push = _run_cmd(["kaggle", "kernels", "push", "-p", str(JOB_DIR)], timeout=120)
        if push.returncode != 0:
            raise RuntimeError((push.stderr or push.stdout or "kaggle kernels push failed").strip())

        with LOCK:
            STATE.update(status="running", message=f"Queued/running on Kaggle GPU ({kernel_ref})...")

        # Poll Kaggle status every 15s (up to 25 minutes)
        deadline = time.time() + 25 * 60
        while time.time() < deadline:
            time.sleep(15)
            st = _run_cmd(["kaggle", "kernels", "status", kernel_ref], timeout=60)
            out = ((st.stdout or "") + " " + (st.stderr or "")).lower()
            if "complete" in out:
                break
            if "error" in out or "cancel" in out:
                raise RuntimeError(f"Kaggle job ended with status: {out.strip()}")
            with LOCK:
                elapsed = int(time.time() - (STATE["started_at"] or time.time()))
                STATE["message"] = f"Running on Kaggle GPU... ({elapsed}s elapsed)"
        else:
            raise RuntimeError("Timed out waiting for Kaggle job (25 min).")

        with LOCK:
            STATE.update(status="downloading", message="Job complete! Downloading output from Kaggle...")

        before = {p.name for p in DOWNLOAD_DIR.iterdir() if p.is_file()}
        dl = _run_cmd(["kaggle", "kernels", "output", kernel_ref, "-p", str(DOWNLOAD_DIR)], timeout=180)
        if dl.returncode != 0:
            raise RuntimeError((dl.stderr or dl.stdout or "kaggle kernels output failed").strip())

        after = sorted(
            [p.name for p in DOWNLOAD_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".webp", ".jpg", ".mp4"}],
            key=lambda n: (DOWNLOAD_DIR / n).stat().st_mtime,
            reverse=True,
        )
        new_files = [n for n in after if n not in before]
        with LOCK:
            STATE.update(
                status="complete",
                message=f"Done! Downloaded {len(new_files)} new file(s)." if new_files else "Done! Check downloads folder.",
                last_files=new_files,
            )
    except Exception as exc:
        with LOCK:
            STATE.update(status="error", message="Failed", error=str(exc))


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/check_kaggle")
def check_kaggle():
    username = _kaggle_username()
    cli_ok = shutil.which("kaggle") is not None
    return jsonify({"cli_installed": cli_ok, "username": username, "ready": bool(cli_ok and username)})


@app.post("/api/generate")
def generate():
    with LOCK:
        if STATE["status"] in ("pushing", "running", "downloading"):
            return jsonify({"ok": False, "error": "A Kaggle job is already running."}), 409

    username = _kaggle_username()
    if not username or shutil.which("kaggle") is None:
        return jsonify({
            "ok": False,
            "error": "Kaggle CLI or ~/.kaggle/kaggle.json not configured. See README.md.",
        }), 400

    body = request.get_json(force=True, silent=True) or {}
    prompt = (body.get("prompt") or "").strip()
    character = (body.get("character") or "aanya").strip().lower()
    mode = (body.get("mode") or "image").strip().lower()

    if not prompt:
        return jsonify({"ok": False, "error": "Please enter a prompt."}), 400
    if character not in ("aanya", "rohan", "ranbir", "scene"):
        character = "aanya"
    if mode not in ("image", "video"):
        mode = "image"

    with LOCK:
        STATE.update(
            status="pushing",
            message="Starting Kaggle job...",
            prompt=prompt,
            character=character,
            mode=mode,
            started_at=time.time(),
            last_files=[],
            error="",
        )

    t = threading.Thread(target=_run_kaggle_job_bg, args=(username, prompt, character, mode), daemon=True)
    t.start()
    return jsonify({"ok": True, "state": STATE})


@app.get("/api/status")
def status():
    with LOCK:
        return jsonify(STATE)


@app.get("/api/gallery")
def gallery():
    files = sorted(
        [p for p in DOWNLOAD_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".webp", ".jpg", ".mp4"}],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return jsonify([
        {
            "name": p.name,
            "url": f"/downloads/{p.name}",
            "type": "video" if p.suffix.lower() == ".mp4" else "image",
            "kb": round(p.stat().st_size / 1024, 1),
        }
        for p in files
    ])


@app.get("/downloads/<path:filename>")
def downloads(filename: str):
    safe = re.sub(r"[^a-zA-Z0-9._-]", "", filename)
    return send_from_directory(DOWNLOAD_DIR, safe)


if __name__ == "__main__":
    print("Kavana Kaggle Flask Server running at http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
