"""
Kaggle GPU Particle Repack & Early-Exit Temperature Calibration Pipeline
========================================================================
Runs end-to-end on Kaggle (T4 / P100 / CPU):
  1. Compiles Linux native AVX2 library (`csrc/libquant_gemv.so`) if needed.
  2. Resolves `models/particle_core_14b.pt` and `models/early_exit_part1_24l.pt`
     (local `models/`, `/kaggle/working/`, `/kaggle/input/**`, or `--hf-repo`).
  3. Builds `model_14b_optimized.myai` from `bartowski/Qwen2.5-Coder-14B-Instruct-GGUF`
     (*Q2_K.gguf) if no prebuilt `.myai` is supplied via `--src`.
  4. Runs GPU-accelerated `repack_particles.py` -> `model_14b_particles.myai` (~5.37 GB).
  5. Runs `calibrate_early_exit.py` on `model_14b_particles.myai` -> calibrated
     `early_exit_part1_24l.pt` (~31.5 MB).
  6. Cleans intermediate GGUF / unclustered `.myai` (with `--cleanup`) to stay well
     inside Kaggle `/kaggle/working` disk quota, and copies outputs to `/kaggle/working/`.
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _resolve_checkpoint(filename: str, default_rel: str, hf_repo: str | None = None) -> str:
    candidates = [
        default_rel,
        os.path.join("/kaggle/working", filename),
        os.path.join("/kaggle/working/AI-Engine/models", filename),
    ]
    candidates.extend(sorted(glob.glob(f"/kaggle/input/**/{filename}", recursive=True)))
    for path in candidates:
        if os.path.isfile(path):
            os.makedirs(os.path.dirname(default_rel), exist_ok=True)
            if os.path.abspath(path) != os.path.abspath(default_rel):
                shutil.copy2(path, default_rel)
            return default_rel

    if hf_repo:
        from huggingface_hub import hf_hub_download

        print(f"[HF] Downloading {filename} from {hf_repo} ...")
        dl_path = hf_hub_download(repo_id=hf_repo, filename=filename, token=os.environ.get("HF_TOKEN"))
        os.makedirs(os.path.dirname(default_rel), exist_ok=True)
        shutil.copy2(dl_path, default_rel)
        return default_rel

    raise FileNotFoundError(
        f"Missing {filename}. Place it at {default_rel}, attach a Kaggle Input Dataset, or pass --hf-repo <user/repo>."
    )


def _download_q2k_gguf(gguf_repo: str, gguf_file: str | None, work_dir: str) -> str:
    from huggingface_hub import HfApi, hf_hub_download

    target_name = gguf_file
    if not target_name:
        api = HfApi(token=os.environ.get("HF_TOKEN"))
        files = api.list_repo_files(repo_id=gguf_repo)
        q2_files = [f for f in files if f.lower().endswith("q2_k.gguf")]
        if not q2_files:
            raise FileNotFoundError(f"No *Q2_K.gguf found in {gguf_repo}: {files}")
        target_name = q2_files[0]

    print(f"[HF] Downloading {target_name} from {gguf_repo} ...")
    return hf_hub_download(
        repo_id=gguf_repo,
        filename=target_name,
        local_dir=work_dir,
        token=os.environ.get("HF_TOKEN"),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Kaggle end-to-end particle repack + calibration")
    parser.add_argument("--src", type=str, default=None, help="Optional existing model_14b_optimized.myai path")
    parser.add_argument("--dst", type=str, default="model_14b_particles.myai", help="Output repacked .myai path")
    parser.add_argument("--gguf-repo", type=str, default="bartowski/Qwen2.5-Coder-14B-Instruct-GGUF")
    parser.add_argument("--gguf-file", type=str, default=None)
    parser.add_argument("--hf-repo", type=str, default=None, help="Optional HF repo holding particle_core_14b.pt & early_exit_part1_24l.pt")
    parser.add_argument("--upload-hf-repo", type=str, default=None, help="Optional HF repo to upload final outputs (uses HF_TOKEN env var)")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads for C++ AVX2 calibration")
    parser.add_argument("--target-prec", type=float, default=0.92)
    parser.add_argument("--cleanup", action="store_true", help="Remove downloaded GGUF and intermediate unclustered .myai after repack")
    args = parser.parse_args()

    t0 = time.perf_counter()
    root_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(root_dir)

    # 1. Compile native C++ kernel
    subprocess.run([sys.executable, "compile.py"], check=True)

    # 2. Resolve checkpoints
    core_path = _resolve_checkpoint("particle_core_14b.pt", os.path.join("models", "particle_core_14b.pt"), args.hf_repo)
    bridge_path = _resolve_checkpoint("early_exit_part1_24l.pt", os.path.join("models", "early_exit_part1_24l.pt"), args.hf_repo)

    # 3. Build unclustered .myai from Q2_K GGUF if --src not provided
    created_src = False
    downloaded_gguf = None
    src_myai = args.src
    if not src_myai or not os.path.isfile(src_myai):
        src_myai = "model_14b_optimized.myai"
        if not os.path.isfile(src_myai):
            from export_unified import build_unified_model

            downloaded_gguf = _download_q2k_gguf(args.gguf_repo, args.gguf_file, root_dir)
            build_unified_model(downloaded_gguf, src_myai, mode="native", vocab_json_path="model_vocabulary.json")
            created_src = True
            if args.cleanup and downloaded_gguf and os.path.isfile(downloaded_gguf):
                os.remove(downloaded_gguf)

    # 4. Repack FFN clusters (uses CUDA GPU automatically when available!)
    from repack_particles import repack_myai_particles

    dst_myai = repack_myai_particles(
        src_path=src_myai,
        dst_path=args.dst,
        core_path=core_path,
        threads=args.threads,
        device="auto",
    )
    if args.cleanup and created_src and os.path.isfile(src_myai) and os.path.abspath(src_myai) != os.path.abspath(dst_myai):
        os.remove(src_myai)

    # 5. Calibrate early-exit temperature directly on repacked .myai
    from calibrate_early_exit import calibrate_bridge

    calib_T = calibrate_bridge(
        myai_path=dst_myai,
        bridge_path=bridge_path,
        threads=args.threads,
        target_precision=args.target_prec,
    )

    # 6. Mirror final artifacts to /kaggle/working if running on Kaggle
    if os.path.isdir("/kaggle/working"):
        out_bridge = "/kaggle/working/early_exit_part1_24l.pt"
        if os.path.abspath(bridge_path) != os.path.abspath(out_bridge):
            shutil.copy2(bridge_path, out_bridge)
        out_myai = os.path.join("/kaggle/working", os.path.basename(dst_myai))
        if os.path.abspath(dst_myai) != os.path.abspath(out_myai):
            shutil.move(dst_myai, out_myai)
            dst_myai = out_myai
        print(f"[Kaggle Outputs] Ready in /kaggle/working: {os.path.basename(dst_myai)}, early_exit_part1_24l.pt")

    if args.upload_hf_repo:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ.get("HF_TOKEN"))
        for fpath in (dst_myai, bridge_path):
            print(f"[HF Upload] Uploading {fpath} -> {args.upload_hf_repo} ...")
            api.upload_file(
                path_or_fileobj=fpath,
                path_in_repo=os.path.basename(fpath),
                repo_id=args.upload_hf_repo,
                repo_type="model",
            )

    print(f"[All Done] calib_T={calib_T:.1f} | Total elapsed: {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
