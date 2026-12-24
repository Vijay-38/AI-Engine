"""Auto-backup Kavana outputs (datasets, checkpoints, previews) to Hugging Face Hub.

Reads HF_TOKEN from:
  1) --token argument
  2) HF_TOKEN environment variable
  3) Kaggle Secrets ('HF_TOKEN') if running inside a Kaggle notebook

Usage:
    python tiny_diffusion/hf_backup.py \
        --repo-id YOUR_HF_USERNAME/tiny-kavana-diffusion \
        --folder /kaggle/working/tiny_kavana_model_v3 \
        --path-in-repo model_v3
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def resolve_token(cli_token: str | None) -> str:
    if cli_token:
        return cli_token.strip()
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    try:
        from kaggle_secrets import UserSecretsClient
        tok = UserSecretsClient().get_secret("HF_TOKEN").strip()
        if tok:
            return tok
    except Exception:
        pass
    raise RuntimeError(
        "Missing HF_TOKEN. Add it in Kaggle (Add-ons -> Secrets -> HF_TOKEN), "
        "set env HF_TOKEN, or pass --token."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload Kavana artifacts to Hugging Face Hub")
    parser.add_argument("--repo-id", type=str, required=True, help="e.g. Vijay38/tiny-kavana-diffusion")
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--path-in-repo", type=str, default="", help="Optional subfolder inside HF repo")
    parser.add_argument("--repo-type", choices=["model", "dataset"], default="model")
    parser.add_argument("--public", action="store_true", help="Default is PRIVATE backup repo")
    parser.add_argument("--token", type=str, default=None)
    args = parser.parse_args()

    if not args.folder.exists():
        raise FileNotFoundError(f"Folder not found: {args.folder}")

    token = resolve_token(args.token)
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(
        repo_id=args.repo_id,
        repo_type=args.repo_type,
        private=(not args.public),
        exist_ok=True,
    )
    print(f"[HF] Uploading {args.folder} -> {args.repo_id}/{args.path_in_repo or ''} ({'public' if args.public else 'private'})...")
    api.upload_folder(
        folder_path=str(args.folder),
        repo_id=args.repo_id,
        repo_type=args.repo_type,
        path_in_repo=args.path_in_repo or None,
        commit_message=f"Auto-backup {args.folder.name}",
    )
    print(f"[OK] Backup complete! View at https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
