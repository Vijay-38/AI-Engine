"""
Kaggle Co-Activation Clustering & Core Particle Predictor Trainer (`particle_core_14b.pt`)
==========================================================================================
Uses multi-language HF datasets (`databricks/databricks-dolly-15k` +
`m-a-p/CodeFeedback-Filtered-Instruction` across normal + Python/JS/C++/Java/SQL/Go):
  1. Streams real (prompt + reference answer) sequences through untouched 48L Qwen2.5-14B
     with hooks on each layer's FFN input (`x_norm`) and `mlp.down_proj` input (`act`).
  2. Samples diverse tokens per layer -> computes co-activation permutation `perm[l]`
     (`cluster_neurons_coactivation`) so co-firing neurons move into contiguous clusters.
  3. Trains each layer's L3-resident `LayerParticleRouter` (`5120 -> 64 -> n_clusters`)
     with MSE + ranking loss against true clustered FFN energies, and reports Recall@30%.
  4. Saves `models/particle_core_14b.pt` (`~35 MB` FP16).

Usage on Kaggle:
    !python kaggle_train_particles.py --samples-per-layer 4096 --cluster-size 64 --rank 64 --epochs 25
"""

import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

if os.path.isdir("/kaggle/temp") and "HF_HOME" not in os.environ:
    os.environ["HF_HOME"] = "/kaggle/temp/hf_cache"

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.particle_core import PARTICLE_CORE_PATH, ParticleCore14B, cluster_neurons_coactivation
from kaggle_train_eagle import load_hf_14b_gpu
from kaggle_train_early_exit import LANG_RULES, _detect_lang


def collect_multilang_qa(
    langs: Sequence[str],
    per_lang: int = 400,
    normal_count: int = 400,
) -> List[Tuple[str, str]]:
    """Collects balanced (prompt, reference_answer) pairs from Hugging Face."""
    from datasets import load_dataset

    pairs: List[Tuple[str, str]] = []
    print(f"[Dataset] Loading {normal_count} normal QA pairs from databricks/databricks-dolly-15k ...", flush=True)
    ds_norm = load_dataset("databricks/databricks-dolly-15k", split="train", streaming=True)
    for row in ds_norm:
        q = (row.get("instruction") or "").strip()
        ctx = (row.get("context") or "").strip()
        a = (row.get("response") or "").strip()
        if len(q) >= 12 and len(a) >= 20:
            full_q = f"{q}\n\nContext:\n{ctx[:400]}" if ctx else q
            pairs.append((full_q[:700], a[:800]))
            if len(pairs) >= normal_count:
                break

    need = {lg: int(per_lang) for lg in langs}
    got: Dict[str, List[Tuple[str, str]]] = {lg: [] for lg in langs}
    print(f"[Dataset] Streaming {per_lang}/lang for {list(langs)} from m-a-p/CodeFeedback-Filtered-Instruction ...", flush=True)
    ds_code = load_dataset("m-a-p/CodeFeedback-Filtered-Instruction", split="train", streaming=True)
    scanned = 0
    for row in ds_code:
        scanned += 1
        q = (row.get("query") or "").strip()
        a = (row.get("answer") or "").strip()
        if len(q) < 12 or len(a) < 20:
            continue
        lg = _detect_lang(q, a, langs)
        if lg is not None and len(got[lg]) < need[lg]:
            got[lg].append((q[:700], a[:800]))
        if all(len(got[k]) >= need[k] for k in langs) or scanned >= 180000:
            break

    for lg in langs:
        pairs.extend(got[lg])
    rng = random.Random(42)
    rng.shuffle(pairs)
    counts = {lg: len(got[lg]) for lg in langs}
    print(f"[Dataset] Collected {len(pairs)} QA pairs: normal={min(normal_count, len(pairs))} | code={counts}", flush=True)
    return pairs


def extract_layer_ffn_samples(
    model_id: str,
    qa_pairs: List[Tuple[str, str]],
    work_dir: str,
    samples_per_layer: int = 4096,
    batch_size: int = 4,
    max_seq_len: int = 256,
) -> Tuple[int, int, int]:
    """
    Runs teacher-forced forward passes over QA sequences and saves up to
    `samples_per_layer` paired (x_norm, down_proj_in) tensors per layer onto disk.
    """
    os.makedirs(work_dir, exist_ok=True)
    model, tokenizer, _ = load_hf_14b_gpu(model_id, device_map="auto")
    try:
        dev = model.get_input_embeddings().weight.device
    except Exception:
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if dev.type == "meta":
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    n_layers = int(getattr(model.config, "num_hidden_layers", 48))
    d_model = int(getattr(model.config, "hidden_size", 5120))
    d_ffn = int(getattr(model.config, "intermediate_size", 13824))

    tokens_per_seq = 12
    needed_batches = max(1, math.ceil(samples_per_layer / (batch_size * tokens_per_seq)))
    qa_use = qa_pairs[: needed_batches * batch_size]

    layer_xn: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    layer_act: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    pick_indices: Optional[torch.Tensor] = None
    pick_by_dev: Dict[torch.device, torch.Tensor] = {}

    hooks = []

    def _get_idx(t: torch.Tensor) -> torch.Tensor:
        idx_d = pick_by_dev.get(t.device)
        if idx_d is None:
            idx_d = pick_indices.to(t.device)
            pick_by_dev[t.device] = idx_d
        return idx_d

    def _make_mlp_pre_hook(l_idx: int):
        def _fn(_mod, inputs):
            if pick_indices is None or not inputs:
                return
            x = inputs[0]  # (B, T, d_model)
            flat = x.reshape(-1, x.size(-1))[_get_idx(x)].detach().half().cpu()
            layer_xn[l_idx].append(flat)
        return _fn

    def _make_down_pre_hook(l_idx: int):
        def _fn(_mod, inputs):
            if pick_indices is None or not inputs:
                return
            a = inputs[0]  # (B, T, d_ffn) = silu(gate) * up
            flat = a.reshape(-1, a.size(-1))[_get_idx(a)].detach().half().cpu()
            layer_act[l_idx].append(flat)
        return _fn

    for l_idx in range(n_layers):
        layer_mod = model.model.layers[l_idx]
        hooks.append(layer_mod.mlp.register_forward_pre_hook(_make_mlp_pre_hook(l_idx)))
        hooks.append(layer_mod.mlp.down_proj.register_forward_pre_hook(_make_down_pre_hook(l_idx)))

    tokenizer.padding_side = "left"
    rng = random.Random(123)
    t0 = time.perf_counter()
    collected = 0
    try:
        for b_start in range(0, len(qa_use), batch_size):
            batch = qa_use[b_start : b_start + batch_size]
            texts = [
                f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>"
                for q, a in batch
            ]
            enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_seq_len).to(dev)
            mask = enc["attention_mask"].reshape(-1)
            valid_pos = torch.nonzero(mask > 0, as_tuple=False).squeeze(-1).tolist()
            if len(valid_pos) < 8:
                continue
            k_pick = min(len(valid_pos), batch_size * tokens_per_seq)
            chosen = rng.sample(valid_pos, k_pick)
            pick_indices = torch.tensor(chosen, dtype=torch.long)
            pick_by_dev.clear()

            with torch.inference_mode():
                base_model = getattr(model, "model", model)
                _ = base_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)

            collected += k_pick
            if collected >= samples_per_layer:
                break
            if (b_start // batch_size + 1) % 25 == 0:
                print(f"[Extract] {collected}/{samples_per_layer} token states ({time.perf_counter() - t0:.1f}s)", flush=True)
    finally:
        for h in hooks:
            h.remove()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for l_idx in range(n_layers):
        xn_cat = torch.cat(layer_xn[l_idx], dim=0)[:samples_per_layer]
        act_cat = torch.cat(layer_act[l_idx], dim=0)[:samples_per_layer]
        lp = os.path.join(work_dir, f"layer_{l_idx:02d}.pt")
        torch.save({"x_norm": xn_cat, "act": act_cat}, lp)
        layer_xn[l_idx].clear()
        layer_act[l_idx].clear()

    print(f"[Extract] Saved {n_layers} layer FFN datasets ({collected} samples) -> {work_dir}", flush=True)
    return n_layers, d_model, d_ffn


def train_particle_core(
    work_dir: str,
    num_layers: int = 48,
    d_model: int = 5120,
    d_ffn: int = 13824,
    rank: int = 64,
    cluster_size: int = 64,
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 1e-3,
    save_path: str = PARTICLE_CORE_PATH,
) -> str:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    core = ParticleCore14B(
        num_layers=num_layers,
        d_model=d_model,
        d_ffn=d_ffn,
        rank=rank,
        cluster_size=cluster_size,
        clustered=True,
    )
    n_clusters = core.n_clusters
    recalls_30: List[float] = []

    for l_idx in range(num_layers):
        lp = os.path.join(work_dir, f"layer_{l_idx:02d}.pt")
        try:
            d = torch.load(lp, map_location="cpu", weights_only=True)
        except TypeError:
            d = torch.load(lp, map_location="cpu")

        xn = d["x_norm"].float()
        act = d["act"].float()

        # 1. Co-activation clustering: reorder neurons into contiguous co-firing blocks
        perm, _ = cluster_neurons_coactivation(act, cluster_size=cluster_size, num_iters=8)
        core.set_layer_perm(l_idx, perm)

        # Apply permutation and compute ground-truth L2 cluster energy per token
        act_perm = act[:, perm.long()]
        cluster_e = torch.sqrt(act_perm.view(act_perm.size(0), n_clusters, cluster_size).pow(2).sum(dim=-1) + 1e-12)

        N = xn.size(0)
        val_n = max(128, N // 10)
        g = torch.Generator().manual_seed(42 + l_idx)
        idx = torch.randperm(N, generator=g)
        val_i, tr_i = idx[:val_n], idx[val_n:]

        router = core.routers[l_idx].to(dev)
        opt = torch.optim.AdamW(router.parameters(), lr=lr, weight_decay=1e-4)

        for _ep in range(epochs):
            router.train()
            ep_perm = tr_i[torch.randperm(tr_i.numel())]
            for s in range(0, ep_perm.numel(), batch_size):
                b = ep_perm[s : s + batch_size]
                xb = xn[b].to(dev)
                yb = cluster_e[b].to(dev)
                pred = router(xb)
                mse = F.smooth_l1_loss(pred, yb)
                # Normalize distribution alignment so relative cluster ordering stays sharp
                p_dist = F.softmax(pred, dim=-1)
                y_dist = F.softmax(yb / (yb.mean(dim=-1, keepdim=True) + 1e-6), dim=-1)
                kl = F.kl_div((p_dist + 1e-8).log(), y_dist, reduction="batchmean")
                loss = mse + 0.5 * kl
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

        router.eval()
        with torch.no_grad():
            vp = router(xn[val_i].to(dev)).cpu()
            vy = cluster_e[val_i]
            k30 = max(1, int(round(0.30 * n_clusters)))
            top_pred = torch.topk(vp, k30, dim=-1).indices
            captured_e = vy.gather(dim=-1, index=top_pred).pow(2).sum(dim=-1)
            total_e = vy.pow(2).sum(dim=-1) + 1e-9
            rec30 = float((captured_e / total_e).mean().item()) * 100.0
            recalls_30.append(rec30)

        core.routers[l_idx] = router.cpu()
        if (l_idx + 1) % 8 == 0 or l_idx == num_layers - 1:
            print(f"[Train Layer {l_idx + 1:02d}/{num_layers}] Energy Recall@30%={rec30:.1f}%", flush=True)

    mean_rec = sum(recalls_30) / max(1, len(recalls_30))
    core.save_checkpoint(save_path, meta={
        "mean_energy_recall_at_30pct": round(mean_rec, 2),
        "rank": rank,
        "cluster_size": cluster_size,
        "n_clusters": n_clusters,
        "clustered": True,
    })
    if os.path.isdir("/kaggle/working"):
        shutil.copy2(save_path, "/kaggle/working/particle_core_14b.pt")
    print(f"[Done] Saved ParticleCore14B ({mean_rec:.1f}% avg energy recall at 30% FFN) -> {save_path}", flush=True)
    return save_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Kaggle 3D Particle Core Trainer")
    parser.add_argument("--teacher-model", type=str, default="Qwen/Qwen2.5-Coder-14B-Instruct")
    parser.add_argument("--langs", type=str, default="python,javascript,cpp,java,sql,go")
    parser.add_argument("--per-lang", type=int, default=400)
    parser.add_argument("--normal-count", type=int, default=400)
    parser.add_argument("--samples-per-layer", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--cluster-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--work-dir", type=str, default=None)
    parser.add_argument("--save-path", type=str, default=PARTICLE_CORE_PATH)
    parser.add_argument("--skip-extract", action="store_true")
    args = parser.parse_args()

    base_tmp = "/kaggle/temp" if os.path.isdir("/kaggle/temp") else "/tmp"
    work_dir = os.path.abspath(args.work_dir or os.path.join(base_tmp, "particle_ffn_samples"))
    langs = [x.strip().lower() for x in args.langs.split(",") if x.strip()]

    n_layers, d_model, d_ffn = 48, 5120, 13824
    if not args.skip_extract:
        qa = collect_multilang_qa(langs, per_lang=args.per_lang, normal_count=args.normal_count)
        n_layers, d_model, d_ffn = extract_layer_ffn_samples(
            args.teacher_model,
            qa,
            work_dir=work_dir,
            samples_per_layer=args.samples_per_layer,
            batch_size=args.batch_size,
        )

    train_particle_core(
        work_dir=work_dir,
        num_layers=n_layers,
        d_model=d_model,
        d_ffn=d_ffn,
        rank=args.rank,
        cluster_size=args.cluster_size,
        epochs=args.epochs,
        save_path=args.save_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
