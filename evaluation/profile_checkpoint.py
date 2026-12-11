"""Profile a trained downstream model on cached features (not DINOv2 extraction).

Example: python3 -m evaluation.profile_checkpoint --checkpoint runs/m2_k8/best.pt \
    --split_csv split.csv --features_dir dinov2_features --ann_dir frame_annotations
"""
import argparse
import csv
import statistics
import time
from pathlib import Path

import torch

from interfaces import finalize_output
from data.loader import VideoFeatureDataset
from training.train import load_checkpoint, pick_device


def synchronize(device):
    if device.type == "cuda":  # includes ROCm
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def attention_flops(model, name, n_frames):
    """Estimate QK^T and AV FLOPs, counting multiply-add as two FLOPs.

    The frame transformer and M2 with token_mode="frame" attend over T+1 tokens;
    M2 with token_mode="patch" (default) attends over T*k+1 tokens.
    Excludes projections, softmax, FFN, patch scorer/pool, and DINOv2.
    ABMIL's weighted pooling is not pairwise self-attention.
    """
    if name in ("mean", "max", "abmil"):
        return 0
    if name == "full_attention":
        # non-overlapping windows of clip_len frames, each clip_len * 256 patch tokens + 1 clip token
        L = model.clip_len
        windows = [min(L, n_frames - t0) for t0 in range(0, n_frames, L)]
        layers = [m for m in model.modules() if isinstance(m, torch.nn.TransformerEncoderLayer)]
        return sum(4 * (w * 256 + 1) ** 2 * layer.self_attn.embed_dim for layer in layers for w in windows)
    if name not in ("frame_transformer", "m2", "random_k", "norm_k"):
        raise ValueError(f"Check the attention sequence length for new model {name}")
    per_frame = model.k if getattr(model, "token_mode", "frame") == "patch" else 1
    length = n_frames * per_frame + 1
    layers = [m for m in model.modules() if isinstance(m, torch.nn.TransformerEncoderLayer)]
    return sum(4 * length**2 * layer.self_attn.embed_dim for layer in layers)


@torch.inference_mode()
def profile(model, name, dataset, device, repeats=3):
    model.eval()
    rows = []
    for i, sample in enumerate(dataset):
        # Transfer before timing; this measures the downstream model only.
        cls = sample["cls"].to(device)
        patch = sample["patch"].to(device) if model.uses_patches else None
        T = len(cls)
        if i == 0:
            for _ in range(3):
                finalize_output(model(cls, patch), T)
            synchronize(device)
        times, peaks = [], []
        for _ in range(repeats):
            synchronize(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            out = finalize_output(model(cls, patch), T)
            synchronize(device)
            times.append(time.perf_counter() - start)
            if device.type == "cuda":
                peaks.append(torch.cuda.max_memory_allocated(device) / 1024**2)
            del out
        rows.append({"video_id": sample["video_id"], "n_frames": T,
                     "median_seconds": statistics.median(times),
                     "peak_gpu_allocated_mib": max(peaks) if peaks else None,
                     "pairwise_attention_flops": attention_flops(model, name, T)})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--split_csv", required=True)
    p.add_argument("--features_dir", required=True)
    p.add_argument("--ann_dir", default=None)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--device", default="auto")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("--repeats must be positive")
    device = pick_device(args.device)
    model, ckpt = load_checkpoint(args.checkpoint, device)
    data = VideoFeatureDataset(args.split_csv, args.features_dir, args.split,
                               ann_dir=args.ann_dir, load_patches=model.uses_patches)
    rows = profile(model, ckpt["model_name"], data, device, args.repeats)
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
    for row in rows:
        row.update(model=ckpt["model_name"], split=args.split, device=str(device), hardware=hardware)
    path = args.out or args.checkpoint.parent / f"profile_{args.split}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Mean of per-video median times (s):", statistics.mean(r["median_seconds"] for r in rows))
    print("Mean pairwise attention FLOPs:", statistics.mean(r["pairwise_attention_flops"] for r in rows))
    if device.type == "cuda":
        print("Peak allocated GPU memory (MiB):", max(r["peak_gpu_allocated_mib"] for r in rows))
    else:
        print("CUDA/ROCm GPU memory not measured on this device")
    print("Saved", path)


if __name__ == "__main__":
    main()
