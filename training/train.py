"""Shared training loop for every model: video-level BCE, validation-based checkpointing.

Example:
  python -m training.train --model m2 --k 8 --split_csv split.csv --features_dir dinov2_features \
      --ann_dir frame_annotations --out runs/m2_k8_seed0

Writes to --out:
  best.pt                 weights of the epoch with the best validation video AUROC
  history.json            per-epoch train loss and validation metrics
  predictions_val.pt      interface-3 records for val, from the best checkpoint
  predictions_test.pt     same for test (only with --eval_test)
  config.json             the arguments, for reproducing the run
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from data.augment import Compose, LengthMatchedWindow, build_train_transform
from evaluation.evaluation import evaluate
from interfaces import run_model
from data.loader import VideoFeatureDataset, stratified_subset
from models.registry import MODELS, build_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():          # also true for ROCm builds on the AMD server
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_loader(dataset, shuffle, num_workers=0):
    # batch_size=None: one video per item, no collation, since every video has its own T
    return DataLoader(dataset, batch_size=None, shuffle=shuffle, num_workers=num_workers)


@torch.no_grad()
def predict(model, dataset, device, num_workers=0):
    """Run the model on every video; returns interface-3 records (all on the CPU)."""
    model.eval()
    records = []
    for sample in make_loader(dataset, shuffle=False, num_workers=num_workers):
        start = time.perf_counter()
        out = run_model(model, sample, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        records.append({
            "video_id": sample["video_id"],
            "label": float(sample["label"]),
            "video_prob": float(out["video_prob"]),
            "frame_scores": out["frame_scores"].detach().float().cpu(),
            "selected_patches": out["selected_patches"].detach().cpu(),
            "frame_labels": sample["frame_labels"],
            "patch_mask": sample["patch_mask"],
            "boxes": sample["boxes"],
            "n_frames": int(sample["cls"].shape[0]),
            "seconds": seconds,
        })
    return records


def train_one_epoch(model, loader, optimizer, scheduler, device, accum, pos_weight, clip):
    model.train()
    total, n = 0.0, 0
    optimizer.zero_grad()
    for step, sample in enumerate(loader, start=1):
        out = run_model(model, sample, device)
        loss = model.compute_loss(out, sample["label"].to(device), pos_weight=pos_weight)
        (loss / accum).backward()
        total += float(loss)
        n += 1
        if step % accum == 0 or step == len(loader):
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
    return total / max(1, n)


def model_kwargs_from_args(args):
    kwargs = {}
    if args.model in ("m2", "random_k", "norm_k"):
        kwargs["k"] = args.k
        if args.aux_weight is not None:
            kwargs["aux_weight"] = args.aux_weight
        if args.use_cls:
            kwargs["use_cls"] = True
        kwargs["token_mode"] = args.m2_tokens
    if args.model in ("mean", "max", "abmil", "frame_transformer") and args.hidden_dim is not None:
        kwargs["hidden_dim"] = args.hidden_dim
    if args.model == "frame_transformer" and args.mil_weight is not None:
        kwargs["mil_weight"] = args.mil_weight
    return kwargs


def clip_lengths(args):
    """1 fps lengths of the annotated training clips, the target length distribution for --window."""
    ds = VideoFeatureDataset(args.split_csv, args.features_dir, "train", ann_dir=args.ann_dir, load_patches=False)
    return [ds[i]["cls"].shape[0] for i, row in enumerate(ds.rows) if row["source"] == "LDPolypVideo-labelled"]


def load_checkpoint(path, device="cpu"):
    """Rebuild a trained model from best.pt (for evaluation scripts)."""
    ckpt = torch.load(path, map_location=device)
    kwargs = dict(ckpt["model_kwargs"])
    if ckpt["model_name"] in ("m2", "random_k", "norm_k"):
        kwargs.setdefault("token_mode", "frame")   # checkpoints from before token_mode existed
    model = build_model(ckpt["model_name"], **kwargs)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--split_csv", required=True)
    p.add_argument("--features_dir", required=True)
    p.add_argument("--ann_dir", default=None, help="needed for val/test videos with box labels")
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--aux_weight", type=float, default=None, help="M2 scorer loss weight (default 0.5)")
    p.add_argument("--use_cls", action="store_true", help="M2: also feed each frame's CLS token")
    p.add_argument("--m2_tokens", choices=["patch", "frame"], default="patch",
                   help="M2: attend over all T*k kept patches (patch) or one pooled token per frame (frame)")
    p.add_argument("--hidden_dim", type=int, default=None, help="M1 models: hidden width (default: model's own)")
    p.add_argument("--mil_weight", type=float, default=None,
                   help="frame_transformer: weight of the MIL loss on the top frame score (default 0.5)")
    p.add_argument("--train_fraction", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--accum", type=int, default=8, help="videos per optimizer step")
    p.add_argument("--clip", type=float, default=1.0, help="gradient norm clip, 0 = off")
    p.add_argument("--patience", type=int, default=10, help="stop after this many epochs without val gain")
    p.add_argument("--eval_every", type=int, default=1,
                   help="validate every N epochs (and at the last one); for models with slow evaluation")
    p.add_argument("--no_pos_weight", action="store_true", help="do not reweight BCE for class imbalance")
    p.add_argument("--crop_min_frac", type=float, default=0.7, help="1.0 turns temporal crop off")
    p.add_argument("--max_frames", type=int, default=None, help="cap on training frames per video")
    p.add_argument("--frame_dropout", type=float, default=0.1, help="0 turns frame dropout off")
    p.add_argument("--window", type=int, default=0,
                   help="length-matched windows of at most this many frames (0 = whole videos); "
                        "use with a split CSV whose stride column brings every video to 1 fps")
    p.add_argument("--select", choices=["val_auroc", "last"], default="val_auroc",
                   help="checkpoint to keep: best val AUROC (with early stopping) or the last epoch "
                        "(no early stopping; use when val AUROC saturates early)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--eval_test", action="store_true", help="also save test predictions at the end")
    p.add_argument("--eval_splits", nargs="*", default=[],
                   help="other split names to save predictions for at the end (e.g. loc)")
    args = p.parse_args(argv)

    set_seed(args.seed)
    device = pick_device(args.device)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    model_kwargs = model_kwargs_from_args(args)
    model = build_model(args.model, **model_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{args.model} {model_kwargs}: {n_params / 1e6:.2f}M parameters on {device}")

    def dataset(split, transform=None, random_phase=False, max_frames=None):
        return VideoFeatureDataset(args.split_csv, args.features_dir, split, ann_dir=args.ann_dir,
                                   load_patches=model.uses_patches, transform=transform,
                                   random_phase=random_phase, max_frames=max_frames)

    # with no fractional crop, the max_frames window is cut in the loader (same result, less I/O)
    cap_in_loader = args.max_frames if (args.crop_min_frac >= 1.0 and args.window == 0) else None
    augment = build_train_transform(args.crop_min_frac, None if cap_in_loader else args.max_frames,
                                    args.frame_dropout)
    eval_transform = None
    if args.window > 0:
        lengths = clip_lengths(args)
        augment = Compose([LengthMatchedWindow(lengths, args.window, train=True), augment])
        eval_transform = LengthMatchedWindow(lengths, args.window, train=False)
        print(f"length-matched windows: <= {args.window} frames, {len(lengths)} training clips")
    train_full = dataset("train", augment, random_phase=True, max_frames=cap_in_loader)
    train_idx = stratified_subset(train_full, args.train_fraction, seed=args.seed)
    train_set = Subset(train_full, train_idx)
    val_set = dataset("val", eval_transform)
    train_labels = [train_full.labels()[i] for i in train_idx]
    n_pos = sum(train_labels)
    print(f"train {len(train_set)} videos ({int(n_pos)} positive), val {len(val_set)}")

    pos_weight = None
    if not args.no_pos_weight and 0 < n_pos < len(train_labels):
        pos_weight = torch.tensor([(len(train_labels) - n_pos) / n_pos], device=device)

    train_loader = make_loader(train_set, shuffle=True, num_workers=args.num_workers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * math.ceil(len(train_set) / args.accum)
    warmup = max(1, steps // 20)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))

    best, best_epoch, history = (-float("inf"),) * 2, -1, []
    ckpt_path = os.path.join(args.out, "best.pt")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, device,
                                     args.accum, pos_weight, args.clip)
        if epoch % args.eval_every and epoch != args.epochs:
            history.append({"epoch": epoch, "train_loss": train_loss})
            print(f"epoch {epoch:3d}  loss {train_loss:.4f}  (no validation)  {time.time() - t0:.0f}s")
            continue
        metrics = evaluate(predict(model, val_set, device, args.num_workers))
        # best val AUROC; balanced accuracy breaks ties (AUROC saturates quickly on small val sets)
        score = tuple(-float("inf") if math.isnan(v) else v
                      for v in (metrics["video_auroc"], metrics["video_balanced_acc"]))
        improved = score > best or args.select == "last"
        if improved:
            best, best_epoch = score, epoch
            torch.save({"model_name": args.model, "model_kwargs": model_kwargs,
                        "state_dict": model.state_dict(), "epoch": epoch, "val_metrics": metrics,
                        "args": vars(args)}, ckpt_path)
        history.append({"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in metrics.items()}})
        with open(os.path.join(args.out, "history.json"), "w") as f:
            json.dump(history, f, indent=2)
        print(f"epoch {epoch:3d}  loss {train_loss:.4f}  val AUROC {metrics['video_auroc']:.4f}  "
              f"bal-acc {metrics['video_balanced_acc']:.4f}  {time.time() - t0:.0f}s{'  *' if improved else ''}")
        if args.select == "val_auroc" and epoch - best_epoch >= args.patience:
            print(f"no val improvement for {args.patience} epochs, stopping")
            break

    model, _ = load_checkpoint(ckpt_path, device)
    torch.save(predict(model, val_set, device, args.num_workers), os.path.join(args.out, "predictions_val.pt"))
    if args.eval_test:
        test_records = predict(model, dataset("test", eval_transform), device, args.num_workers)
        torch.save(test_records, os.path.join(args.out, "predictions_test.pt"))
    for split in args.eval_splits:
        torch.save(predict(model, dataset(split, eval_transform), device, args.num_workers),
                   os.path.join(args.out, f"predictions_{split}.pt"))
    print(f"best epoch {best_epoch}, val AUROC {best[0]:.4f}; saved to {args.out}")
    return best[0]


if __name__ == "__main__":
    main()
