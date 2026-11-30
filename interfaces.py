"""The three shared interfaces. Code against these; change them only together.

1. LOADER OUTPUT  (loader.VideoFeatureDataset.__getitem__, one video per item)
   {
     "video_id":     str,                      e.g. "Test/101"
     "cls":          float32 [T, 384]          DINOv2 CLS token per frame
     "patch":        float32 [T, 256, 384]     DINOv2 patch tokens, row-major 16x16 grid
                                               (None when the dataset was built with load_patches=False)
     "label":        float32 scalar            1.0 = video contains a polyp
     "frame_labels": int64 [T] of 0/1 or None  None for presence-only (training) videos
     "patch_mask":   bool [T, 256] or None     True where a patch overlaps a polyp box
     "boxes":        list of T float32 [n_t, 4] or None
                                               (x1, y1, x2, y2) in the 224x224 DINOv2 input frame
   }
   Videos have different T, so the DataLoader uses batch_size=None (one video per step).

2. MODEL OUTPUT  (every model is a VideoModel; call it through run_model)
   model(cls, patch) returns a dict that run_model completes to:
   {
     "video_logit":      scalar   used by the loss
     "video_prob":       scalar   sigmoid(video_logit)
     "frame_scores":     [T]      higher = more likely polyp in that frame (any real number)
     "selected_patches": int64 [T, k]  patch indices 0..255 the model picked, [T, 0] if none
   }
   Models may add extra keys (e.g. "aux_logit", "patch_scores"); nobody else relies on them.

3. EVALUATION INPUT  (evaluation.evaluate(records) -> dict of metric name -> float)
   records is a list with one entry per video, as made by train.predict():
   {
     "video_id", "label" (float), "video_prob" (float), "frame_scores" [T],
     "selected_patches" [T, k], "frame_labels" [T] or None, "patch_mask" [T, 256] or None,
     "boxes" or None, "n_frames" (int), "seconds" (float, forward time for this video)
   }
   All tensors in records are on the CPU.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

CLS_DIM = 384
N_PATCHES = 256
GRID = 16          # 16 x 16 patches
PATCH_PX = 14      # each patch is 14 x 14 pixels of the 224 x 224 input
IMG_PX = 224


class VideoModel(nn.Module):
    """Base class for every model.

    uses_patches: if False, the loader can skip patch tokens (they are large).
    forward(cls, patch=None) must return at least "video_logit" and either
    "frame_scores" or "frame_logits"; run_model fills in the rest.
    """

    uses_patches = False

    def forward(self, cls, patch=None):
        raise NotImplementedError

    def compute_loss(self, out, label, pos_weight=None):
        """Video-level BCE. Models with extra loss terms override this."""
        return F.binary_cross_entropy_with_logits(
            out["video_logit"].reshape(1), label.reshape(1).to(out["video_logit"].dtype),
            pos_weight=pos_weight)


def finalize_output(out, T):
    """Fill in the keys every model must return (interface 2)."""
    out = dict(out)
    if "frame_scores" not in out:
        out["frame_scores"] = out["frame_logits"]
    if "video_prob" not in out:
        out["video_prob"] = torch.sigmoid(out["video_logit"])
    if out.get("selected_patches") is None:
        out["selected_patches"] = torch.zeros(T, 0, dtype=torch.long, device=out["video_logit"].device)
    return out


def run_model(model, sample, device):
    """Move one loader sample to device, run the model, return the full output dict."""
    cls = sample["cls"].to(device)
    patch = sample["patch"].to(device) if (model.uses_patches and sample["patch"] is not None) else None
    if model.uses_patches and patch is None:
        raise ValueError("this model needs patch tokens; build the dataset with load_patches=True")
    return finalize_output(model(cls, patch), cls.shape[0])


def sinusoidal_positions(T, dim, device=None):
    """Standard sine/cosine position encoding, [T, dim]."""
    pos = torch.arange(T, device=device).unsqueeze(1).float()
    speeds = torch.exp(torch.arange(0, dim, 2, device=device).float() * (-math.log(10000.0) / dim))
    pe = torch.zeros(T, dim, device=device)
    pe[:, 0::2] = torch.sin(pos * speeds)
    pe[:, 1::2] = torch.cos(pos * speeds)
    return pe
