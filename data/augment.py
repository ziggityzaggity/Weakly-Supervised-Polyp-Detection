"""Training-time augmentation on cached features. Each transform takes and returns a loader sample.

Only the time axis is changed, so every per-frame field (cls, patch, frame_labels,
patch_mask, boxes) is indexed the same way and stays aligned.

Caution: a positive video's polyp may be visible in only a few frames, and a short
temporal crop can cut them all out while the label stays 1. Keep min_frac high
(default 0.7) unless you know where the polyps are.
"""
import random
import zlib

import torch

PER_FRAME_KEYS = ("cls", "patch", "frame_labels", "patch_mask")


def select_frames(sample, idx):
    """Keep only the frames in idx (a sorted LongTensor of frame indices)."""
    out = dict(sample)
    for key in PER_FRAME_KEYS:
        if out.get(key) is not None:
            out[key] = out[key][idx]
    if out.get("boxes") is not None:
        out["boxes"] = [out["boxes"][i] for i in idx.tolist()]
    return out


class TemporalCrop:
    """Keep one random contiguous window of min_frac..1.0 of the video.

    max_frames also caps the window length, which bounds memory on very long videos.
    """

    def __init__(self, min_frac=0.7, max_frames=None, p=1.0):
        self.min_frac, self.max_frames, self.p = min_frac, max_frames, p

    def __call__(self, sample):
        T = sample["cls"].shape[0]
        length = T
        if random.random() < self.p:
            length = random.randint(max(1, int(round(self.min_frac * T))), T)
        if self.max_frames is not None:
            length = min(length, self.max_frames)
        if length == T:
            return sample
        start = random.randint(0, T - length)
        return select_frames(sample, torch.arange(start, start + length))


class FrameDropout:
    """Drop each frame independently with probability p, always keeping at least min_keep."""

    def __init__(self, p=0.1, min_keep=1):
        self.p, self.min_keep = p, min_keep

    def __call__(self, sample):
        T = sample["cls"].shape[0]
        if self.p <= 0 or T <= self.min_keep:
            return sample
        keep = torch.rand(T) >= self.p
        if int(keep.sum()) < self.min_keep:
            keep[torch.randperm(T)[:self.min_keep]] = True
        return select_frames(sample, keep.nonzero(as_tuple=True)[0])


class Compose:
    def __init__(self, transforms):
        self.transforms = [t for t in transforms if t is not None]

    def __call__(self, sample):
        for t in self.transforms:
            sample = t(sample)
        return sample


def build_train_transform(crop_min_frac=0.7, max_frames=None, frame_dropout=0.1):
    """The default training augmentation; pass crop_min_frac=1.0 and frame_dropout=0 to turn it off."""
    crop = TemporalCrop(crop_min_frac, max_frames) if (crop_min_frac < 1.0 or max_frames) else None
    drop = FrameDropout(frame_dropout) if frame_dropout > 0 else None
    return Compose([crop, drop])


class LengthMatchedWindow:
    """Cut every video to a short window so that length says nothing about the label.

    Annotated clips (source == clip_source) keep min(T, max_len) frames. Every other video gets
    a window whose length is drawn from those clips' lengths (`lengths`), so both classes have the
    same length distribution. train=True: random length and start. train=False: a fixed length
    per video (seeded by its id) and a centred start, so evaluation is reproducible.
    """

    def __init__(self, lengths, max_len=8, clip_source="LDPolypVideo-labelled", train=True):
        if not lengths:
            raise ValueError("need the clip lengths to match against")
        self.pool = sorted(min(int(n), max_len) for n in lengths)
        self.max_len, self.clip_source, self.train = max_len, clip_source, train

    def __call__(self, sample):
        T = sample["cls"].shape[0]
        rng = random if self.train else random.Random(zlib.crc32(sample["video_id"].encode()))
        if sample.get("source") == self.clip_source:
            length = min(T, self.max_len)
        else:
            length = min(T, rng.choice(self.pool))
        if length == T:
            return sample
        start = rng.randint(0, T - length) if self.train else (T - length) // 2
        return select_frames(sample, torch.arange(start, start + length))
