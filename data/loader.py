"""Dataset of cached DINOv2 features, one video per item. Output format: see interfaces.py (1).

Inputs on disk:
  split_csv     columns: video, source, label, split, frame_labels
                frame_labels is "boxes" (val/test videos with box annotations),
                "all-negative" (polyp-free videos, every frame is 0) or "none" (presence label only)
                optional column stride: keep every stride-th frame (e.g. 25 brings a 25 fps clip
                to the 1 fps of the other videos); missing or empty = 1
  features_dir  one {video with "/" -> "_"}.pt per video: {"cls", "patch", "label"}
                (made by extract_features_for_all_videos.py, or downloaded from Hugging Face)
  ann_dir       one {video with "/" -> "_"}.pt per "boxes" video: {"frame_labels", "boxes", "patch_mask"}
                (made once by build_frame_annotations.py; only needed for val/test)
"""
import csv
import os
import random

import torch
from torch.utils.data import Dataset

from interfaces import GRID, IMG_PX, N_PATCHES, PATCH_PX


def video_file_name(video):
    # "Test/101" would otherwise be read as a folder
    return video.replace("/", "_") + ".pt"


def _load(path):
    # mmap avoids reading all patch tokens into RAM when only part of the file is used
    try:
        return torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    except (TypeError, RuntimeError):
        return torch.load(path, map_location="cpu")


class VideoFeatureDataset(Dataset):

    def __init__(self, split_csv, features_dir, split_name, ann_dir=None,
                 load_patches=True, transform=None, random_phase=False, max_frames=None):
        with open(split_csv, mode="r", newline="", encoding="utf-8") as file:
            self.rows = [row for row in csv.DictReader(file) if row["split"] == split_name]
        if not self.rows:
            raise ValueError(f"no rows with split == {split_name!r} in {split_csv}")
        self.split_name = split_name
        self.features_dir = features_dir
        self.ann_dir = ann_dir
        self.load_patches = load_patches
        self.transform = transform
        # with stride > 1: random first frame while training, the middle one otherwise (reproducible)
        self.random_phase = random_phase
        # random contiguous window of at most max_frames (after the stride), chosen before
        # loading, so long videos are not read in full only to be cropped
        self.max_frames = max_frames

    def __len__(self):
        return len(self.rows)

    def labels(self):
        return [float(row["label"]) for row in self.rows]

    def __getitem__(self, i):
        row = self.rows[i]
        data = _load(os.path.join(self.features_dir, video_file_name(row["video"])))
        T = data["cls"].shape[0]
        stride = int(row.get("stride") or 1)
        phase = random.randrange(stride) if self.random_phase else stride // 2
        idx = torch.arange(min(phase, T - 1), T, stride)
        if self.max_frames is not None and len(idx) > self.max_frames:
            start = random.randint(0, len(idx) - self.max_frames)
            idx = idx[start:start + self.max_frames]
        cls = data["cls"][idx].float()
        patch = data["patch"][idx].float() if self.load_patches else None

        frame_labels = patch_mask = boxes = None
        kind = row.get("frame_labels", "none")
        if kind == "boxes":
            if self.ann_dir is None:
                raise ValueError(f"{row['video']} has box labels but no ann_dir was given")
            ann = torch.load(os.path.join(self.ann_dir, video_file_name(row["video"])), map_location="cpu")
            if len(ann["frame_labels"]) != T:
                raise ValueError(f"{row['video']}: {T} feature frames but {len(ann['frame_labels'])} annotated frames")
            frame_labels, patch_mask = ann["frame_labels"][idx].long(), ann["patch_mask"][idx].bool()
            boxes = [ann["boxes"][i] for i in idx.tolist()]
        elif kind == "all-negative":
            n = len(idx)
            frame_labels = torch.zeros(n, dtype=torch.long)
            patch_mask = torch.zeros(n, N_PATCHES, dtype=torch.bool)
            boxes = [torch.zeros(0, 4) for _ in range(n)]

        sample = {
            "video_id": row["video"],
            "cls": cls,
            "patch": patch,
            "label": torch.tensor(float(row["label"])),
            "source": row.get("source", ""),
            "frame_labels": frame_labels,
            "patch_mask": patch_mask,
            "boxes": boxes,
        }
        if self.transform is not None:
            sample = self.transform(sample)
        return sample


def stratified_subset(dataset, fraction, seed=0):
    """Indices for a class-balanced fraction of the dataset (for the 25/50/100% runs)."""
    if fraction >= 1.0:
        return list(range(len(dataset)))
    rng = random.Random(seed)
    keep = []
    labels = dataset.labels()
    for value in sorted(set(labels)):
        idx = [i for i, y in enumerate(labels) if y == value]
        rng.shuffle(idx)
        keep += idx[:max(1, round(fraction * len(idx)))]
    return sorted(keep)


# ---------------------------------------------------------------- box geometry

def boxes_to_224(boxes, crop_box):
    """Map (x1, y1, x2, y2) boxes in original frame pixels into the 224x224 DINOv2 input.

    crop_box is the (x, y, w, h) black-border crop applied before resizing to 224x224.
    """
    x, y, w, h = crop_box
    b = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4).clone()
    b[:, [0, 2]] = ((b[:, [0, 2]] - x) * IMG_PX / w).clamp(0, IMG_PX)
    b[:, [1, 3]] = ((b[:, [1, 3]] - y) * IMG_PX / h).clamp(0, IMG_PX)
    keep = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])   # drop boxes cropped away entirely
    return b[keep]


def boxes_to_patch_mask(boxes_224):
    """bool [256]: True for every 14x14 patch that overlaps any box (row-major, like DINOv2)."""
    mask = torch.zeros(GRID, GRID, dtype=torch.bool)
    for x1, y1, x2, y2 in boxes_224.tolist():
        c1, r1 = int(x1 // PATCH_PX), int(y1 // PATCH_PX)
        c2 = min(GRID - 1, int(max(x2 - 1e-6, x1) // PATCH_PX))
        r2 = min(GRID - 1, int(max(y2 - 1e-6, y1) // PATCH_PX))
        mask[r1:r2 + 1, c1:c2 + 1] = True
    return mask.flatten()
