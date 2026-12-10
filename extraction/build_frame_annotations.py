"""Run once on the server: turn LDPolypVideo box annotations into per-frame labels for val/test.

For every split row with frame_labels == "boxes", this writes ANN_OUTPUT_ROOT/{video}.pt:
  frame_labels  int64 [T]       1 if the frame has at least one box
  boxes         list of T [n, 4] (x1, y1, x2, y2) in the 224x224 DINOv2 input
  patch_mask    bool [T, 256]    patches that overlap a box
  crop_box      (x, y, w, h)     the black-border crop, recomputed exactly as at feature extraction

Frames are matched to annotation files by file name, in the same sorted order that
extract_folder_frames() used, so frame t here is frame t in the cached features.

ASSUMPTION to check on one video: each annotation .txt is
  line 1: number of boxes n
  next n lines: x1 y1 x2 y2 in original image pixels
"""
import csv
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from extraction.extract_features_for_all_videos import DATASET_ROOT, SPLIT_PATH, build_path
from extraction.extract_video import crop_box_from_grays
from data.loader import boxes_to_224, boxes_to_patch_mask, video_file_name

ANN_ROOT = os.path.join(DATASET_ROOT, "LDPolypVideo", "ann")   # {set}/Annotations/{number}/*.txt
ANN_OUTPUT_ROOT = "/home/medcvr/frame_annotations"


def read_boxes(txt_path):
    with open(txt_path) as f:
        lines = [line.split() for line in f if line.strip()]
    n = int(lines[0][0]) if lines else 0
    return [[float(v) for v in line[:4]] for line in lines[1:1 + n]]


def crop_box_like_extraction(image_paths, num_samples=10):
    # same sampling as extract_features_for_all_videos.extract_folder_frames
    picks = np.linspace(0, len(image_paths) - 1, num_samples).astype(int)
    grays = [cv2.cvtColor(cv2.imread(str(image_paths[i])), cv2.COLOR_BGR2GRAY) for i in picks]
    return crop_box_from_grays(grays)


def build_one(row):
    image_paths = sorted(Path(build_path(row)).glob("*.jpg"))
    set_name, number = row["video"].split("/")
    ann_folder = Path(ANN_ROOT) / set_name / "Annotations" / number
    crop_box = crop_box_like_extraction(image_paths)

    frame_labels, boxes, masks = [], [], []
    for image_path in image_paths:
        txt = ann_folder / (image_path.stem + ".txt")
        raw = read_boxes(txt) if txt.exists() else []
        b224 = boxes_to_224(raw, crop_box)
        frame_labels.append(1 if len(b224) > 0 else 0)
        boxes.append(b224)
        masks.append(boxes_to_patch_mask(b224))
    return {
        "frame_labels": torch.tensor(frame_labels, dtype=torch.long),
        "boxes": boxes,
        "patch_mask": torch.stack(masks),
        "crop_box": tuple(int(v) for v in crop_box),
    }


def main():
    Path(ANN_OUTPUT_ROOT).mkdir(parents=True, exist_ok=True)
    rows = [r for r in csv.DictReader(open(SPLIT_PATH)) if r.get("frame_labels") == "boxes"]
    for i, row in enumerate(rows, start=1):
        try:
            ann = build_one(row)
            torch.save(ann, os.path.join(ANN_OUTPUT_ROOT, video_file_name(row["video"])))
            print(f"[{i}/{len(rows)}] {row['video']}: {len(ann['frame_labels'])} frames, "
                  f"{int(ann['frame_labels'].sum())} with polyps")
        except Exception as e:
            print(f"[{i}/{len(rows)}] FAILED {row['video']}: {e}")


if __name__ == "__main__":
    main()
