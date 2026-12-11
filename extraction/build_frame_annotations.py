"""Run once: turn LDPolypVideo box annotations into per-frame labels for val/test.

For every split row with frame_labels == "boxes", this writes ANN_OUTPUT_ROOT/{video}.pt:
  frame_labels  int64 [T]       1 if the frame has at least one box
  boxes         list of T [n, 4] (x1, y1, x2, y2) in the 224x224 DINOv2 input
  patch_mask    bool [T, 256]    patches that overlap a box
  crop_box      (x, y, w, h)     the black-border crop, recomputed exactly as at feature extraction

Frames are matched to annotation files by file name, in the same sorted order that
extract_folder_frames() used, so frame t here is frame t in the cached features.

Paths default to the old medcvr server layout; override them on any other machine:
  python -m extraction.build_frame_annotations --labelled_root LDPolypVideo_raw \
      --split_csv split.csv --out frame_annotations
where labelled_root holds {Test,TrainValid}/Images/{number}/*.jpg (and Annotations/, unless --ann_root).

ASSUMPTION to check on one video: each annotation .txt is
  line 1: number of boxes n
  next n lines: x1 y1 x2 y2 in original image pixels
"""
import argparse
import csv
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from extraction.extract_features_for_all_videos import DATASET_ROOT, SPLIT_PATH
from extraction.extract_video import crop_box_from_grays
from data.loader import boxes_to_224, boxes_to_patch_mask, video_file_name

ANN_ROOT = os.path.join(DATASET_ROOT, "LDPolypVideo", "ann")   # {set}/Annotations/{number}/*.txt
LABELLED_ROOT = os.path.join(DATASET_ROOT, "LDPolypVideo", "labelled")  # {set}/Images/{number}/*.jpg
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


def build_one(row, labelled_root=LABELLED_ROOT, ann_root=ANN_ROOT):
    set_name, number = row["video"].split("/")
    # same folder and frame order as extract_features_for_all_videos.extract_folder_frames
    image_paths = sorted((Path(labelled_root) / set_name / "Images" / number).glob("*.jpg"))
    if not image_paths:
        raise RuntimeError(f"no frames in {Path(labelled_root) / set_name / 'Images' / number}")
    ann_folder = Path(ann_root) / set_name / "Annotations" / number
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


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--labelled_root", default=LABELLED_ROOT, help="folder with {Test,TrainValid}/Images/")
    p.add_argument("--ann_root", default=None, help="folder with {Test,TrainValid}/Annotations/ "
                   "(default: --labelled_root, or the server's ann folder if --labelled_root is not given)")
    p.add_argument("--split_csv", default=SPLIT_PATH)
    p.add_argument("--out", default=ANN_OUTPUT_ROOT)
    args = p.parse_args(argv)
    ann_root = args.ann_root or (ANN_ROOT if args.labelled_root == LABELLED_ROOT else args.labelled_root)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    with open(args.split_csv, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("frame_labels") == "boxes"]
    for i, row in enumerate(rows, start=1):
        try:
            ann = build_one(row, args.labelled_root, ann_root)
            torch.save(ann, os.path.join(args.out, video_file_name(row["video"])))
            print(f"[{i}/{len(rows)}] {row['video']}: {len(ann['frame_labels'])} frames, "
                  f"{int(ann['frame_labels'].sum())} with polyps")
        except Exception as e:
            print(f"[{i}/{len(rows)}] FAILED {row['video']}: {e}")


if __name__ == "__main__":
    main()
