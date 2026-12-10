"""End-to-end checks on fake features. Run: python tests/test_pipeline.py   (or pytest tests/)

make_fake_dataset() is also handy for testing your own model or metrics without real data.
"""
import csv
import itertools
import os
import random
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.augment import FrameDropout, TemporalCrop, build_train_transform  # noqa: E402
from evaluation.evaluation import auroc, evaluate  # noqa: E402
from interfaces import N_PATCHES, run_model  # noqa: E402
from data.loader import VideoFeatureDataset, boxes_to_224, boxes_to_patch_mask, video_file_name  # noqa: E402
from models.registry import MODELS, build_model  # noqa: E402

SIGNAL = torch.randn(384)
SIGNAL = 3.0 * SIGNAL / SIGNAL.norm() * (384 ** 0.5) / 4


def make_fake_dataset(root, n_per_split=(24, 12, 12), seed=0):
    """Fake split.csv, features and annotations. Positive videos get SIGNAL added to a
    3x3 block of patches in a run of frames; val/test videos get matching box labels."""
    g = torch.Generator().manual_seed(seed)
    rng = random.Random(seed)
    feat_dir, ann_dir = os.path.join(root, "features"), os.path.join(root, "ann")
    os.makedirs(feat_dir), os.makedirs(ann_dir)
    rows = []
    for split, n in zip(("train", "val", "test"), n_per_split):
        for i in range(n):
            label = i % 2
            video = f"{split.capitalize()}/{i}"
            T = rng.randint(6, 20)
            cls = torch.randn(T, 384, generator=g)
            patch = torch.randn(T, N_PATCHES, 384, generator=g)
            frame_labels = torch.zeros(T, dtype=torch.long)
            patch_mask = torch.zeros(T, N_PATCHES, dtype=torch.bool)
            boxes = [torch.zeros(0, 4) for _ in range(T)]
            if label:
                start = rng.randint(0, T - 3)
                r, c = rng.randint(0, 13), rng.randint(0, 13)
                block = [(r + dr) * 16 + (c + dc) for dr in range(3) for dc in range(3)]
                for t in range(start, min(T, start + rng.randint(3, 6))):
                    patch[t, block] += SIGNAL
                    frame_labels[t] = 1
                    patch_mask[t, block] = True
                    boxes[t] = torch.tensor([[c * 14.0, r * 14.0, (c + 3) * 14.0, (r + 3) * 14.0]])
            torch.save({"cls": cls.half(), "patch": patch.half(), "label": label},
                       os.path.join(feat_dir, video_file_name(video)))
            kind = "none"
            if split != "train":
                kind = "boxes" if label else "all-negative"
                if label:
                    torch.save({"frame_labels": frame_labels, "patch_mask": patch_mask, "boxes": boxes},
                               os.path.join(ann_dir, video_file_name(video)))
            rows.append({"video": video, "source": "fake", "label": label, "split": split, "frame_labels": kind})
    split_csv = os.path.join(root, "split.csv")
    with open(split_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video", "source", "label", "split", "frame_labels"])
        w.writeheader()
        w.writerows(rows)
    return split_csv, feat_dir, ann_dir


def test_box_geometry():
    # crop (10, 20, 448, 448): original box (10, 20)-(38, 48) is 28 px = 14 px after resizing = one patch
    b = boxes_to_224([[10, 20, 38, 48]], (10, 20, 448, 448))
    assert torch.allclose(b, torch.tensor([[0.0, 0.0, 14.0, 14.0]]))
    mask = boxes_to_patch_mask(b)
    assert mask.sum() == 1 and mask[0]
    # box straddling patch borders, and a box fully cropped away
    mask = boxes_to_patch_mask(torch.tensor([[13.0, 13.0, 15.0, 15.0]]))
    assert set(mask.nonzero().flatten().tolist()) == {0, 1, 16, 17}
    assert len(boxes_to_224([[0, 0, 5, 5]], (10, 20, 448, 448))) == 0
    assert boxes_to_patch_mask(torch.tensor([[210.0, 210.0, 224.0, 224.0]]))[255]


def test_loader_and_augment(tmp):
    split_csv, feat_dir, ann_dir = make_fake_dataset(tmp)
    val = VideoFeatureDataset(split_csv, feat_dir, "val", ann_dir=ann_dir)
    for s in val:
        T = s["cls"].shape[0]
        assert s["cls"].dtype == torch.float32 and s["patch"].shape == (T, 256, 384)
        assert s["frame_labels"].shape == (T,) and s["patch_mask"].shape == (T, 256) and len(s["boxes"]) == T
        assert (s["frame_labels"].sum() > 0) == bool(s["label"])
    train = VideoFeatureDataset(split_csv, feat_dir, "train", load_patches=False)
    assert train[0]["patch"] is None and train[0]["frame_labels"] is None

    s = val[1]                                   # a positive video
    for t in (TemporalCrop(0.5), FrameDropout(0.5), build_train_transform(0.5, 4, 0.3)):
        for _ in range(20):
            a = t(s)
            T = a["cls"].shape[0]
            assert 1 <= T <= s["cls"].shape[0]
            assert a["patch"].shape[0] == a["frame_labels"].shape[0] == a["patch_mask"].shape[0] == len(a["boxes"]) == T
            # alignment: masked patches in the kept frames still carry the signal
            if a["patch_mask"].any():
                assert (a["patch"][a["patch_mask"]] @ SIGNAL).mean() > (a["patch"][~a["patch_mask"]] @ SIGNAL).mean() + 100
    assert build_train_transform(0.5, 4, 0.0)(s)["cls"].shape[0] <= 4


def test_model_contract():
    T = 7
    cls, patch = torch.randn(T, 384), torch.randn(T, 256, 384)
    sample = {"cls": cls, "patch": patch}
    for name in MODELS:
        kw = {"k": 4} if name in ("m2", "random_k", "norm_k") else {}
        model = build_model(name, **kw)
        out = run_model(model, sample, torch.device("cpu"))
        assert out["video_logit"].dim() == 0 and 0 <= float(out["video_prob"]) <= 1, name
        assert out["frame_scores"].shape == (T,), name
        sel = out["selected_patches"]
        assert sel.dtype == torch.long and sel.shape[0] == T, name
        assert sel.shape[1] == (4 if kw else 0), name
        loss = model.compute_loss(out, torch.tensor(1.0), pos_weight=torch.tensor([2.0]))
        loss.backward()
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  {name:18s} ok  {n_params / 1e6:.2f}M params")
    # the scorer gets gradient (through both loss terms)
    m2 = build_model("m2", k=4)
    out = run_model(m2, sample, torch.device("cpu"))
    m2.compute_loss(out, torch.tensor(1.0)).backward()
    assert m2.scorer.net[0].weight.grad.abs().sum() > 0
    # random selector is reproducible at eval
    rk = build_model("random_k", k=4).eval()
    assert torch.equal(rk(cls, patch)["selected_patches"], rk(cls, patch)["selected_patches"])


def test_auroc():
    y = [0, 0, 1, 1, 0, 1, 1, 0]
    s = [0.1, 0.4, 0.35, 0.8, 0.4, 0.4, 0.9, 0.2]
    pairs = [(p, n) for p, n in itertools.product(range(8), range(8)) if y[p] == 1 and y[n] == 0]
    brute = sum(1.0 if s[p] > s[n] else 0.5 if s[p] == s[n] else 0.0 for p, n in pairs) / len(pairs)
    assert abs(auroc(y, s) - brute) < 1e-12
    m = evaluate([{"label": 1.0, "video_prob": 0.9}, {"label": 0.0, "video_prob": 0.2}])
    assert m["video_auroc"] == 1.0 and m["video_balanced_acc"] == 1.0


def test_training_end_to_end(tmp):
    from training import train
    split_csv, feat_dir, ann_dir = make_fake_dataset(tmp)
    results = {}
    for name in ("mean", "m2"):
        out = os.path.join(tmp, "runs", name)
        best = train.main(["--model", name, "--k", "9", "--split_csv", split_csv, "--features_dir", feat_dir,
                           "--ann_dir", ann_dir, "--out", out, "--epochs", "15", "--lr", "1e-3",
                           "--accum", "4", "--eval_test", "--device", "cpu"])
        for f in ("best.pt", "history.json", "predictions_val.pt", "predictions_test.pt", "config.json"):
            assert os.path.exists(os.path.join(out, f)), f
        recs = torch.load(os.path.join(out, "predictions_test.pt"))
        assert len(recs) == 12 and recs[0]["frame_scores"].shape == (recs[0]["n_frames"],)
        results[name] = (best, recs)
    # the signal is only in patches, so M2 should find it; report how often it picks polyp patches
    best, recs = results["m2"]
    hits = [r["patch_mask"].gather(1, r["selected_patches"]).any(1)[r["frame_labels"] == 1].float().mean()
            for r in recs if r["label"] == 1]
    hit_rate = float(torch.stack(hits).mean())
    print(f"  m2 val AUROC {best:.3f}, test patch hit rate on polyp frames {hit_rate:.2f}; "
          f"mean-pool (cls only) val AUROC {results['mean'][0]:.3f}")
    assert best > 0.8 and hit_rate > 0.5


if __name__ == "__main__":
    torch.manual_seed(0)
    random.seed(0)
    for fn in (test_box_geometry, test_loader_and_augment, test_model_contract, test_auroc, test_training_end_to_end):
        print(fn.__name__)
        if "tmp" in fn.__code__.co_varnames[:fn.__code__.co_argcount]:
            with tempfile.TemporaryDirectory() as d:
                fn(d)
        else:
            fn()
    print("ALL PASSED")
