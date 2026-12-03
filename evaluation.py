"""Evaluate prediction records from train.predict(); NaN means unavailable.
Requires scikit-learn >= 1.3. No original videos or model weights are needed.
"""
import numpy as np
from sklearn.metrics import (roc_auc_score, balanced_accuracy_score,
                             precision_recall_fscore_support, average_precision_score,
                             roc_curve)

NAN = float("nan")


def auroc(labels, scores):
    """AUROC requires both positive and negative examples."""
    return float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else NAN


def balanced_accuracy(labels, preds):
    """Average recall across classes present in the split."""
    if not len(labels):
        return NAN
    if len(np.unique(labels)) == 1:
        return float(np.mean(np.asarray(labels) == np.asarray(preds)))
    return float(balanced_accuracy_score(labels, preds))


def binary_metrics(labels, scores, threshold=0.5):
    """Threshold scores and calculate binary classification metrics."""
    if not len(labels):
        return dict.fromkeys(("balanced_acc", "f1", "sensitivity", "specificity", "precision"), NAN)
    pred = np.asarray(scores) >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, pred, labels=[1, 0], average=None, zero_division=np.nan)
    # Class 1 recall is sensitivity; class 0 recall is specificity.
    return {"balanced_acc": balanced_accuracy(labels, pred), "f1": float(f1[0]),
            "sensitivity": float(recall[0]), "specificity": float(recall[1]),
            "precision": float(precision[0])}


def average_precision(labels, scores):
    return float(average_precision_score(labels, scores)) if np.any(np.asarray(labels) == 1) else NAN


def threshold_at_specificity(labels, scores, target=0.95):
    """Lowest observed threshold meeting the specificity target (ties kept together)."""
    if not 0 <= target <= 1:
        raise ValueError("target specificity must be between 0 and 1")
    if len(np.unique(labels)) != 2:
        return NAN
    fpr, _, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    valid = thresholds[1:][1 - fpr[1:] >= target - 1e-12]
    return float(valid[-1]) if len(valid) else float("inf")


def sensitivity_at_specificity(labels, scores, target=0.95):
    """Descriptive ROC metric on this split, not a deployment threshold."""
    cutoff = threshold_at_specificity(labels, scores, target)
    return NAN if np.isnan(cutoff) else binary_metrics(labels, scores, cutoff)["sensitivity"]


def get_frame_predictions(records):
    """Pool annotated frames across videos; exclude missing annotations."""
    labels, scores = [], []
    for r in records:
        if r.get("frame_labels") is None:
            continue
        y, s = np.asarray(r["frame_labels"]), np.asarray(r["frame_scores"], dtype=float)
        if y.ndim != 1 or y.shape != s.shape:
            raise ValueError(f"{r.get('video_id')}: frame labels/scores must align")
        if not np.isin(y, [0, 1]).all() or not np.isfinite(s).all():
            raise ValueError(f"{r.get('video_id')}: invalid frame labels or scores")
        labels.extend(y.tolist())
        scores.extend(s.tolist())
    return np.asarray(labels, dtype=int), np.asarray(scores, dtype=float)


def mean_or_nan(values):
    return float(np.mean(values)) if len(values) else NAN


def localisation_metrics(records, small_area_fraction=0.01):
    """Measure overlap hits and performance on small-only polyp frames.

    A small-only frame has positive-area boxes, all <= the specified fraction
    of the 224x224 input. This is not a clinical lesion size definition.
    """
    hits1, hitsk, small1, smallk = [], [], [], []
    small_scores, negative_scores = [], []
    for r in records:
        if r.get("frame_labels") is None:
            continue
        y, s = np.asarray(r["frame_labels"]), np.asarray(r["frame_scores"], dtype=float)
        positive = y == 1
        negative_scores.extend(s[~positive].tolist())
        small = np.zeros(len(y), dtype=bool)
        if r.get("boxes") is not None:
            if len(r["boxes"]) != len(y):
                raise ValueError(f"{r.get('video_id')}: boxes do not align")
            for t, boxes in enumerate(r["boxes"]):
                b = np.asarray(boxes, dtype=float).reshape(-1, 4)
                if positive[t] and len(b):
                    areas = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
                    small[t] = np.all((areas > 0) & (areas <= small_area_fraction * 224**2))
        small_scores.extend(s[small].tolist())

        # Spatial metrics are unavailable for models without patch selection.
        if r.get("selected_patches") is None or r.get("patch_mask") is None:
            continue
        selected = np.asarray(r["selected_patches"])
        mask = np.asarray(r["patch_mask"], dtype=bool)
        if selected.ndim != 2 or selected.shape[0] != len(y) or mask.shape != (len(y), 256):
            raise ValueError(f"{r.get('video_id')}: patch arrays do not align")
        if selected.shape[1] == 0:
            continue
        if not np.issubdtype(selected.dtype, np.integer) or np.any((selected < 0) | (selected >= 256)):
            raise ValueError(f"{r.get('video_id')}: invalid selected patch index")
        eligible = positive & mask.any(axis=1)  # Only frames with spatial annotations.
        overlap = np.take_along_axis(mask, selected, axis=1)
        hits1.extend(overlap[eligible, 0].tolist())
        hitsk.extend(overlap[eligible].any(axis=1).tolist())
        small1.extend(overlap[eligible & small, 0].tolist())
        smallk.extend(overlap[eligible & small].any(axis=1).tolist())

    # Compare small-polyp frames against negative frames, excluding other positives.
    small_y = [1] * len(small_scores) + [0] * len(negative_scores)
    return {
        "patch_hit_rate": mean_or_nan(hits1),
        "patch_topk_hit_rate": mean_or_nan(hitsk),
        "n_patch_eval_frames": float(len(hits1)),
        "small_polyp_frame_auroc": auroc(small_y, small_scores + negative_scores),
        "small_polyp_patch_hit_rate": mean_or_nan(small1),
        "small_polyp_topk_hit_rate": mean_or_nan(smallk),
        "n_small_polyp_frames": float(len(small_scores)),
        "n_small_patch_eval_frames": float(len(small1)),
    }


def timing_metrics(records):
    """Aggregate inference times already measured by train.predict()."""
    seconds = [float(r["seconds"]) for r in records if r.get("seconds") is not None]
    if any(not np.isfinite(t) or t < 0 for t in seconds):
        raise ValueError("invalid inference time")
    return {"mean_seconds_per_video": mean_or_nan(seconds),
            "median_seconds_per_video": float(np.median(seconds)) if seconds else NAN,
            "n_timed_videos": float(len(seconds))}


def evaluate(records, threshold=0.5, specificity=0.95, small_area_fraction=0.01):
    """Return all split metrics, preserving the keys used by the training loop."""
    if not 0 < small_area_fraction <= 1:
        raise ValueError("small_area_fraction must be in (0, 1]")
    labels = np.asarray([r["label"] for r in records])
    probs = np.asarray([r["video_prob"] for r in records], dtype=float)
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(probs).all() or np.any((probs < 0) | (probs > 1)):
        raise ValueError("invalid video labels or probabilities")
    frame_y, frame_s = get_frame_predictions(records)
    return {
        "video_auroc": auroc(labels, probs),
        **{"video_" + k: v for k, v in binary_metrics(labels, probs, threshold).items()},
        "n_videos": float(len(records)),
        "n_positive_videos": float(labels.sum()),
        "video_sensitivity_at_specificity": sensitivity_at_specificity(labels, probs, specificity),
        "frame_auroc": auroc(frame_y, frame_s),
        "frame_ap": average_precision(frame_y, frame_s),
        "frame_sensitivity_at_specificity": sensitivity_at_specificity(frame_y, frame_s, specificity),
        "n_annotated_frames": float(len(frame_y)),
        "n_positive_frames": float(frame_y.sum()),
        **localisation_metrics(records, small_area_fraction),
        **timing_metrics(records),
    }
