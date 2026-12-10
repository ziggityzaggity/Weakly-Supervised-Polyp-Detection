"""Run with python3 tests/test_evaluation.py. No model or dataset required."""
import math
import unittest

import numpy as np
import torch

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

from evaluation.evaluation import (auroc, average_precision, evaluate,
                        threshold_at_specificity, sensitivity_at_specificity)


def fake_records():
    # One positive video with a small polyp in frames 0 and 1.
    mask = torch.zeros(3, 256, dtype=torch.bool)
    mask[0, 0] = mask[1, 0] = True
    small_box = torch.tensor([[0., 0., 14., 14.]])
    empty_box = torch.zeros(0, 4)
    return [
        {"video_id": "positive", "label": 1., "video_prob": 0.9,
         "frame_scores": torch.tensor([3., 2., -1.]),
         "frame_labels": torch.tensor([1, 1, 0]), "patch_mask": mask,
         "selected_patches": torch.tensor([[0, 5], [5, 0], [5, 6]]),
         "boxes": [small_box, small_box, empty_box], "n_frames": 3, "seconds": 0.2},
        {"video_id": "negative", "label": 0., "video_prob": 0.1,
         "frame_scores": torch.tensor([-2., -3.]), "frame_labels": torch.tensor([0, 0]),
         "patch_mask": torch.zeros(2, 256, dtype=torch.bool),
         "selected_patches": torch.tensor([[0, 1], [0, 1]]),
         "boxes": [empty_box, empty_box], "n_frames": 2, "seconds": 0.4},
    ]


class EvaluationTests(unittest.TestCase):
    def test_perfect_detection_and_partial_localisation(self):
        m = evaluate(fake_records())
        for key in ("video_auroc", "video_balanced_acc", "video_f1", "frame_auroc",
                    "frame_ap", "video_sensitivity_at_specificity", "small_polyp_frame_auroc"):
            self.assertEqual(m[key], 1.0, key)
        self.assertEqual(m["patch_hit_rate"], 0.5)
        self.assertEqual(m["patch_topk_hit_rate"], 1.0)
        self.assertEqual(m["small_polyp_patch_hit_rate"], 0.5)
        self.assertEqual(m["n_annotated_frames"], 5)
        self.assertEqual(m["n_patch_eval_frames"], 2)
        self.assertAlmostEqual(m["mean_seconds_per_video"], 0.3)

    def test_no_patch_selection(self):
        records = fake_records()
        for r in records:
            r["selected_patches"] = torch.zeros(r["n_frames"], 0, dtype=torch.long)
        m = evaluate(records)
        self.assertTrue(math.isnan(m["patch_hit_rate"]))
        self.assertEqual(m["n_patch_eval_frames"], 0)
        self.assertEqual(m["frame_auroc"], 1.0)

    def test_video_only_and_missing_labels(self):
        records = [{"label": 1., "video_prob": 0.9}, {"label": 0., "video_prob": 0.2}]
        m = evaluate(records)
        self.assertEqual(m["video_auroc"], 1.0)
        self.assertTrue(math.isnan(m["frame_ap"]))
        self.assertEqual(m["n_annotated_frames"], 0)
        self.assertTrue(math.isnan(evaluate([])["video_auroc"]))
        self.assertTrue(math.isnan(auroc([1, 1], [0.1, 0.9])))

    def test_ties_and_roc(self):
        self.assertAlmostEqual(auroc([0, 1], [0.5, 0.5]), 0.5)
        self.assertAlmostEqual(average_precision([0, 1], [0.5, 0.5]), 0.5)
        self.assertEqual(sensitivity_at_specificity([0, 1], [0.5, 0.5], 0.95), 0.0)
        self.assertTrue(np.isinf(threshold_at_specificity([0, 1], [0.5, 0.5], 0.95)))

    def test_alignment_error(self):
        records = fake_records()
        records[0]["frame_scores"] = torch.zeros(2)
        with self.assertRaises(ValueError):
            evaluate(records)

    def test_large_box_exclusion(self):
        records = fake_records()
        records[0]["boxes"][1] = torch.tensor([[0., 0., 100., 100.]])
        m = evaluate(records)
        self.assertEqual(m["n_small_polyp_frames"], 1)
        self.assertEqual(m["small_polyp_patch_hit_rate"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
