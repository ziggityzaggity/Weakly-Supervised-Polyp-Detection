# Diffusion-Transformer-Video-Generator
Diffusion model for generating realistic endoscopic polyp images and videos for training medical robotics reinforcement learning models to treat and diagnose polyps.

## Pipeline (features → training)

The three shared interfaces (loader output, model output, evaluation input) are defined in
[`interfaces.py`](interfaces.py). Code against those.

| File | What it does |
|---|---|
| `loader.py` | `VideoFeatureDataset`: one video per item from the cached DINOv2 `.pt` files; box → patch geometry |
| `build_frame_annotations.py` | run once on the server: per-frame labels, boxes and patch masks for val/test |
| `augment.py` | temporal crop and frame dropout on cached features |
| `model_choices.py` | M1: mean/max pooling, ABMIL, frame-level transformer (CLS tokens only) |
| `patch_scorer.py` | M2: patch scorer → top-k per frame → temporal transformer, two-part loss; random-k and norm-k baselines |
| `registry.py` | model names for `--model` |
| `train.py` | shared training loop (BCE, class reweighting, val-AUROC checkpointing, saves predictions) |
| `evaluation.py` | `evaluate(records)`; minimal for now, stream C extends it |

```
python build_frame_annotations.py          # once, on the server
python train.py --model m2 --k 8 --split_csv split.csv --features_dir dinov2_features \
    --ann_dir frame_annotations --out runs/m2_k8 --eval_test
python tests/test_pipeline.py              # end-to-end check on fake features, no data needed
```
