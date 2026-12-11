# Diffusion-Transformer-Video-Generator
Diffusion model for generating realistic endoscopic polyp images and videos for training medical robotics reinforcement learning models to treat and diagnose polyps.

## Layout

```
interfaces.py   the three shared interfaces (loader output, model output, evaluation input); code against these
extraction/     raw videos -> cached DINOv2 features and frame annotations (run once, on the server)
data/           dataset over the cached features, augmentation
models/         M1 and M2 models, and the --model registry
training/       shared training loop
evaluation/     metrics, per-run evaluation, profiling, report figures
scripts/        experiment launchers (e.g. run_m1.sh)
tests/          checks on fake data; no dataset needed
docs/           project plan
archive/        old code kept for reference; nothing imports it
```

| File | What it does |
|---|---|
| `extraction/dinov2_encoder.py` | load the frozen DINOv2 ViT-S/14 and its preprocessing |
| `extraction/extract_video.py` | read one video, crop the black border, encode frames |
| `extraction/extract_features_for_all_videos.py` | encode every video in the split into one `.pt` file each |
| `extraction/build_frame_annotations.py` | per-frame labels, boxes and patch masks for val/test |
| `data/loader.py` | `VideoFeatureDataset`: one video per item from the cached `.pt` files; box → patch geometry |
| `data/augment.py` | temporal crop and frame dropout on cached features |
| `models/model_choices.py` | M1: mean/max pooling, ABMIL, frame-level transformer (CLS tokens only) |
| `models/patch_scorer.py` | M2: patch scorer → top-k per frame → temporal transformer, two-part loss; random-k and norm-k baselines |
| `models/registry.py` | model names for `--model` |
| `training/train.py` | shared training loop (BCE, class reweighting, val-AUROC checkpointing, saves predictions) |
| `evaluation/evaluation.py` | `evaluate(records)`: video, frame, localisation and timing metrics |
| `evaluation/evaluate_predictions.py` | evaluate saved runs, one CSV/JSON row per run |
| `evaluation/profile_checkpoint.py` | inference time and memory of a checkpoint |
| `evaluation/plot_results.py` | report tables and figures |

## Running

Run everything from the repository root, as modules (`python -m folder.file`), so the imports resolve:

```
python -m extraction.extract_features_for_all_videos      # once, on the server
python -m extraction.build_frame_annotations              # once, on the server
python -m training.train --model m2 --k 8 --split_csv split.csv --features_dir dinov2_features \
    --ann_dir frame_annotations --out runs/m2_k8 --eval_test
python -m evaluation.evaluate_predictions --runs runs/mean runs/m2_k8 --split test
python -m evaluation.plot_results --runs runs/* --split test --out figures/test
```

M1 (all four frame-level baselines × 3 seeds, then val/test metrics):

```
FEATURES=/path/to/dinov2_features SPLIT=split.csv ANN=frame_annotations bash scripts/run_m1.sh
```

Tests (fake data, no dataset needed):

```
python tests/test_pipeline.py        # end-to-end: loader, models, training
python tests/test_evaluation.py      # metrics
python tests/test_plot_results.py    # report figures
```
