# Weakly Supervised Polyp Detection in Colonoscopy Videos

CSC413 (Neural Networks and Deep Learning) final project by Hung-Mao (Marvin) Wu, Ali Zaki Rashid and Christopher Skinner, University of Toronto.
The full report is [report/main.tex](report/main.tex) (8 pages, NeurIPS format; a compiled preview is in [report/main_preview.pdf](report/main_preview.pdf)).

## Introduction

A **colonoscopy** is a camera examination of the large bowel (the colon). Its purpose is to find and remove **polyps**, small growths on the bowel wall that can turn into cancer. Doctors miss some polyps, so software that flags them on the video can help. Training such software usually needs a box drawn around every polyp in every frame, which is expensive. This project uses **weakly supervised learning**: each training video has a single label saying whether a polyp appears anywhere in it (1) or not (0), and the model must learn from that label alone. Formally this is **multiple instance learning (MIL)**: a *bag* (a video) is positive when at least one *instance* (a frame or an image region) is positive, and the instance labels are never seen.

Every model works on features from **DINOv2 ViT-S/14**, a pretrained Vision Transformer (ViT) that we keep frozen. "S" means the small model size and "/14" means it cuts each image into 14×14-pixel patches. For each 224×224 frame it gives one **CLS token** (a 384-dimensional summary of the whole frame) and 256 **patch tokens** (one 384-dimensional vector for each square of a 16×16 grid).

- **Milestone 1 (M1)** uses only the CLS token of each frame. Its four models are mean pooling, max pooling, attention-based MIL (ABMIL), and a frame-level transformer.
- **Milestone 2 (M2)** scores all 256 patches of every frame, keeps the top *k*, and runs a transformer over the kept patches of the whole video. It is compared against random-*k* and norm-*k* patch selection and against full patch attention, which attends over every patch.

All results are measured with **AUROC**, the area under the receiver operating characteristic curve. It is the probability that a random positive video scores higher than a random negative one, so 0.5 is chance and 1.0 is perfect.

## Models

![Model overview](report/figures/model.png)

Both milestones share the frozen DINOv2 encoder (about 21 million parameters, never trained). In the figure, M1 (green) reads the CLS tokens `f_t`. M2 (blue) scores the patch tokens `p_{t,j}` with a small multilayer perceptron (MLP). It keeps the top *k* patches per frame and multiplies each kept token by the sigmoid of its score, so that the video loss can reach the scorer. It then adds a learned grid-position embedding `e_j` and a sinusoidal time embedding `π_t`, and runs a 2-layer transformer encoder with a learned `[VID]` token whose output is the video prediction. An auxiliary MIL loss on the kept scores trains the scorer directly.

**Trainable parameter counts** (DINOv2 not included):

| Model | Parameters | Where they come from |
|---|---:|---|
| Mean / max pooling | 49,409 | frame MLP 384→128 (49,280) + 128→1 (129) |
| ABMIL | 57,730 | encoder 384→128 (49,280), attention network 128→64→1 (8,321), classifier 128→1 (129) |
| Frame transformer | 1,153,281 | input projection 384→256 (98,560), 2 transformer layers (1,054,208), classifier (257), `[VID]` token (256) |
| **M2 (top-*k*, learned)** | **1,268,995** | patch scorer 384→128→1 (49,409), patch projection + LayerNorm (99,072), grid-position embeddings 256×256 (65,536), 2 transformer layers (1,054,208), video and frame heads (514), `[VID]` token (256) |
| Random-*k*, norm-*k*, full patch attention | 1,219,586 | same as M2 without the scorer |

Each transformer layer has width 256, 4 attention heads and a feed-forward width of 512: 263,168 parameters for attention and 263,936 for the feed-forward block and layer norms. That makes 527,104 per layer and 1,054,208 for two layers.

## Data

**Source.** [LDPolypVideo](https://github.com/dashishi/LDPolypVideo-Benchmark) (Ma et al., MICCAI 2021), a public colonoscopy dataset with two parts:

- **Annotated clips:** 160 short clips with a bounding box around every polyp in every frame. Every clip contains a polyp.
- **Presence videos:** 103 longer videos labelled only "contains a polyp" (42) or "no polyp" (61).

**Why we do not train on the annotated clips.** Our proposal used the annotated clips as positives and other videos (presence videos, HyperKvasir) as negatives. That ties the label to the *source* of the video. A linear classifier separates polyp-free frames of the annotated clips from presence-video frames with AUROC 0.974, and from HyperKvasir frames with AUROC 1.000, without seeing any polyp. A model could score well by recognising the recording setup, so we discarded that protocol ([report/analysis/source_probe.py](report/analysis/source_probe.py)).

**Protocol used (v3).** We use only the 103 presence videos, where both labels come from the same source, in 5-fold cross-validation stratified by label ([data/splits_v3/](data/splits_v3/)). In run *i*, fold *i* is the test set, fold *i*+1 (mod 5) the validation set, the other three folds the training set (about 61 videos), and the random seed is *i*. Every video is tested exactly once by a model that never saw it. The annotated clips (split name `loc`) are used **only** to evaluate whether models localise polyps.

**Summary statistics** (after sampling one frame per second):

| | Videos | Frames (median, range) | Total frames |
|---|---:|---:|---:|
| Presence, positive | 42 | 381 (56–800) | 15,305 |
| Presence, negative | 61 | 321 (161–561) | 19,934 |
| Annotated clips (localisation only) | 160 | 8 (1–40) | 1,604 (1,364 with a polyp) |
| Per fold | 20–22 (8–9 positive) | | |

In the annotated clips the median polyp overlaps 15 of the 256 patches of a frame (6%).

**Transformations.**
1. Sample one frame per second: every 25th frame of the 25-frames-per-second videos. The annotated clips start from the 13th frame.
2. Crop away the black border around the circular endoscope image.
3. Resize to 224×224 and normalise with the ImageNet mean and standard deviation.
4. Encode once with frozen DINOv2 and cache the CLS and patch tokens (13 GB for all videos).
5. During training only, drop each frame with probability 0.1. Videos longer than 256 frames are trained on a random contiguous 256-frame window, a memory limit for M2. Validation and testing use the whole video.

**Simple reference baselines on this protocol** (out-of-fold AUROC, [report/analysis/v3_baselines.py](report/analysis/v3_baselines.py)):

- Video length alone: 0.575.
- Average similarity between consecutive frames: 0.740. Positive videos change more slowly, probably because endoscopists hold the camera still at a polyp.
- Logistic regression on each video's mean CLS token: 0.904.

## Training

| Setting | Value |
|---|---|
| Optimiser | AdamW, learning rate 1e-4, weight decay 1e-2 |
| Batch | 1 video per forward pass, gradients accumulated over 8 videos |
| Loss | binary cross-entropy (BCE), positives weighted by #negatives/#positives; frame transformer adds 0.5 × MIL loss on its top frame; M2 adds 0.5 × auxiliary MIL loss (smooth maximum, r = 5) |
| Regularisation | dropout 0.2 (0.1 in the patch scorer), gradient-norm clipping at 1.0, frame dropout 0.1 |
| Schedule | up to 40 epochs, early stopping after 10 epochs without a gain in validation video AUROC, best-validation checkpoint kept |
| Full patch attention | 8-frame clips, 20 epochs, validated every 4 epochs, patience 8 (it is about 17 times slower) |
| Hardware | CPU only (the server's GPU driver was broken and we had no admin access to repair it); 105 runs = 21 configurations × 5 folds |

**Training curves** (fold 0). Training loss for M2 includes its auxiliary term, so the loss levels are not comparable across models. Validation AUROC levels off after 10–20 epochs for every model.

![Training curves](report/figures/training_curves.png)

**Hyperparameter tuning.** We did not run a broad search. Widths and depths were fixed in advance so that the M1 and M2 transformers are the same size. The only hyperparameter we varied was *k* ∈ {1, 2, 4, 8, 16}; *k* = 32 did not fit in memory. *k* = 8 was chosen as the main setting before any results. Picking the best *k* after looking at the test folds would be optimistic, so we report the whole sweep. We also measured learning curves (25%, 50% and 100% of each fold's training videos) and three ablations.

## Results

### Quantitative

Pooled out-of-fold results over all 103 videos. The 95% confidence intervals (CI) come from 2,000 bootstrap resamples of videos. Frame AUROC and hit rates are measured on the annotated clips: a *hit* means a selected patch overlaps the polyp box, and chance level is in parentheses. Attention FLOPs (floating-point operations) and latency are per video, measured on a CPU and excluding DINOv2.

| Model | Video AUROC [95% CI] | Frame AUROC | Top-1 hit | Top-*k* hit | Attention FLOPs | ms / video |
|---|---|---:|---:|---:|---:|---:|
| M1 mean pooling | **0.866** [0.790, 0.931] | **0.675** | – | – | 0 | 0.2 |
| M1 max pooling | 0.827 [0.743, 0.896] | 0.602 | – | – | 0 | 0.2 |
| M1 ABMIL | 0.827 [0.748, 0.897] | 0.660 | – | – | 0 | 0.3 |
| M1 frame transformer | 0.848 [0.762, 0.918] | 0.598 | – | – | 2.5e8 | 3.4 |
| M2, learned top-*k* (*k* = 8) | 0.854 [0.773, 0.924] | 0.494 | 0.114 (0.096) | 0.336 (0.436) | 1.6e10 | 99 |
| random-*k* | 0.829 [0.741, 0.912] | 0.442 | 0.093 (0.096) | 0.420 (0.436) | 1.6e10 | 78 |
| norm-*k* | 0.806 [0.713, 0.890] | 0.475 | 0.042 (0.096) | 0.216 (0.436) | 1.6e10 | 80 |
| Full patch attention | 0.828 [0.750, 0.903] | 0.464 | – | – | 3.4e11 | 1,680 |

Every paired difference between models has a 95% CI that includes zero. For example, M2 − random-*k* = +0.025 [−0.074, +0.125] and M2 − mean pooling = −0.012 [−0.074, +0.054]. The ablations, the *k* sweep and the paired differences are in Table 2 and Figure 2 of the report. Raw numbers are in `results_v3/summary_v3.csv` and are produced by [report/analysis/analyze_v3.py](report/analysis/analyze_v3.py).

![k sweep and learning curve](report/figures/ksweep_learning_curve.png)

### Qualitative: one success and one failure

**Video level.** Out-of-fold M2 (*k* = 8), threshold 0.5: 37 of 42 polyp videos and 40 of 61 polyp-free videos are classified correctly.

- *Success:* video `1_31.avi` (positive, 561 frames) gets probability 0.997.
- *Failure:* video `1_18.avi` (positive, also 561 frames) gets 0.023 and is missed.

Both videos are long, so length does not explain the difference. Because the scorer does not localise polyps (below), we cannot tell from M2 which frames drove either decision.

**Patch level.** These are annotated clips the model never trained on. Yellow marks patches overlapping the polyp box, red the highest-scoring patch, and cyan the other seven kept patches.

![Qualitative examples](report/figures/qualitative.png)

On the left (clip `Test/122`) the kept patches sit on the polyp. On the right (clip `TrainValid/73`) two polyps are visible, but the scorer keeps patches on the black border and in the dark lumen, the open channel of the bowel. The right-hand case is the common one. Among frames with a medium-sized polyp (6–40 patches), 727 had none of the 8 kept patches on the polyp. Only 34 had the top patch and at least two others on it, like the left example.

### Why the models performed as they did

- **Detection works, but more machinery does not help.** All models reach a video AUROC of 0.81–0.87 with overlapping CIs. The simplest model (mean pooling, 49k parameters) is the best, and a logistic regression on the mean CLS token (0.904) is better still. With about 61 training videos per fold, the information is already linearly readable from the averaged frozen features, and a one-million-parameter transformer cannot learn more. The learning curves are still rising at 100% of the data, so this is a data limit and not necessarily a limit of the method.
- **The M2 scorer does not find polyps.** Its kept patches overlap the polyp *less* often than random patches (0.336 versus 0.436 chance). M2 learns from one label per video, and a positive video shows a polyp in only some of its frames. Global cues such as lighting, bowel preparation and how long the camera dwells are easier to learn and lower the loss just as well.
- **Norm-*k* is below chance** (top-1 hit 0.042). ViTs, including DINOv2, put high-norm tokens on uninformative background patches (Darcet et al., "Vision Transformers Need Registers", ICLR 2024). Picking the largest-norm patches therefore selects background. The border patches in the failure example suggest that the learned scorer partly does the same.
- **The real gain of top-*k* is cost.** M2 matches full patch attention with 21 times fewer attention FLOPs and is 17 times faster (99 versus 1,680 ms per video on CPU).

## Ethics

These models are research prototypes and must not be used for patient care. A missed polyp (false negative) can delay a cancer diagnosis. False positives cost review time and, if frequent, lead clinicians to ignore alerts. All data come from one public dataset, which we rely on being de-identified by its authors, so performance on other hospitals, patient populations and equipment is unknown. Our main methodological warning is that a polyp benchmark built from different collections can reward a model for recognising the collection rather than the polyp. Source-matched negatives are needed before such numbers are trusted.

## Use of AI assistance

We used Claude Code, an AI coding assistant made by Anthropic (model Claude Opus 5.5), during this project. It helped us write and run code and train and analyse the models. It also helped us make the figures and draft and edit the report. A record of the conversation is in [this Google Doc](https://docs.google.com/document/d/1_cT3xpw70MnjXgwR_xvhub4w6Lw56cHWI6DXL-JfrvA/edit). In a separate session, we also had it draft code for the data pipeline and parts of the M2 model. We reviewed all of the code and the report ourselves. We gave the assistant feedback and corrections until both were in the form we wanted.

We also used OpenAI's ChatGPT Codex to assist with code debugging. 
Any generated code was reviewed by hand and tested for correctness and compatibility
with the project's existing pipeline.

## Authors and contributions

Hung-Mao (Marvin) Wu, Ali Zaki Rashid, Christopher Skinner.

Hung-Mao (Marvin) Wu: Created the project plan. Contributed to frame cropping and DINOv2 feature extraction. Created the M1 models (mean and max pooling, ABMIL, and the frame transformer with its MIL loss). Run the full experiments about the full patch attention reference for M2. Reorganised the repository. Found the data-source shortcut and designing the single-source cross-validation protocol with claude.

Ali Zaki Rashid: Implemented the M2 top-k patch transformer model (patch scorer, top-k selector, and temporal transformer), custom 2-part loss function (video BCE plus auxiliary MIL loss to train patch-scorer directly), and designed training loop with checkpointing on the best validation AUROC and early stopping. Wrote augmentation script for temporal crop and frame dropout of input, and feature loading script for data pipeline. Wrote interfaces for loader output, model output, and evaluation input. 

Christopher Skinner: DINOv2 feature extraction, development of evaluation and computational profiling scripts, generation of tables and figures for performance analysis, and pipeline testing.

## Reproducing

Run from the repository root as modules so that the imports resolve.

```
# once: features and frame annotations (see extraction/)
python -m extraction.extract_features_for_all_videos
python -m extraction.build_frame_annotations

# one run = one model on one fold (repeat for fold 0..4, seed = fold)
python -m training.train --model m2 --k 8 \
    --split_csv data/splits_v3/split_v3_fold0.csv --features_dir <features> \
    --ann_dir <frame_annotations> --out runs_v3/m2/m2_k8_f0 \
    --eval_test --eval_splits loc --crop_min_frac 1.0 --max_frames 256 \
    --epochs 40 --patience 10 --seed 0
# M1 models only need CLS features: --model mean | max | abmil | frame_transformer
# baselines: --model random_k | norm_k ; full patch attention: --model full_attention --epochs 20 --eval_every 4 --patience 8

python report/analysis/analyze_v3.py          # pooled out-of-fold metrics, bootstrap CIs, paired differences
python report/make_figures.py                 # report figures
python -m evaluation.profile_checkpoint ...   # attention FLOPs and CPU latency
```

The analysis scripts in `report/analysis/` contain the absolute paths we used; change them to point at your copies of the runs and features.

## Repository layout

```
interfaces.py   shared interfaces (loader output, model output, evaluation input)
extraction/     raw videos -> cached DINOv2 features and frame annotations
data/           dataset over the cached features, augmentation, split files (splits_v3/ is the one used)
models/         M1 (model_choices.py), M2 and its baselines (patch_scorer.py), full patch attention (full_attention.py), registry
training/       shared training loop
evaluation/     metrics, per-run evaluation, profiling
report/         LaTeX report, figures, analysis scripts
tests/          checks on fake data; no dataset needed
archive/        old code kept for reference
```
