"""Figures for the final report and README, from the v3 runs (5-fold cross-validation).

python report/make_figures.py   (run from the repo root; paths below are the defaults used on our machine)
"""
import argparse, json, subprocess, tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import torch
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("--runs", default="/student/wuhungma/CSC413/runs_v3")
p.add_argument("--summary", default="/student/wuhungma/CSC413/results_v3/summary_v3.json")
p.add_argument("--ann_dir", default="/student/wuhungma/CSC413/frame_annotations")
p.add_argument("--test_rar", default="/student/wuhungma/CSC413/LDPolypVideo_raw/Test.rar")
p.add_argument("--trainvalid_rar", default="/virtual/wuhungma/datasets/LDPolypVideo/raw/LDPolypVideo/TrainValid.rar")
p.add_argument("--out", default="report/figures")
args = p.parse_args()
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
RUNS = Path(args.runs)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "savefig.dpi": 300})
BLUE, ORANGE, GREEN, GREY = "#2a6fbb", "#d9822b", "#3a9a5b", "#888888"

summary = json.load(open(args.summary))
rows = summary["summary"]
S = {r["config"]: r for r in rows}

# ---- Figure: k sweep (accuracy vs cost) + learning curve --------------------------------------
attn_flops = {1: 2.49e8, 2: 9.91e8, 4: 3.96e9, 8: 1.58e10, 16: 6.33e10}   # results_v3/profile_output.txt
ks = [1, 2, 4, 8, 16]
cfg = {k: ("m2/m2_k8" if k == 8 else f"m2_ksweep/m2_k{k}") for k in ks}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.3))
x = np.array([attn_flops[k] for k in ks])
y = np.array([S[cfg[k]]["video_auroc"] for k in ks])
lo = np.array([S[cfg[k]]["auroc_ci_lo"] for k in ks]); hi = np.array([S[cfg[k]]["auroc_ci_hi"] for k in ks])
a1.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o-", color=BLUE, capsize=2, lw=1, ms=3, label="M2, learned top-$k$")
for k, xi, yi in zip(ks, x, y):
    a1.annotate(f"$k$={k}", (xi, yi), textcoords="offset points", xytext=(4, -9), fontsize=6.5)
fa = S["m2/full_attention_e20"]
a1.errorbar([3.36e11], [fa["video_auroc"]], yerr=[[fa["video_auroc"] - fa["auroc_ci_lo"]], [fa["auroc_ci_hi"] - fa["video_auroc"]]],
            fmt="s", color=ORANGE, capsize=2, ms=4, label="Full patch attention")
mean = S["m1/mean"]["video_auroc"]
a1.axhline(mean, color=GREY, ls="--", lw=0.8, label="M1 mean pooling")
a1.set_xscale("log"); a1.set_xlabel("Attention FLOPs per video (log scale)"); a1.set_ylabel("Video AUROC (95% CI)")
a1.set_ylim(0.6, 1.0); a1.legend(fontsize=6, frameon=False, loc="lower left")
a1.set_title("(a) Accuracy vs. attention cost", fontsize=8)
fr = [0.25, 0.5, 1.0]
for name, base, c in [("M1 mean pooling", "mean", GREY), ("M1 frame transformer", "frame_transformer", GREEN),
                      ("M2 ($k$=8)", "m2_k8", BLUE)]:
    keys = [f"{'m2' if base == 'm2_k8' else 'm1'}_learning_curve/{base}_frac{f}" for f in fr[:2]]
    keys.append(("m2/" if base == "m2_k8" else "m1/") + base)
    vals = [S[k]["video_auroc"] for k in keys]
    a2.plot([f * 100 for f in fr], vals, "o-", color=c, ms=3, lw=1, label=name)
a2.set_xlabel("Training videos used (%)"); a2.set_ylabel("Video AUROC"); a2.set_xticks([25, 50, 100])
a2.set_ylim(0.6, 0.9); a2.legend(fontsize=6, frameon=False, loc="lower right")
a2.set_title("(b) Learning curve (data size)", fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "ksweep_learning_curve.pdf"); fig.savefig(OUT / "ksweep_learning_curve.png")
plt.close(fig)

# ---- Figure: training curves (fold 0) -----------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.2))
for name, run, c in [("M1 mean pooling", "m1/mean_f0", GREY), ("M1 frame transformer", "m1/frame_transformer_f0", GREEN),
                     ("M2 ($k$=8)", "m2/m2_k8_f0", BLUE), ("Full patch attention", "m2/full_attention_e20_f0", ORANGE)]:
    h = json.load(open(RUNS / run / "history.json"))
    ep = [e["epoch"] for e in h]
    axes[0].plot(ep, [e["train_loss"] for e in h], color=c, lw=1, label=name)
    v = [(e["epoch"], e["val_video_auroc"]) for e in h if e.get("val_video_auroc") is not None]
    axes[1].plot(*zip(*v), "-", color=c, lw=1, marker="o" if len(v) < 8 else None, ms=2, label=name)
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Training loss")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Validation video AUROC"); axes[1].legend(fontsize=6, frameon=False)
fig.tight_layout(); fig.savefig(OUT / "training_curves.pdf"); fig.savefig(OUT / "training_curves.png"); plt.close(fig)

# ---- Figure: qualitative patch selection on annotated clips (fold-0 M2, k=8) --------------------
preds = torch.load(RUNS / "m2/m2_k8_f0/predictions_loc.pt", weights_only=False)
cands_hit, cands_miss = [], []
for r in preds:
    sel, mask = r["selected_patches"], r["patch_mask"]
    if sel is None or mask is None:
        continue
    for t in range(len(sel)):
        m = mask[t].reshape(-1).bool()
        if m.sum() < 6 or m.sum() > 40:      # medium-sized polyps read best at this scale
            continue
        hits = m[sel[t]].sum().item()
        top1 = m[sel[t][0]].item()
        if top1 and hits >= 3:
            cands_hit.append((hits, r["video_id"], t))
        if hits == 0:
            cands_miss.append((int(m.sum()), r["video_id"], t))
cands_hit.sort(reverse=True); cands_miss.sort(reverse=True)


def frame_image(video_id, t):
    """Raw frame t (after the stride-25 subsampling, phase 12) cropped and resized like the DINOv2 input."""
    set_name, n = video_id.split("/")
    ann = torch.load(Path(args.ann_dir) / f"{set_name}_{n}.pt", weights_only=False)
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["unrar", "x", "-idq", "-o+", args.test_rar if set_name == "Test" else args.trainvalid_rar, f"{set_name}/Images/{n}/*", d + "/"], check=True)
        imgs = sorted((Path(d) / set_name / "Images" / n).glob("*.jpg"))
        idx = list(range(min(12, len(imgs) - 1), len(imgs), 25))
        x, y, w, h = ann["crop_box"]
        im = Image.open(imgs[idx[t]]).convert("RGB").crop((x, y, x + w, y + h)).resize((224, 224))
    return np.asarray(im)


def draw(ax, video_id, t, title):
    r = next(r for r in preds if r["video_id"] == video_id)
    ax.imshow(frame_image(video_id, t))
    m = r["patch_mask"][t].reshape(16, 16).bool()
    for i, j in zip(*np.nonzero(m.numpy())):
        ax.add_patch(mpatches.Rectangle((j * 14, i * 14), 14, 14, fill=True, color="#ffd400", alpha=0.25, lw=0))
    for rank, pidx in enumerate(r["selected_patches"][t].tolist()):
        i, j = divmod(pidx, 16)
        ax.add_patch(mpatches.Rectangle((j * 14, i * 14), 14, 14, fill=False, ec="#00e5ff" if rank else "#ff2d2d",
                                        lw=1.4 if rank == 0 else 0.9))
    ax.set_title(title, fontsize=8); ax.axis("off")


fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.5))
(_, v1, t1), (_, v2, t2) = cands_hit[0], cands_miss[0]
draw(axes[0], v1, t1, f"Success ({v1}, frame {t1})")
draw(axes[1], v2, t2, f"Failure ({v2}, frame {t2})")
fig.tight_layout(); fig.savefig(OUT / "qualitative.pdf"); fig.savefig(OUT / "qualitative.png"); plt.close(fig)
print("qualitative:", cands_hit[0], cands_miss[0], "hit candidates", len(cands_hit), "miss candidates", len(cands_miss))
print("figures written to", OUT)
