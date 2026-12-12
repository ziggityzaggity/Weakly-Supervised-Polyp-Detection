"""v3 analysis: 5-fold CV on LDPolypVideo-presence (video level) + localisation on the annotated clips."""
import warnings; warnings.filterwarnings("ignore")
import sys, re, json, math, csv
from pathlib import Path
from collections import defaultdict
import numpy as np, torch
sys.path.insert(0, "/student/wuhungma/CSC413/Weakly-Supervised-Polyp-Detection")
from evaluation.evaluation import auroc, average_precision, binary_metrics, sensitivity_at_specificity
RUNS = Path("/student/wuhungma/CSC413/runs_v3"); OUT = Path("/student/wuhungma/CSC413/results_v3"); OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(0); B = 2000

def loc_metrics(recs):
    y = np.concatenate([np.asarray(r["frame_labels"]) for r in recs]); s = np.concatenate([np.asarray(r["frame_scores"], float) for r in recs])
    per = [auroc(np.asarray(r["frame_labels"]), np.asarray(r["frame_scores"], float)) for r in recs if 0 < np.asarray(r["frame_labels"]).sum() < len(r["frame_labels"])]
    k = recs[0]["selected_patches"].shape[1]; h1, hk, fr, ck = [], [], [], []
    if k:
        for r in recs:
            m = np.asarray(r["patch_mask"], bool); sel = np.asarray(r["selected_patches"])
            el = (np.asarray(r["frame_labels"]) == 1) & m.any(1); ov = np.take_along_axis(m, sel, 1)
            h1 += ov[el, 0].tolist(); hk += ov[el].any(1).tolist()
            for n in m[el].sum(1): fr.append(n / 256); ck.append(1 - math.comb(256 - int(n), k) / math.comb(256, k))
    nan = float("nan")
    return {"frame_auroc_in_clips": auroc(y, s), "frame_ap_in_clips": average_precision(y, s),
            "frame_auroc_per_clip": float(np.nanmean(per)),
            "patch_top1_hit": float(np.mean(h1)) if h1 else nan, "patch_topk_hit": float(np.mean(hk)) if hk else nan,
            "chance_top1": float(np.mean(fr)) if fr else nan, "chance_topk": float(np.mean(ck)) if ck else nan}

cfg_runs = defaultdict(dict)
for p in sorted(RUNS.glob("*/*/predictions_test.pt")):
    m = re.match(r"(.*)_f(\d)$", p.parent.name)
    cfg_runs[p.parent.parent.name + "/" + m.group(1)][int(m.group(2))] = p.parent
oof, rows, labels = {}, [], {}
for cfg, folds in sorted(cfg_runs.items()):
    recs = []; fold_auc = []; locs = []; epochs = []
    for f, run in sorted(folds.items()):
        r = torch.load(run / "predictions_test.pt", weights_only=False); recs += r
        fold_auc.append(auroc(np.array([x["label"] for x in r]), np.array([x["video_prob"] for x in r])))
        if (run / "predictions_loc.pt").exists():
            locs.append(loc_metrics(torch.load(run / "predictions_loc.pt", weights_only=False)))
        h = json.load(open(run / "history.json")); epochs.append(max(h, key=lambda e: (e.get("val_video_auroc", -1), e.get("val_video_balanced_acc", -1)))["epoch"])
    y = np.array([x["label"] for x in recs]); p = np.array([x["video_prob"] for x in recs]); vid = [x["video_id"] for x in recs]
    oof[cfg] = dict(zip(vid, p)); labels.update(zip(vid, y))
    boots = [auroc(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(B))]
    bm = binary_metrics(y, p, 0.5)
    row = {"config": cfg, "n_folds": len(folds), "n_videos": len(y), "video_auroc": auroc(y, p),
           "auroc_ci_lo": float(np.nanpercentile(boots, 2.5)), "auroc_ci_hi": float(np.nanpercentile(boots, 97.5)),
           "fold_auroc_mean": float(np.mean(fold_auc)), "fold_auroc_std": float(np.std(fold_auc)),
           "video_ap": average_precision(y, p), "video_balanced_acc": bm["balanced_acc"],
           "sens_at_95spec": sensitivity_at_specificity(y, p, 0.95), "best_epoch_mean": float(np.mean(epochs))}
    for key in (locs[0] if locs else {}):
        v = [l[key] for l in locs]; row[key] = float(np.nanmean(v)); row[key + "_std"] = float(np.nanstd(v))
    rows.append(row)
keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
with open(OUT / "summary_v3.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

def paired(a, b):
    if a not in oof or b not in oof: return None
    vids = sorted(set(oof[a]) & set(oof[b])); y = np.array([labels[v] for v in vids])
    pa = np.array([oof[a][v] for v in vids]); pb = np.array([oof[b][v] for v in vids])
    d = [auroc(y[i], pa[i]) - auroc(y[i], pb[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(B))]
    return auroc(y, pa) - auroc(y, pb), float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))
pairs = [("m2/m2_k8", "m2/random_k_k8"), ("m2/m2_k8", "m2/norm_k_k8"), ("m2/m2_k8", "m1/mean"), ("m2/m2_k8", "m2/full_attention_e20"),
         ("m1/frame_transformer", "m1/mean"), ("m1/abmil", "m1/mean"), ("m1/max", "m1/mean"), ("m2_ablation/m2_k8_frametokens", "m2/m2_k8")]
comp = {f"{a} - {b}": paired(a, b) for a, b in pairs}
json.dump({"summary": rows, "paired_auroc_differences": comp}, open(OUT / "summary_v3.json", "w"), indent=1)
f3 = lambda v: "  –  " if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.3f}"
print(f"{'config':34s} folds  vidAUROC [95% CI]        fold mean±sd   balAcc  frAUC-clips  top1 hit (chance)  topk hit (chance)")
for r in rows:
    print(f"{r['config']:34s} {r['n_folds']}  {f3(r['video_auroc'])} [{f3(r['auroc_ci_lo'])}-{f3(r['auroc_ci_hi'])}]  "
          f"{f3(r['fold_auroc_mean'])}±{f3(r['fold_auroc_std'])}  {f3(r['video_balanced_acc'])}  {f3(r.get('frame_auroc_in_clips'))}       "
          f"{f3(r.get('patch_top1_hit'))} ({f3(r.get('chance_top1'))})   {f3(r.get('patch_topk_hit'))} ({f3(r.get('chance_topk'))})")
print("paired AUROC differences (a - b) [95% bootstrap CI]:")
for k, v in comp.items():
    if v: print(f"  {k:50s} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
