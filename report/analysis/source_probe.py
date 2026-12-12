"""Is the data source visible in frames without any polyp? Linear probes on per-frame CLS (1 fps)."""
import sys, csv, numpy as np, torch
sys.path.insert(0, "/student/wuhungma/CSC413/Weakly-Supervised-Polyp-Detection")
from data.loader import VideoFeatureDataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
SPLIT = "/student/wuhungma/CSC413/polyp-features/split_v2.csv"
FD = "/student/wuhungma/CSC413/polyp-features/cls_features"; ANN = "/student/wuhungma/CSC413/frame_annotations"
def frames(split):
    ds = VideoFeatureDataset(SPLIT, FD, split, ann_dir=ANN, load_patches=False)
    out = {"clip_polyp": [], "clip_nopolyp": [], "presence_neg": [], "hk_neg": []}
    for i in range(len(ds)):
        s = ds[i]; c = s["cls"].numpy(); src = s["source"]
        if src == "LDPolypVideo-labelled":
            y = s["frame_labels"].numpy()
            out["clip_polyp"].append(c[y == 1]); out["clip_nopolyp"].append(c[y == 0])
        elif src == "LDPolypVideo-presence":
            out["presence_neg"].append(c[:: max(1, len(c) // 40)])   # up to ~40 frames per video
        else:
            out["hk_neg"].append(c[:: max(1, len(c) // 40)])
    return {k: np.concatenate(v) for k, v in out.items()}
tr, te = frames("train"), frames("test")
print({k: len(v) for k, v in tr.items()}, {k: len(v) for k, v in te.items()})
def probe(a, b, name):
    X = np.concatenate([tr[a], tr[b]]); y = np.r_[np.ones(len(tr[a])), np.zeros(len(tr[b]))]
    clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0).fit(X, y)
    Xt = np.concatenate([te[a], te[b]]); yt = np.r_[np.ones(len(te[a])), np.zeros(len(te[b]))]
    print(f"{name:55s} test AUROC {roc_auc_score(yt, clf.decision_function(Xt)):.3f}")
probe("clip_nopolyp", "presence_neg", "SOURCE: polyp-free clip frames vs presence-negative frames")
probe("clip_nopolyp", "hk_neg",       "SOURCE: polyp-free clip frames vs HyperKvasir frames")
probe("clip_polyp", "clip_nopolyp",   "SIGNAL: polyp vs polyp-free frames, both inside clips")
probe("clip_polyp", "presence_neg",   "MIXED: polyp clip frames vs presence-negative frames")
