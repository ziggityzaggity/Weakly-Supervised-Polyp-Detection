import csv, numpy as np, torch, torch.nn.functional as F, warnings; warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
rows = [r for r in csv.DictReader(open("/student/wuhungma/CSC413/polyp-features/split_v3_fold0.csv")) if r["source"] == "LDPolypVideo-presence"]
T, S, M, y, fold = [], [], [], [], []
for r in rows:
    c = torch.load(f"/student/wuhungma/CSC413/polyp-features/cls_features/{r['video']}.pt")["cls"].float()
    T.append(len(c)); S.append(F.cosine_similarity(c[1:], c[:-1]).mean().item()); M.append(c.mean(0).numpy())
    y.append(int(r["label"])); fold.append(int(r["fold"]))
T, S, M, y, fold = map(np.array, (T, S, M, y, fold))
print(f"n={len(y)} positives={y.sum()}  length median pos {np.median(T[y==1]):.0f} neg {np.median(T[y==0]):.0f}")
print(f"length-only AUROC {roc_auc_score(y, T):.3f}   frame-similarity-only AUROC {roc_auc_score(y, S):.3f}")
oof = np.zeros(len(y))
for k in range(5):
    tr = fold != k
    oof[~tr] = LogisticRegression(max_iter=5000, class_weight="balanced").fit(M[tr], y[tr]).decision_function(M[~tr])
print(f"linear probe on mean CLS, 5-fold out-of-fold AUROC {roc_auc_score(y, oof):.3f}")
