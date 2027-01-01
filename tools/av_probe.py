"""Diagnostic 1, CPU only: how well do audio and video alone predict the sentiment sign on these MOSI features?
A probe is a lower bound on what the features hold; the dedicated audio-visual MulT is the stronger check.

Features: each modality's mean and SD over time, standardised with train statistics. Probes are fitted on train clips
with non-zero labels, with the hyperparameter picked by valid AUROC (valid and test label balance differ), and
scored on test like tools/eval_upstream_ckpt.py: zero labels excluded, positive = label > 0.
  logreg  logistic regression with balanced class weights, so the train prior does not set the threshold
  knn     k-nearest-neighbour vote (odd k, no ties)
Feature sets: av, v, a (text-absent cases 0, 3, 4) and the references l, lav.
Per cell: test Acc-2, fraction predicted positive, AUROC with a bootstrap 95% CI. A text-absent Acc-2 needs about
61.6% to beat always predicting the larger test class (57.77%, binomial 95%).
  python tools/av_probe.py --data D/mosi_data.pkl --out OUT.json
"""
import argparse, json, pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
raw = pickle.load(open(a.data, "rb"))  # the MulT dataset pickle, loaded as MOSIData loads it
KEY = {"l": "text", "a": "audio", "v": "vision"}
SPLITS = ("train", "valid", "test")

def pooled(s, m):
    x = raw[s][KEY[m]].astype(np.float64)
    x[np.isneginf(x)] = 0  # as MOSIData does for audio
    return np.concatenate([x.mean(1), x.std(1)], 1)

Y = {s: raw[s]["labels"].reshape(-1) for s in SPLITS}
NZ = {s: Y[s] != 0 for s in SPLITS}
T = {s: Y[s][NZ[s]] > 0 for s in SPLITS}
GRID = {"logreg": [1e-3, 1e-2, 1e-1, 1, 10], "knn": [5, 11, 25, 51]}
make = lambda kind, h: (LogisticRegression(C=h, class_weight="balanced", max_iter=5000) if kind == "logreg"
                        else KNeighborsClassifier(n_neighbors=h))
rng = np.random.default_rng(0)
boot = [rng.integers(0, len(T["test"]), len(T["test"])) for _ in range(2000)]

res = {"label_pos_frac": {s: float(T[s].mean()) for s in SPLITS}, "cells": {}}
res["test_larger_class_acc"] = float(max(T["test"].mean(), 1 - T["test"].mean()))
res["test_acc_of_train_majority"] = float((T["test"] == (T["train"].mean() > 0.5)).mean())
print(f"positive share  train {T['train'].mean():.4f}  valid {T['valid'].mean():.4f}  test {T['test'].mean():.4f}")
print(f"{'set':<5}{'probe':<8}{'hyper':>7}{'Acc-2':>8}{'pos':>7}{'AUROC':>8}  95% CI")
for obs in ("av", "v", "a", "l", "lav"):
    F = {s: np.concatenate([pooled(s, m) for m in obs], 1)[NZ[s]] for s in SPLITS}
    mu, sd = F["train"].mean(0), F["train"].std(0) + 1e-8
    F = {s: (f - mu) / sd for s, f in F.items()}
    for kind, grid in GRID.items():
        val = {h: roc_auc_score(T["valid"], make(kind, h).fit(F["train"], T["train"]).predict_proba(F["valid"])[:, 1]) for h in grid}
        h = max(grid, key=val.get)
        p = make(kind, h).fit(F["train"], T["train"]).predict_proba(F["test"])[:, 1]
        ci = np.percentile([roc_auc_score(T["test"][b], p[b]) for b in boot], [2.5, 97.5])
        r = {"hyper": h, "valid_auroc": val[h], "acc2": float(((p > 0.5) == T["test"]).mean()),
             "pos_frac": float((p > 0.5).mean()), "auroc": float(roc_auc_score(T["test"], p)), "auroc_ci": ci.tolist()}
        res["cells"][f"{obs}_{kind}"] = r
        print(f"{obs:<5}{kind:<8}{h:>7g}{r['acc2']:>8.4f}{r['pos_frac']:>7.3f}{r['auroc']:>8.4f}  [{ci[0]:.3f}, {ci[1]:.3f}]")
print(f"test: larger class {res['test_larger_class_acc']:.4f}, train-majority constant {res['test_acc_of_train_majority']:.4f}")
json.dump(res, open(a.out, "w"), indent=1)
