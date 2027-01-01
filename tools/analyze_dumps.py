"""Tables from tools/dump_preds.py outputs (MOSI), per config and arm, mean over seeds:
  1. forced Acc-2 per case on valid and test, next to MPLMM's Table 1 (MOSI rows), with six-case, text-absent (TA)
     and text-present (TP) means; test AUROC of the raw text-absent outputs
  2. text-absent test Acc-2 as is, with the threshold set so the test positive share is called positive
     ('balance known'), and with the best threshold picked on test itself (an upper bound, not a method)
  3. the shipped score predicted from the forced valid cases: drop x six-case + (1 - drop) x complete, since the
     shipped scorer draws a random case 0-5 with probability drop and the complete case otherwise
Acc-2 as tools/eval_upstream_ckpt.py: zero labels excluded, positive = pred > 0.
  python tools/analyze_dumps.py DUMP_DIR [DUMP_DIR ...] [--out J]
A run in more than one folder is read once, from the first folder that has it.
"""
import argparse, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+"); ap.add_argument("--out")
a = ap.parse_args()
ORDER = [("{a}", 4), ("{v}", 3), ("{t}", 5), ("{a,v}", 0), ("{a,t}", 2), ("{v,t}", 1)]  # Table 1 columns -> case codes
PAPER = {"MPLMM": [62.71, 63.12, 80.12, 65.02, 80.76, 81.12], "MD": [48.79, 49.66, 79.36, 52.33, 79.59, 80.51]}
DROP = {"P": 0.7, "R": 0.7, "E": 0.7, "D": 0.6}  # kaggle/run_grid.py CFG
TA, TP = [0, 1, 3], [2, 4, 5]  # positions in ORDER

runs = {}
for d in a.dirs:
    for f in sorted(Path(d).glob("*.npz")):
        if not f.name.endswith(".part.npz"): runs.setdefault(f.stem, f)
by = defaultdict(list)
for tag, f in runs.items():
    arm, cfg, _ = tag.rsplit("_", 2); by[(cfg, arm)].append(np.load(f))

def acc(p, t): return 100 * float(((p > 0) == t).mean())
def at_share(p, t, share): return 100 * float(((p > np.quantile(p, 1 - share)) == t).mean())
def best(p, t):
    t = t[np.argsort(p)]
    neg_below = np.concatenate([[0], np.cumsum(~t)]); pos_above = t.sum() - np.concatenate([[0], np.cumsum(t)])
    return 100 * float((neg_below + pos_above).max() / len(t))

def cell(x, s, c):  # predictions and binary truth, zero labels excluded
    m = x[f"{s}_y"] != 0
    return x[f"{s}_c{c}"][m], x[f"{s}_y"][m] > 0

x0 = np.load(next(iter(runs.values())))
share = float(cell(x0, "test", 6)[1].mean())
res = {"positive_share": {s: float(cell(x0, s, 6)[1].mean()) for s in ("valid", "test")}, "groups": {}}
row = lambda name, v: print(f"{name:<26}" + "".join(f"{x:7.2f}" for x in v) +
                            f" |{np.mean(v):7.2f}{np.mean([v[i] for i in TA]):7.2f}{np.mean([v[i] for i in TP]):7.2f}")
print(f"{'':<26}" + "".join(f"{n:>7}" for n, _ in ORDER) + " |    six     TA     TP")
for k, v in PAPER.items(): row(f"paper {k}", v)
for (cfg, arm), xs in sorted(by.items()):
    g = {s: np.mean([[acc(*cell(x, s, c)) for _, c in ORDER] for x in xs], 0).tolist() for s in ("valid", "test")}
    g["auroc_test"] = dict(zip(("a", "v", "av"), np.mean([[roc_auc_score(t, p) for p, t in (cell(x, "test", c) for c in (4, 3, 0))] for x in xs], 0).tolist()))
    g["ta_test"] = dict(zip(("as_is", "balance_known", "best_threshold"), np.mean(
        [[np.mean([f(*cell(x, "test", c)) for c in (0, 3, 4)]) for f in (acc, lambda p, t: at_share(p, t, share), best)] for x in xs], 0).tolist()))
    g["valid_complete"] = float(np.mean([acc(*cell(x, "valid", 6)) for x in xs]))
    g["shipped_predicted"] = DROP[cfg] * float(np.mean(g["valid"])) + (1 - DROP[cfg]) * g["valid_complete"]
    g["n"] = len(xs); res["groups"][f"{cfg} {arm}"] = g
    for s in ("valid", "test"): row(f"{cfg} {arm} {s} (n={len(xs)})", g[s])
    print(f"{'':<26}test AUROC  a {g['auroc_test']['a']:.3f}  v {g['auroc_test']['v']:.3f}  av {g['auroc_test']['av']:.3f}")
print(f"\n{'text-absent, test':<18}{'as is':>8}{'balance known':>15}{'best threshold':>16}{'shipped predicted':>19}")
for k, g in res["groups"].items():
    print(f"{k:<18}" + "".join(f"{s:>{w}.2f}" for s, w in zip(g["ta_test"].values(), (8, 15, 16))) + f"{g['shipped_predicted']:>19.2f}")
print(f"positive share: valid {100 * res['positive_share']['valid']:.2f}, test {100 * share:.2f}")
if a.out: json.dump(res, open(a.out, "w"), indent=1)
