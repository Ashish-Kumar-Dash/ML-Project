"""Approach A check: does averaging predictions over real candidates fix MPLMM's text-absent collapse? Inference only.

For each text-absent forced case (0: a,v present; 3: v only; 4: a only) of each checkpoint:
  generator   released behaviour: forced missing code, the generator fills the missing modalities
  mi_knn      multiple imputation: fill the missing modalities from each of the K nearest training clips
              (Euclidean on time-pooled, train-standardised observed features), run complete mode (6),
              vote over the K signs ('vote') or threshold the mean output ('mean')
  mi_rand     the same with K random training clips (marginal, no conditioning)
  fa_knn      single imputation, MissRAG-style: fill with the MEAN of the same K neighbours' features, one pass
  knn_label   no model: vote of the K neighbours' training labels (the retrieval's information ceiling)
Missing modalities are always taken together from one training clip. Acc-2 as tools/eval_upstream_ckpt.py:
zero labels excluded, positive = pred > 0. Pick K on valid, report test. Also writes label balance per split.
Resumable: checkpoints already in OUT are skipped.

  python tools/verify_marginalise.py --data D/mosi_data.pkl --out OUT.json --ckpts C1.pt C2.pt ...
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "third_party/MPLMM")]  # repo root: pool/bypass checkpoints pickle lenmod.ablate classes
from src.mosidata import MOSIData

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--ckpts", nargs="+", required=True)
ap.add_argument("--ks", type=int, nargs="+", default=[5, 11, 25, 51], help="odd, so a vote never ties")
a = ap.parse_args()
KS, KMAX, CASES = a.ks, max(a.ks), {0: "av", 3: "v", 4: "a"}  # code -> observed modalities
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
D = {s: MOSIData(a.data, split_type=s) for s in ("train", "valid", "test")}
X = {s: {"l": d.text.float(), "a": d.audio.float(), "v": d.vision.float()} for s, d in D.items()}
Y = {s: d.labels.reshape(-1).numpy() for s, d in D.items()}

def acc2(pred, y):
    m = y != 0
    return float(((pred[m] > 0) == (y[m] > 0)).mean())

def score(pred, y):
    return {"acc2": acc2(pred, y), "pos_frac": float((pred[y != 0] > 0).mean())}

label_stats = {s: {"n_nonzero": int((y != 0).sum()), "pos_frac": float((y[y != 0] > 0).mean()),
                   "median": float(np.median(y)), "mean": float(y.mean())} for s, y in Y.items()}

pooled = {s: {m: X[s][m].mean(1).numpy() for m in "av"} for s in X}
mu = {m: pooled["train"][m].mean(0) for m in "av"}; sd = {m: pooled["train"][m].std(0) + 1e-8 for m in "av"}

def neighbours(split, obs):
    tr = np.concatenate([(pooled["train"][m] - mu[m]) / sd[m] for m in obs], 1)
    q = np.concatenate([(pooled[split][m] - mu[m]) / sd[m] for m in obs], 1)
    return np.argsort(((q[:, None, :] - tr[None, :, :]) ** 2).sum(-1), 1)[:, :KMAX]

rng = np.random.default_rng(0)
CAND = {(s, code, kind): neighbours(s, obs) if kind == "knn" else rng.integers(0, len(Y["train"]), (len(Y[s]), KMAX))
        for s in ("valid", "test") for code, obs in CASES.items() for kind in ("knn", "rand")}

@torch.no_grad()
def run(model, xs, mode, bs=512):
    """xs: callable(i, j) -> [l, a, v] batch for rows i:j; returns predictions as numpy."""
    n, out = len(xs.rows), []
    for i in range(0, n, bs):
        batch = [t.to(dev) for t in xs(i, min(i + bs, n))]
        out.append(model(*batch, [mode] * len(batch[0])).reshape(-1).cpu())
    return torch.cat(out).numpy()

class Inputs:
    """Observed modalities from query clips `rows` of `split`; missing ones from training clips `flat`."""
    def __init__(self, split, rows, obs="lav", flat=None, fill=None):
        self.split, self.rows, self.obs, self.flat, self.fill = split, rows, obs, flat, fill
    def __call__(self, i, j):
        q = self.rows[i:j]
        return [X[self.split][m][q] if m in self.obs else
                (self.fill[m][q] if self.fill is not None else X["train"][m][self.flat[i:j]]) for m in "lav"]

out = Path(a.out)
results = json.load(open(out)) if out.exists() else {"label_stats": label_stats, "ks": KS, "ckpts": {}}
for ck in a.ckpts:
    tag = Path(ck).stem
    if tag in results["ckpts"]: print("skip", tag); continue
    t0 = time.time()
    model = torch.load(ck, map_location=dev, weights_only=False)  # our own full-module checkpoints
    model.eval(); R = {}
    for s in ("valid", "test"):
        y, n = Y[s], len(Y[s]); allrows = np.arange(n)
        for code, obs in CASES.items():
            r = {"generator": score(run(model, Inputs(s, allrows), code), y)}
            for kind in ("knn", "rand"):
                C = CAND[(s, code, kind)]
                P = run(model, Inputs(s, np.repeat(allrows, KMAX), obs, flat=C.reshape(-1)), 6).reshape(n, KMAX)
                for k in KS:
                    r[f"mi_{kind}_vote_K{k}"] = score((P[:, :k] > 0).mean(1) - 0.5, y)
                    r[f"mi_{kind}_mean_K{k}"] = score(P[:, :k].mean(1), y)
            C = CAND[(s, code, "knn")]
            for k in KS:
                avg = {m: sum(X["train"][m][C[:, j]] for j in range(k)) / k for m in "lav" if m not in obs}
                r[f"fa_knn_K{k}"] = score(run(model, Inputs(s, allrows, obs, fill=avg), 6), y)
                r[f"knn_label_K{k}"] = score((Y["train"][C[:, :k]] > 0).mean(1) - 0.5, y)
            R[f"{s}_c{code}"] = r
            print(f"  {tag} {s} case {code}: generator {r['generator']['acc2']:.4f}  "
                  f"mi_knn_vote_K11 {r['mi_knn_vote_K11']['acc2'] if 'mi_knn_vote_K11' in r else float('nan'):.4f}", flush=True)
        R[f"{s}_c6"] = {"generator": score(run(model, Inputs(s, allrows), 6), y)}
    results["ckpts"][tag] = R
    json.dump(results, open(out, "w"), indent=1)
    print(f"{tag} done in {time.time() - t0:.0f}s", flush=True)
