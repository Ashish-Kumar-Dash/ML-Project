"""Score an upstream-loop checkpoint under every protocol we compare, from the same weights.

  shipped_valid_random  upstream line 160 as shipped: validation split, random missing case per sample
  test_random           test split, random missing case per sample (what the split fix alone gives)
  test_forced           test split, each of the 6 missing cases forced on every sample (paper's table);
                        'mean' is the six-case mean Acc-2 (paper-comparable)
Also reports the accuracy of always predicting the larger class, per split (binary, zero labels excluded), and per
forced test case the fraction of clips predicted positive ('pred_pos_frac'; 0 or 1 = a constant prediction).
Usage: python tools/eval_upstream_ckpt.py --ckpt C --data_path D --out J [--drop_rate 0.7] [--seed 0]
"""
import argparse, json, random, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lenmod.compat  # noqa: F401  (puts upstream on sys.path, torch.load weights_only=False)
from torch.utils.data import DataLoader
from lenmod.trainer import evaluate, eval_cases
from src.mosidata import MOSIData

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--data_path", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--drop_rate", type=float, default=0.7)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

model = torch.load(a.ckpt)
model.eval()

def random_mask(split):
    random.seed(a.seed); np.random.seed(a.seed)
    ds = MOSIData(a.data_path, split_type=split, drop_rate=a.drop_rate)
    _, m, _, _ = evaluate(model, DataLoader(ds, batch_size=128, shuffle=False))
    return m["acc2"]

def majority(split):
    y = MOSIData(a.data_path, split_type=split).labels.reshape(-1).numpy()
    y = y[y != 0]
    return float(max((y > 0).mean(), (y < 0).mean()))

cases = eval_cases(model, a.data_path, split="test", quiet=True)
test_loader = DataLoader(MOSIData(a.data_path, split_type="test"), batch_size=128, shuffle=False)
pred_pos = {}
for code in range(7):  # same clips and threshold as acc2: zero labels excluded, positive = pred > 0
    _, _, p, t = evaluate(model, test_loader, forced_missing_code=code)
    p, t = p.reshape(-1), t.reshape(-1)
    pred_pos[str(code)] = float((p[t != 0] > 0).float().mean())
res = {
    "ckpt": a.ckpt, "drop_rate": a.drop_rate, "mask_seed": a.seed,
    "shipped_valid_random": random_mask("valid"),
    "test_random": random_mask("test"),
    "test_forced": {"per_case": {str(k): v["acc2"] for k, v in cases["cases"].items()},
                    "mean": cases["mean_0_to_5"]["acc2"], "complete": cases["complete_data"]["acc2"],
                    "pred_pos_frac": pred_pos},
    "majority_class_acc": {"valid": majority("valid"), "test": majority("test")},
}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps({k: res[k] for k in ("shipped_valid_random", "test_random")}), "six-case mean:", res["test_forced"]["mean"])
