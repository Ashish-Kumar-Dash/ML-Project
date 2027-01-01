"""Dump every clip's prediction under each forced missing case, so threshold, AUROC, gating and seed-ensemble checks
run on CPU from saved outputs. Same loader and forward pass as tools/eval_upstream_ckpt.py's forced test scoring.

One OUT/<ckpt stem>.npz per checkpoint, in dataset order, zero labels included:
  {split}_c{code}  predictions, float32, for split in train/valid/test and forced code 0-6 (6 = complete)
  {split}_y        labels
Prints the test six-case mean Acc-2 from the dump, to compare with the checkpoint's JSON. Resumable: checkpoints that
already have an .npz are skipped. Use a separate OUT per archive: run tags repeat across sessions.
  python tools/dump_preds.py --data D/mosi_data.pkl --out OUT --ckpts C1.pt C2.pt ...
"""
import argparse, os, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lenmod.compat  # noqa: F401  (puts upstream on sys.path, torch.load weights_only=False)
from torch.utils.data import DataLoader
from lenmod.trainer import evaluate
from src.mosidata import MOSIData

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--ckpts", nargs="+", required=True)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
loaders = {s: DataLoader(MOSIData(a.data, split_type=s), batch_size=128, shuffle=False) for s in ("train", "valid", "test")}

for ck in a.ckpts:
    f = out / f"{Path(ck).stem}.npz"
    if f.exists(): print("skip", f.name); continue
    model = torch.load(ck, map_location=dev); model.eval()  # our own full-module checkpoints
    d, acc = {}, []
    for s, dl in loaders.items():
        for code in range(7):
            _, m, p, t = evaluate(model, dl, forced_missing_code=code)
            d[f"{s}_c{code}"] = p.reshape(-1).cpu().numpy()
            if s == "test" and code < 6: acc.append(m["acc2"])
        d[f"{s}_y"] = t.reshape(-1).cpu().numpy()
    part = out / f"{f.stem}.part.npz"
    np.savez(part, **d); os.replace(part, f)  # a killed run leaves no half-written .npz to skip on resume
    print(f"{f.name}  test six-case mean {np.mean(acc):.4f}", flush=True)
