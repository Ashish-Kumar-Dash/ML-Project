"""Resumable grid: train with upstream main.py (via run_upstream.py), then score with eval_upstream_ckpt.py.

    python kaggle/run_grid.py --data D --backbone mosei.pt --out OUT [--exp main|configs|all] [--seeds 1 2 3 4 5]
                              [--cfg P|R|E|D] [--arms ...] [--dataset mosi|mosei]

Configs (all batch 64, lr 1e-3 = upstream defaults, when = patience):
  P  paper-stated: 30 epochs, drop 0.7, when 10      R  README command: 40 epochs, drop 0.7, when 10
  E  the old 67.51 setting: 200 epochs, drop 0.7, when 30   D  main.py defaults, no flags: 40 epochs, drop 0.6, when 10
exp main    : --cfg (default P) x --arms (default {released, repair_mtp, pool, bypass})
exp configs : released x {R, E}
A run is skipped if its result JSON exists, so an interrupted session can simply be restarted.
Run tags carry no dataset or backbone: use a separate --out for each data file and each backbone.
"""
import argparse, subprocess, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
CFG = {"P": (30, 10, 0.7), "R": (40, 10, 0.7), "E": (200, 30, 0.7), "D": (40, 10, 0.6)}
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--backbone", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--exp", default="main", choices=["main", "configs", "all"])
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
ap.add_argument("--arms", nargs="+", default=["released", "repair_mtp", "pool", "bypass"])
ap.add_argument("--cfg", default="P", choices=list(CFG), help="config for --exp main")
ap.add_argument("--dataset", default="mosi", choices=["mosi", "mosei"], help="target dataset (upstream --dataset)")
a = ap.parse_args()
out = Path(a.out); (out / "ckpt").mkdir(parents=True, exist_ok=True); (out / "logs").mkdir(exist_ok=True); (out / "json").mkdir(exist_ok=True)
jobs = []
if a.exp in ("main", "all"): jobs += [(arm, a.cfg, s) for arm in a.arms for s in a.seeds]
if a.exp in ("configs", "all"): jobs += [("released", c, s) for c in ("R", "E") for s in a.seeds]
for arm, cfg, seed in jobs:
    tag = f"{arm}_{cfg}_s{seed}"; res = out / "json" / f"{tag}.json"
    if res.exists(): print("skip", tag); continue
    ep, when, dr = CFG[cfg]; ck = out / "ckpt" / f"{tag}.pt"
    train = [sys.executable, str(REPO / "kaggle/run_upstream.py"), "--arm", arm, "--",
             "--pretrained_model", a.backbone, "--dataset", a.dataset, "--data_path", a.data,
             "--drop_rate", str(dr), "--num_epochs", str(ep), "--when", str(when),
             "--batch_size", "64", "--seed", str(seed), "--name", str(ck)]
    print("train", tag, flush=True)
    with open(out / "logs" / f"{tag}.log", "w") as lf:
        lf.write("CMD: " + " ".join(train) + "\n"); lf.flush()
        subprocess.run(train, stdout=lf, stderr=subprocess.STDOUT, check=True)
    subprocess.run([sys.executable, str(REPO / "tools/eval_upstream_ckpt.py"), "--ckpt", str(ck),
                    "--data_path", a.data, "--drop_rate", str(dr), "--out", str(res)], check=True)
