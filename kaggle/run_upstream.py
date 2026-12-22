"""Run upstream MPLMM main.py without editing it, with runtime shims and one optional arm.

    python kaggle/run_upstream.py --arm released -- --dataset mosi --data_path D --name CKPT ...

Everything after `--` goes to upstream main.py unchanged. Arms (applied after PromptModel is built):
  released    nothing (upstream as shipped)
  repair_mtp  re-initialise missing_type_prompt, m_a, m_v, m_l to N(0, 0.02)
  pool        nine time-mixers -> fixed average pool (zero parameters)
  bypass      nine time-mixers -> zeros (generator removed; missing-signal prompt kept)
Shims (needed on current PyTorch, no effect on results): torch.load weights_only=False,
ReduceLROnPlateau(verbose=...) ignored. Set CUDA_VISIBLE_DEVICES=0 so DataParallel sees one GPU.
"""
import argparse, functools, runpy, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
UP = REPO / "third_party" / "MPLMM"
ap = argparse.ArgumentParser()
ap.add_argument("--arm", default="released", choices=["released", "repair_mtp", "pool", "bypass"])
own, rest = ap.parse_known_args()
rest = [a for a in rest if a != "--"]

import torch
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(UP))

_load = torch.load
torch.load = functools.wraps(_load)(lambda f, *a, **k: _load(f, *a, **{"weights_only": False, **k}))
_rlrop = torch.optim.lr_scheduler.ReduceLROnPlateau.__init__
def _rlrop_noverbose(self, *a, **k):
    k.pop("verbose", None)
    _rlrop(self, *a, **k)
torch.optim.lr_scheduler.ReduceLROnPlateau.__init__ = _rlrop_noverbose

if own.arm != "released":
    import src.model as M
    _init = M.PromptModel.__init__
    def _init_arm(self, hp):
        _init(self, hp)
        if own.arm == "repair_mtp":
            with torch.no_grad():
                for n in ("missing_type_prompt", "m_a", "m_v", "m_l"):
                    getattr(self, n).normal_(0.0, 0.02)
        else:
            from lenmod.ablate import swap_fixed_pool, swap_zero_mixers
            (swap_fixed_pool if own.arm == "pool" else swap_zero_mixers)(self)
        print(f"[run_upstream] arm={own.arm} applied", flush=True)
    M.PromptModel.__init__ = _init_arm

import os
os.chdir(UP)
sys.argv = ["main.py"] + rest
runpy.run_path("main.py", run_name="__main__")
