"""Print mean +- SD (n) per arm/config from the grid's json/ folder.  python kaggle/summarize.py OUT [--csv]
--csv prints one row per run instead, in the results/kaggle_t4/runs.csv format."""
import json, sys, statistics as st
from collections import defaultdict
from pathlib import Path
files = sorted(Path(sys.argv[1], "json").glob("*.json"))
if "--csv" in sys.argv:
    print("arm,cfg,seed,six,c0,c1,c2,c3,c4,c5,c6,test_random,shipped_valid")
    for f in files:
        arm, cfg, s = f.stem.rsplit("_", 2); d = json.load(open(f)); pc = d["test_forced"]["per_case"]
        print(",".join([arm, cfg, s[1:], f'{d["test_forced"]["mean"]:.4f}', *(f'{pc[str(k)]:.4f}' for k in range(7)),
                        f'{d["test_random"]:.4f}', f'{d["shipped_valid_random"]:.4f}']))
    sys.exit()
g = defaultdict(list)
for f in files:
    arm, cfg, _ = f.stem.rsplit("_", 2); d = json.load(open(f)); g[(cfg, arm)].append(d)
def ms(x): return f"{100*st.mean(x):6.2f} +- {100*(st.stdev(x) if len(x) > 1 else 0):4.2f}"
print(f"{'cfg arm':<22}{'n':>2} {'six-case forced':>16} {'test random':>14} {'shipped valid':>14} {'text-absent':>12} {'text-present':>13}")
for (cfg, arm), r in sorted(g.items()):
    pc = lambda d, ks: st.mean(d["test_forced"]["per_case"][k] for k in ks)
    print(f"{cfg+' '+arm:<22}{len(r):>2} {ms([d['test_forced']['mean'] for d in r]):>16} {ms([d['test_random'] for d in r]):>14} "
          f"{ms([d['shipped_valid_random'] for d in r]):>14} {100*st.mean(pc(d,'034') for d in r):>11.2f}% {100*st.mean(pc(d,'125') for d in r):>12.2f}%")
const = lambda v: min(v, 1 - v) < 1e-6  # a float32 mean of all-True can come out as 0.99999994, not 1.0
for (cfg, arm), r in sorted(g.items()):  # runs scored after Dec 2026 also record the fraction predicted positive per case
    pp = [d["test_forced"]["pred_pos_frac"] for d in r if "pred_pos_frac" in d["test_forced"]]
    if pp: print(f"{cfg} {arm}: constant-prediction cells (all clips one class), text-absent "
                 f"{sum(const(p[k]) for p in pp for k in '034')}/{3 * len(pp)}, text-present "
                 f"{sum(const(p[k]) for p in pp for k in '125')}/{3 * len(pp)}")
m = next(iter(g.values()))[0]["majority_class_acc"]["test"]
print(f"\nalways-larger-class accuracy on test: {100*m:.2f}%   (paper: 72.14 six-case mean)")
