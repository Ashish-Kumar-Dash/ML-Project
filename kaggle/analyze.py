"""Exact permutation tests and text-absent collapse counts from results/kaggle_t4/runs.csv (stdlib only)."""
import csv, itertools, statistics as st, sys
from collections import defaultdict
rows = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "results/kaggle_t4/runs.csv")))
g = defaultdict(list)
for r in rows: g[(r["cfg"], r["arm"])].append(r)
def perm_p(a, b):
    pool, n, obs = a + b, len(a), abs(st.mean(a) - st.mean(b)); ge = tot = 0
    for idx in itertools.combinations(range(len(pool)), n):
        x = [pool[i] for i in idx]; y = [pool[i] for i in range(len(pool)) if i not in idx]
        tot += 1; ge += abs(st.mean(x) - st.mean(y)) >= obs - 1e-12
    return ge / tot
def flip_p(d):  # exact paired sign-flip test over seeds
    obs = abs(st.mean(d))
    return sum(abs(st.mean([s * x for s, x in zip(sg, d)])) >= obs - 1e-12 for sg in itertools.product((1, -1), repeat=len(d))) / 2 ** len(d)
def paired(a, b):  # seed -> value dicts
    return flip_p([a[k] - b[k] for k in sorted(a.keys() & b.keys())])
MIN = 0.4223  # accuracy of a constant prediction of the less common test class (686-sample split, zeros excluded)
for cfg in sorted({c for c, _ in g}):
    base = g.get((cfg, "released"))
    print(f"\n== config {cfg}: six-case forced mean Acc-2 (%), exact p vs released, unpaired / paired by seed")
    for (c, arm), rs in sorted(g.items()):
        if c != cfg: continue
        six = [100 * float(r["six"]) for r in rs]
        absent = [100 * st.mean(float(r[k]) for k in ("c0", "c3", "c4")) for r in rs]
        cells = [float(r[k]) for r in rs for k in ("c0", "c3", "c4")]
        const = sum(abs(x - MIN) < 5e-5 for x in cells)
        p = "" if arm == "released" or not base else (f"  p={perm_p(six, [100*float(r['six']) for r in base]):.3f}"
            f"  paired p={paired({r['seed']: 100*float(r['six']) for r in rs}, {r['seed']: 100*float(r['six']) for r in base}):.4f}")
        print(f"{arm:<11} n={len(rs)} six={st.mean(six):5.2f}+-{st.stdev(six):4.2f}  text-absent={st.mean(absent):5.2f}  "
              f"cells at constant-minority 42.23%: {const}/{len(cells)}{p}")
print("\n== same arm, config vs P: six-case forced mean Acc-2 (%), exact p unpaired / paired by seed")
for (cfg, arm), rs in sorted(g.items()):
    base = {r["seed"]: 100 * float(r["six"]) for r in g.get(("P", arm), [])}
    if cfg == "P" or not base: continue
    cur = {r["seed"]: 100 * float(r["six"]) for r in rs}; seeds = sorted(cur.keys() & base.keys())
    print(f"{arm:<11} {cfg} vs P: {st.mean(cur.values()):5.2f} vs {st.mean(base.values()):5.2f}  "
          f"p={perm_p(list(cur.values()), list(base.values())):.4f}  paired p={paired(cur, base):.4f} ({len(seeds)} pairs)")
