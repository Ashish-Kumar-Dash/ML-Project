# Session 3 notebook outputs, 1 Jan 2027 (copied from the notebook)

These outputs were printed in the Kaggle notebook and pasted back. The raw files behind them are in `r3_part2.tgz` and `marg_out.tgz`, which have not come back yet: `av_probe.json`, `dump_s2/`, `dump_r3/`, `guard/json/` and `marg_*.json`. Once they're here, the raw files replace this page as the evidence. `python tools/analyze_dumps.py dump_r3 dump_s2` regenerates tables 4 and 5.

- Environment: Kaggle T4 x2. Part 1 ran on the first T4. The guard run, part 2 and the dumps ran on the second T4. The prediction-averaging run (`tools/verify_marginalise.py`) ran on the first T4 of the same notebook.
- Code: main at `da3e6b2` for `tools/av_probe.py` and `tools/dump_preds.py`; `tools/verify_marginalise.py` at `6ed659c`.
- Checkpoints dumped:
  - `ckpt.tgz`, session 2: released P, R and E, plus bypass E, seeds 1–5.
  - `r3_part1_ckpt.tgz`, this session: all four P arms plus D released, seeds 1–5.

## 1. Live prediction check, released_P_s2, audio-only case (c4), test

This cell settled why `summarize.py` counted no constant cells. The cause was float32 rounding, fixed in `8ea2c32`.

```
pass 0: acc2 0.4223  pred>0 656/656  label>0 277  min 0.077426  max 0.375887
pass 1: acc2 0.4223  pred>0 656/656  label>0 277  min 0.077426  max 0.375887
```

## 2. Guard run on the second T4: released P seed 1, retrained

```
{"shipped_valid_random": 0.7037037037037037, "test_random": 0.676829268292683} six-case mean: 0.6371951219512195
MATCH   (every runs.csv column equal to session 2's released,P,1 row)
```

## 3. Audio-video probe (`tools/av_probe.py`), test split, 656 clips with non-zero labels

```
positive share  train 0.5516  valid 0.5741  test 0.4223
set  probe     hyper   Acc-2    pos   AUROC  95% CI
av   logreg     0.01  0.5686  0.646  0.6589  [0.614, 0.699]
av   knn          51  0.5000  0.776  0.5810  [0.537, 0.624]
v    logreg     0.01  0.5274  0.700  0.6161  [0.571, 0.658]
v    knn           5  0.5473  0.576  0.5766  [0.534, 0.619]
a    logreg       10  0.5808  0.555  0.6157  [0.572, 0.657]
a    knn          25  0.5442  0.701  0.5815  [0.538, 0.622]
l    logreg     0.01  0.7561  0.438  0.8075  [0.771, 0.842]
l    knn          51  0.6159  0.584  0.6795  [0.638, 0.719]
lav  logreg     0.01  0.7409  0.483  0.8210  [0.788, 0.854]
lav  knn          51  0.6067  0.648  0.6906  [0.650, 0.732]
test: larger class 0.5777, train-majority constant 0.4223
```

## 4. Dump check and forced per-case Acc-2, valid and test (5 seeds per group)

Each dump's test six-case mean was compared with `session1/runs.csv` and `session2/runs.csv`. All 40 runs that appear there are equal to 4 decimals. The 5 D runs have no earlier reference.

```
                              {a}    {v}    {t}  {a,v}  {a,t}  {v,t} |    six     TA     TP
paper MPLMM                 62.71  63.12  80.12  65.02  80.76  81.12 |  72.14  63.62  80.67
paper MD                    48.79  49.66  79.36  52.33  79.59  80.51 |  65.04  50.26  79.82
D released valid (n=5)      57.50  56.85  76.85  57.96  76.67  78.15 |  67.33  57.44  77.22
D released test (n=5)       43.96  48.57  77.99  47.68  78.11  78.05 |  62.39  46.74  78.05
                          test AUROC  a 0.563  v 0.588  av 0.601
E bypass valid (n=5)        53.61  57.96  78.06  57.41  78.33  79.63 |  67.50  56.33  78.67
E bypass test (n=5)         47.47  48.26  78.05  48.69  78.14  77.90 |  63.08  48.14  78.03
                          test AUROC  a 0.573  v 0.578  av 0.586
E released valid (n=5)      56.11  56.20  79.63  58.24  78.15  78.89 |  67.87  56.85  78.89
E released test (n=5)       51.65  51.62  78.51  51.74  78.51  77.80 |  64.97  51.67  78.27
                          test AUROC  a 0.599  v 0.598  av 0.605
P bypass valid (n=5)        57.41  57.22  75.00  57.31  75.46  77.22 |  66.60  57.31  75.90
P bypass test (n=5)         42.44  44.60  77.68  44.76  77.93  76.89 |  60.72  43.93  77.50
                          test AUROC  a 0.494  v 0.565  av 0.560
P pool valid (n=5)          57.59  58.06  77.04  57.31  77.04  78.24 |  67.55  57.65  77.44
P pool test (n=5)           44.02  46.80  77.10  47.38  77.90  76.95 |  61.69  46.07  77.32
                          test AUROC  a 0.548  v 0.585  av 0.586
P released valid (n=5)      57.22  57.50  76.67  58.98  76.02  76.76 |  67.19  57.90  76.48
P released test (n=5)       42.32  46.01  76.52  46.34  76.34  76.13 |  60.61  44.89  76.33
                          test AUROC  a 0.534  v 0.594  av 0.605
P repair_mtp valid (n=5)    57.50  57.69  74.91  56.48  74.17  76.20 |  66.16  57.22  75.09
P repair_mtp test (n=5)     42.77  46.86  76.13  46.59  75.85  76.43 |  60.77  45.41  76.14
                          test AUROC  a 0.545  v 0.570  av 0.559
R released valid (n=5)      53.89  57.41  76.30  58.24  76.76  77.50 |  66.68  56.51  76.85
R released test (n=5)       45.70  47.01  76.59  48.72  76.83  77.47 |  62.05  47.14  76.96
                          test AUROC  a 0.549  v 0.597  av 0.610
valid: 216 clips, always-positive scores 57.41
test: 656 clips, always-positive scores 42.23
```

The paper rows are MPLMM's Table 1, MOSI, checked against the PDF. TA is the mean of the text-absent cases ({a}, {v}, {a,v}); TP is the mean of the text-present cases.

## 5. Text-absent test Acc-2 under different thresholds, and the code's own score

- "balance known": the threshold calls 42.23% of clips positive, the test share.
- "best threshold": picked on the test labels themselves. It's an upper bound, not a method.

```
text-absent, test    as is  balance known  best threshold
D released           46.74          57.15           60.06
E bypass             48.14          56.89           59.52
E released           51.67          58.50           60.47
P bypass             43.93          53.50           58.29
P pool               46.07          56.06           59.65
P released           44.89          56.18           59.94
P repair_mtp         45.41          55.22           58.36
R released           47.14          56.69           59.96
D released valid: complete case 78.06; 0.6 x six-case + 0.4 x complete = 71.62 (code's own score was 72.87)
```

## 6. Prediction-averaging run (in progress when copied)

It takes 316 s per checkpoint on a T4 (bypass_E_s3). Early log lines for bypass_E_s3, test: generator 0.4863 / 0.4985 / 0.5274 against `mi_knn_vote_K11` 0.5198 / 0.5122 / 0.5686 for cases 0 / 3 / 4. On validation the vote scored lower than the generator. This is one checkpoint; the full results are in `marg_s2.json`, `marg_r3.json` and `marg_p2.json`.
