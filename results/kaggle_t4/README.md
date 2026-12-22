# Kaggle T4 runs: released MPLMM code, upstream training loop

Current reproduction evidence. Training is upstream `main.py` at c6f8d18, unmodified, run through `kaggle/run_upstream.py` (runtime shims for modern torch, plus the optional arm). Scoring is `tools/eval_upstream_ckpt.py`. Steps: `kaggle/README.md`.

| file | what it is |
|---|---|
| `runs.csv` | all runs, one row per run; input to `python kaggle/analyze.py` |
| `session1/runs.csv` | session 1: P x {released, repair_mtp, pool, bypass}, 5 seeds. Copied from the notebook output; the raw JSON was lost when Kaggle restarted |
| `session2/` | session 2, raw: `json/` (one result per run), `logs/` (training log per run; first line is the exact command), `env.txt`, `pretrain.log` (backbone), `grid_all.log` and `grid_bypassE.log` (grid drivers); `runs.csv` is regenerated from `json/` by `python kaggle/summarize.py results/kaggle_t4/session2 --csv` |

`runs.csv` = session 1 P rows + session 2 R and E rows (E: `released` and `bypass`). Session 2 reran P `released`; those 5 rows are identical to session 1's to the 4 decimals recorded, so they are not repeated.

Columns: `six` = six-case forced mean Acc-2 on the 686-sample test split (zeros excluded); `c0..c6` = per-case forced Acc-2 with upstream's missing codes (present modalities: c0 {a,v}, c1 {l,v}, c2 {l,a}, c3 {v}, c4 {a}, c5 {l}, c6 all; text-absent = c0, c3, c4; `six` averages c0..c5); `test_random` = test split, random missing case per sample; `shipped_valid` = what upstream prints (validation split, random missing case per sample).

Configs (batch 64, lr 1e-3, drop 0.7): P = paper text (30 epochs, `when` 10); R = README command / `main.py` defaults (40, 10); E = 200 epochs, `when` 30 (the settings listed for the old single 67.51% run, whose launch command was not recorded). Arms: `released` as shipped; `repair_mtp` re-initialises the zero missing-type prompt and its couplings with N(0, 0.02); `pool` replaces the 9 time-mixers with fixed average pooling; `bypass` makes the 9 time-mixers output zeros (generator removed).

## Results (5 seeds each; tests from `python kaggle/analyze.py`, means from full-precision JSON via `summarize.py`)

| cfg | arm | six-case | text-absent | text-present | test_random | shipped_valid |
|---|---|---|---|---|---|---|
| P | released | 60.61 ± 2.27 | 44.89 | 76.33 | 64.79 | 68.52 |
| P | repair_mtp | 60.77 ± 2.17 | 45.41 | 76.14 | 64.97 | 66.57 |
| P | pool | 61.69 ± 2.24 | 46.07 | 77.32 | 65.61 | 68.52 |
| P | bypass | 60.72 ± 1.28 | 43.93 | 77.50 | 65.61 | 67.50 |
| R | released | 62.05 ± 2.74 | 47.14 | 76.96 | 66.34 | 68.80 |
| E | released | 64.97 ± 1.46 | 51.67 | 78.27 | 69.60 | 70.09 |
| E | bypass | 63.08 ± 2.08 | 48.14 | 78.03 | 67.50 | 69.81 |
| paper | MPLMM | 72.14 | 63.62 | 80.67 | | |

- At P, no arm differs from `released` (exact permutation p = 0.905 repair_mtp, 0.460 pool, 0.960 bypass).
- At E, removing the generator (`bypass`) is 1.9 points lower than `released` (lower in 4 of 5 seeds; exact p = 0.15 unpaired, 0.125 paired by seed). The difference is in the text-absent cases (−3.5, paired p = 0.125); text-present is unchanged (−0.2). Not detectable with 5 seeds; an effect of a few points is not ruled out. Upstream's own printed metric (`shipped_valid`) shows only −0.3.
- E beats P in every seed (unpaired exact p = 0.0079, paired sign-flip p = 0.0625; both the minimum possible with 5 seeds).
- Always predicting the larger class scores 57.77% on test. A constant prediction of the smaller class scores 42.23%; text-absent cells at 42.23% (to the 4 decimals recorded): P released 3/15, bypass 8/15, pool 2/15, repair_mtp 2/15, R 3/15, E released 0/15, E bypass 2/15.

## Notes

- Environment (`session2/env.txt`): Tesla T4, pinned to one GPU with `CUDA_VISIBLE_DEVICES=0`; Python 3.13.16, torch 2.11.0+cu130, numpy 2.1.3, scikit-learn 1.6.1, h5py 3.14.0.
- Backbone: see `docs/PROVENANCE.md` (Kaggle T4 backbone). Re-pretrained in session 2 after the restart; different sha256, identical evaluation and identical P results, so functionally the same but not byte-identical.
- Upstream keeps only the best-validation-loss checkpoint (`src/train.py:154-156`). Best epochs from `session2/logs/`: P 30, 21, 22, 24, 30; R 35, 21, 40, 39, 30; E released 55, 152, 129, 136, 96; E bypass 55, 152, 195, 136, 50 (seeds 1-5). So R seeds 2 and 5 are the same checkpoint as P seeds 2 and 5, and at the paper's 30 epochs two of five seeds were still improving at the last epoch.
- Measured wall time per run on T4: P about 3.5 min, R about 4 min, E about 21 min (from the file times in the session-2 backup tarball).
- Not rerun in session 2, so without raw JSON: P `repair_mtp`, `pool`, `bypass` (session 1 CSV only).
