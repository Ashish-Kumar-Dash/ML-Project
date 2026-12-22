# Kaggle T4 runs (upstream training loop)

Produced by `kaggle/run_grid.py` (training via upstream `main.py` at c6f8d18, scoring via `tools/eval_upstream_ckpt.py`); steps in `kaggle/README.md`. Tests: `python kaggle/analyze.py`.

- `runs.csv`: one row per run. `six` = six-case forced mean Acc-2 on test; `c0..c6` = per-case forced Acc-2, missing code as in upstream / `lenmod/trainer.py` MODALITY_CASE_NAMES (present modalities: c0 {a,v}, c1 {l,v}, c2 {l,a}, c3 {v}, c4 {a}, c5 {l}, c6 all; text-absent = c0, c3, c4; `six` averages c0..c5); `test_random` = test split with random missing masks; `shipped_valid` = what upstream prints (validation split, random masks). P rows are from session 1, R and E rows from session 2.
- `runs_session2.csv`: raw output of session 2 (released arm, P/R/E). Its five P rows are identical to session 1's, to the 4 decimals recorded.
- Environment (session 1): Tesla T4 (pinned to one GPU), Python 3.13, torch 2.11.0+cu130, numpy 2.1.3, h5py 3.14.0.
- Backbone: MOSEI pretraining with the upstream README command (seed 666), rerun in each session because a Kaggle restart wiped session 1. sha256 differs between sessions (session 1 `06fca237ef261e5a696aa0a000272415b4f209fda570049b8653e38c41f2db11`, session 2 `c6533624bc2d76f252c21ceb4da63746bf26a630d9f4bdb3472ca28e92b5baa0`, both 4,614,123 bytes), but its final evaluation printed identical values (Accuracy 0.7910863509749304) and all P rows reproduced, so the weights are treated as functionally the same, not byte-identical.
- R seeds 2 and 5 equal P seeds 2 and 5 exactly: upstream saves only the best-validation-loss checkpoint (`src/train.py:154-156`), and for those seeds it fell within the first 30 epochs, which R and P share.
