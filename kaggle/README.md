# Running the reproduction grid on Kaggle

Everything uses upstream `third_party/MPLMM` (c6f8d18) unmodified; `kaggle/run_upstream.py` adds runtime shims and one optional arm.
Results from these steps: `results/kaggle_t4/` (Tesla T4, December 2026).

Cells (one notebook, GPU on, Internet on). Use one GPU type for the whole study and record it in `out/env.txt`.
A Kaggle restart wipes `/kaggle/working`: download `mosei.pt` and the tarball from step 6 as soon as they exist. Don't press "Save Version" during a run (it re-executes the notebook).

1. Setup
```
!git clone --recurse-submodules https://github.com/Ashish-Kumar-Dash/ML-Project /kaggle/working/repo
%cd /kaggle/working/repo
!git -C third_party/MPLMM rev-parse HEAD   # must print c6f8d18e9222bd65165a3214820201dc51a35f19
!pip -q install h5py
import os; os.environ["CUDA_VISIBLE_DEVICES"] = "0"
!mkdir -p /kaggle/working/out && (nvidia-smi -L; python -V; pip freeze | grep -i -E "^(torch|torchvision|numpy|scikit-learn|h5py)==") > /kaggle/working/out/env.txt; cat /kaggle/working/out/env.txt
```
2. Data (about 3.5 GB download, Dropbox link from docs/PROVENANCE.md)
```
!mkdir -p /kaggle/working/data && cd /kaggle/working/data && wget -q -O a.zip "https://www.dropbox.com/sh/hyzpgx1hp9nj37s/AADfY2s7gD_MkR76m03KS0K1a/Archive.zip?dl=1" && unzip -j -o a.zip mosi_data.pkl mosei_senti_data.pkl && rm a.zip
!cd /kaggle/working/data && grep -E " (mosi_data|mosei_senti_data).pkl" /kaggle/working/repo/data/SHA256SUMS | sha256sum -c -
```
3. Backbone (MOSEI pretraining, README command; 40 epochs, seed 666 default; about 16 min on T4). Compare the hash and final `Accuracy` line with `docs/PROVENANCE.md`, then download `mosei.pt`.
```
!python kaggle/run_upstream.py --arm released -- --dataset mosei --data_path /kaggle/working/data/mosei_senti_data.pkl --drop_rate 0 --name /kaggle/working/out/mosei.pt > /kaggle/working/out/pretrain.log 2>&1
!tail -n 3 /kaggle/working/out/pretrain.log; ls -l /kaggle/working/out/mosei.pt; sha256sum /kaggle/working/out/mosei.pt
```
4. Grid, in the background (`!cmd &` is refused by Kaggle). Reruns skip runs whose JSON exists, so after an interruption launch the same command again.
```python
import subprocess
a = "python kaggle/run_grid.py --data /kaggle/working/data/mosi_data.pkl --backbone /kaggle/working/out/mosei.pt --out /kaggle/working/out"
p = subprocess.Popen(f"cd /kaggle/working/repo && export CUDA_VISIBLE_DEVICES=0 && {a} --exp main", shell=True, start_new_session=True,
                     stdout=open("/kaggle/working/out/grid.log", "w"), stderr=subprocess.STDOUT)
print(p.pid)
```
Replace `--exp main` with:
- `--exp main` : P x all four arms (20 runs, about 3.5 min each)
- `--exp configs` : released x {R, E} (R about 4 min, E about 21 min per run)
- `--exp main --cfg E --arms released bypass` : the generator bypass at 200 epochs
- add `--seeds 1` for a one-seed trial

Progress: `!grep -E "^(train|skip)|six-case" /kaggle/working/out/grid.log | tail -4` and `print(p.poll())` (None = still running, 0 = done).

5. Results
```
!python kaggle/summarize.py /kaggle/working/out          # mean +- SD per config and arm
!python kaggle/summarize.py /kaggle/working/out --csv    # one row per run, results/kaggle_t4/runs.csv format
```
6. Back up (then download `grid_all.tgz`)
```
!cd /kaggle/working/out && tar czf grid_all.tgz json logs env.txt *.log && ls -l grid_all.tgz
```
Locally: unpack into `results/kaggle_t4/sessionN/`, regenerate its `runs.csv` with `summarize.py --csv`, add the new rows to `results/kaggle_t4/runs.csv`, run `python kaggle/analyze.py`.

## Round 3 (January 2027): the follow-up runs

Steps 1 and 2 as above. Then skip step 3: reuse the session-2 backbone, so every run shares one backbone file. Upload `pretrained/mosei_kaggle_t4.pt` as a private Kaggle dataset, attach it to the notebook, and check its hash. Adjust the path below if the dataset name differs.
```
BB = "/kaggle/input/mplmm-backbone/mosei_kaggle_t4.pt"
!sha256sum {BB}   # must print c6533624bc2d76f252c21ceb4da63746bf26a630d9f4bdb3472ca28e92b5baa0
```
Give each block its own `--out`, because run tags don't encode the dataset or the backbone. Launch the blocks with the Popen cell from step 4, and chain several with `&&`. Times are T4 estimates.

| block | command (after `python kaggle/run_grid.py --backbone {BB}`) | runs | time |
|---|---|---|---|
| A. backbone on MOSEI test, all modalities | not a grid run: `python tools/eval_upstream_ckpt.py --ckpt {BB} --data_path D/mosei_senti_data.pkl --drop_rate 0 --out /kaggle/working/r3/backbone_mosei.json` | 1 | minutes |
| B. P, all four arms, rescored with prediction fractions | `--data D/mosi_data.pkl --out /kaggle/working/r3/mosi --exp main --cfg P` | 20 | ~70 min |
| C. 200 epochs, seeds 6 to 10 | `--data D/mosi_data.pkl --out /kaggle/working/r3/mosi --exp main --cfg E --arms released bypass --seeds 6 7 8 9 10` | 10 | ~3.5 h |
| D. main.py defaults (missing rate 0.6) | `--data D/mosi_data.pkl --out /kaggle/working/r3/mosi --exp main --cfg D --arms released` | 5 | ~20 min |
| E. two more backbones | pretrain as in step 3 with `--seed 2` and `--seed 3` (names `mosei_bb2.pt`, `mosei_bb3.pt`), then for each `--backbone .../mosei_bbN.pt --data D/mosi_data.pkl --out /kaggle/working/r3/bbN --exp main --cfg P --arms released`, and the same with `--cfg E` | 2 x 10 | ~4.5 h |
| F. MOSEI as the target | `--data D/mosei_senti_data.pkl --dataset mosei --out /kaggle/working/r3/mosei --exp main --cfg P --arms released bypass`; time `--seeds 1` first | 10 | unknown |
| G. repair and pool at 200 epochs | `--data D/mosi_data.pkl --out /kaggle/working/r3/mosi --exp main --cfg E --arms repair_mtp pool` | 10 | ~3.5 h |

D = `/kaggle/working/data`. As an example, here are blocks A, B, D and C in a single launch (about 5 h):
```python
import os, subprocess; os.makedirs("/kaggle/working/r3", exist_ok=True)
D = "/kaggle/working/data"
g = f"python kaggle/run_grid.py --backbone {BB} --data {D}/mosi_data.pkl --out /kaggle/working/r3/mosi --exp main"
cmd = (f"python tools/eval_upstream_ckpt.py --ckpt {BB} --data_path {D}/mosei_senti_data.pkl --drop_rate 0 --out /kaggle/working/r3/backbone_mosei.json"
       f" && {g} --cfg P && {g} --cfg D --arms released && {g} --cfg E --arms released bypass --seeds 6 7 8 9 10")
p = subprocess.Popen(f"cd /kaggle/working/repo && export CUDA_VISIBLE_DEVICES=0 && {cmd}", shell=True, start_new_session=True,
                     stdout=open("/kaggle/working/r3/grid.log", "w"), stderr=subprocess.STDOUT)
```

Checks:
- **A.** `shipped_valid_random` must equal the final `Accuracy` of the backbone's pretrain log, 0.7910863509749304 (both are the MOSEI validation split with all modalities present). `test_random` is the number to compare with published MulT results.
- **B.** The released P values must equal `results/kaggle_t4/session2/runs.csv` digit for digit, and the other three arms should equal `session1/runs.csv` (that session's backbone file differs but gave identical released results). This also restores raw JSON for those 15 runs. If they don't, the Kaggle environment has changed: record `env.txt` and report it. Don't mix the two sets of results.
- **Block E** uses its own backbones, so compare it with the main tables only as "backbone variance". Never pool it into them.
- `analyze.py`'s collapse level (`MIN = 0.4223`) and `summarize.py`'s "paper: 72.14" line apply to MOSI only.

Back up each `--out` folder as in step 6, with `json logs` plus `/kaggle/working/r3/backbone_mosei.json`. Unpack it locally into `results/kaggle_t4/session3/`.
