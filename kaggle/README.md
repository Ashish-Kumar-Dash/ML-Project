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
