# Running the reproduction grid on Kaggle

Everything uses upstream `third_party/MPLMM` (c6f8d18) unmodified; `kaggle/run_upstream.py` adds runtime shims and one optional arm.
Smoke-tested on CPU with synthetic data only. No real run has been made yet.

Cells (one notebook, GPU on, Internet on). Use one GPU type for the whole study and record it in `out/env.txt`.

1. Setup
```
!git clone -b fix/evidence-and-kaggle-grid --recurse-submodules https://github.com/Ashish-Kumar-Dash/ML-Project /kaggle/working/repo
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
3. Backbone (MOSEI pretraining, README command; 40 epochs, seed 666 default). Save the result as a Kaggle Dataset so later sessions reuse the same file.
```
!python kaggle/run_upstream.py --arm released -- --dataset mosei --data_path /kaggle/working/data/mosei_senti_data.pkl --drop_rate 0 --name /kaggle/working/out/mosei.pt > /kaggle/working/out/pretrain.log 2>&1
!sha256sum /kaggle/working/out/mosei.pt
```
4. Timing trial (one run per arm), then the grid
```
!python kaggle/run_grid.py --data /kaggle/working/data/mosi_data.pkl --backbone /kaggle/working/out/mosei.pt --out /kaggle/working/out --seeds 1
!python kaggle/run_grid.py --data /kaggle/working/data/mosi_data.pkl --backbone /kaggle/working/out/mosei.pt --out /kaggle/working/out --seeds 1 2 3 4 5
!python kaggle/summarize.py /kaggle/working/out
```
Add `--exp configs` for the README (40 epoch) and 200-epoch (old 67.51) settings. Reruns skip finished runs.
