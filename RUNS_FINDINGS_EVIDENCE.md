# Comprehensive Empirical Run Records & Evidence Ledger
## MPLMM Diagnostic Audit, Factorial Evaluation, and Length-Invariant Repair (CS550 / DSL-501)

*Repository: `ML-Project` | Workstation GPU: NVIDIA GeForce RTX 3060 (12 GiB VRAM); released-code reruns: Kaggle Tesla T4 ([`results/kaggle_t4/`](results/kaggle_t4/))*  
*Upstream Base: `zrguo/MPLMM` at commit `c6f8d18` (read-only submodule in `third_party/MPLMM`)*  
*Evaluation Metric: **Six-Case Forced Mean Acc-2** on the 686-sample CMU-MOSI test set (excluding complete data) unless explicitly specified.*  
*Statistical Precision: At $n = 686$, single-sample resolution is $0.146\%$; binomial standard error floor is $1.91\%$. For $n = 3$ vs $3$ seeds, the minimum possible two-sided exact permutation $p$-value is $0.10$.*

---

## Table of Contents
1. [Overview & Master Findings Map](#1-overview--master-findings-map)
2. [SOP Commitments vs. Delivered Empirical Artifacts](#2-sop-commitments-vs-delivered-empirical-artifacts)
3. [Finding H1: Missing-Type Prompt Dead-Gradient Trap](#3-finding-h1-missing-type-prompt-dead-gradient-trap)
4. [Finding H2: Baseline Non-Reproduction & Compounding Code Faults](#4-finding-h2-baseline-non-reproduction--compounding-code-faults)
5. [Finding H3: Quadratic Parameter Explosion of the Time-Mixing Layer](#5-finding-h3-quadratic-parameter-explosion-of-the-time-mixing-layer)
6. [Finding H4: The Length-Invariant Cross-Attention Generator & Ladder Benchmark](#6-finding-h4-the-length-invariant-cross-attention-generator--ladder-benchmark)
7. [Finding H5: Four-Arm Inductive Bias Ablation at $\ell=200$ (Arms A, B, C, D)](#7-finding-h5-four-arm-inductive-bias-ablation-at-ell200-arms-a-b-c-d)
8. [Finding H6: Refutation of the SOP Robustness Degradation Hypothesis](#8-finding-h6-refutation-of-the-sop-robustness-degradation-hypothesis)
9. [Finding H7: Deconstruction of Generation Fidelity as a Padding Artefact](#9-finding-h7-deconstruction-of-generation-fidelity-as-a-padding-artefact)
10. [Finding H8: Real Foundation Vision (CLIP ViT-B/32) Evaluation & Correlation Audit](#10-finding-h8-real-foundation-vision-clip-vit-b32-evaluation--correlation-audit)
11. [Finding H9: Invalidation of Label-Aware (PLS) Projection on Speaker-Disjoint Splits](#11-finding-h9-invalidation-of-label-aware-pls-projection-on-speaker-disjoint-splits)
12. [Finding H10: Synthetic High-Dimensional Nuisance Noise Stressor](#12-finding-h10-synthetic-high-dimensional-nuisance-noise-stressor)
13. [Finding H11: Training Loop Discrepancy & Bitwise Determinism Characterization](#13-finding-h11-training-loop-discrepancy--bitwise-determinism-characterization)
14. [Complete Upstream Code Fault & Environment Bug Census](#14-complete-upstream-code-fault--environment-bug-census)
15. [Master File & Artifact Evidence Index](#15-master-file--artifact-evidence-index)

---

## 1. Overview & Master Findings Map

This document establishes the empirical proof, raw run records, log excerpts, and statistical tests for all 11 core findings (H1–H11) resulting from the audit and repair of MPLMM (Guo et al., ACL 2024).

```mermaid
flowchart TD
    subgraph UpstreamAudit ["Phase 1: Upstream Implementation Audit"]
        H1["H1: Missing-Type Prompt Dead Trap<br><b>(48 tokens inert in 55/55 runs)</b>"]
        H2["H2: Baseline Non-Reproduction<br><b>(released code, 5 seeds: 60.61% at paper settings, 64.97% at 200 epochs vs 72.14%)</b>"]
        H3["H3: Quadratic Parameter Explosion<br><b>(1.12M params at native = 104% backbone)</b>"]
    end

    subgraph LengthLadderRepair ["Phase 2: Length Invariance & Ladder"]
        H4["H4: Invariant Operator Equivalence<br><b>(±2 pt TOST equivalent, 5.86× fewer params)</b>"]
        H5["H5: Time-Mixer Unnecessary at ℓ=200<br><b>(Arm D zero-param matches Arm A: +0.33)</b>"]
        H6["H6: SOP Prediction Refuted<br><b>(Dense does not degrade with length)</b>"]
        H7["H7: Fidelity Is Padding Artefact<br><b>(Real-frame CKA = 0.02 vs 0.58 on padding)</b>"]
    end

    subgraph FoundationVision ["Phase 3: Real Foundation Features & Diagnostic"]
        H8["H8: Real CLIP ViT-B/32 Vision<br><b>(No drop: -0.93 pts; correlation not lower)</b>"]
        H9["H9: SOP PLS Control Invalidated<br><b>(Memorises speakers; r=0.99 train speaker)</b>"]
        H10["H10: Synthetic L2 Is Noise Stressor<br><b>(Invariant +3.87 under orthogonal noise)</b>"]
        H11["H11: Dual Training Loop Gap<br><b>(7.6 pt loop gap; 1 pt hardware noise floor)</b>"]
    end

    H1 --> H2
    H3 --> H4
    H4 --> H5
    H4 --> H6
    H4 --> H7
    H8 --> H9
    H8 --> H10
    H2 --> H11
```

---

## 2. SOP Commitments vs. Delivered Empirical Artifacts

| SOP Commitment | Delivered? | Ground-Truth Evidence / Artifact Location | Key Result Summary |
|---|:---:|---|---|
| **Q1 Structural Scaling** | **Yes** | [`results/param_audit.txt`](results/param_audit.txt), [`results/receptive_field.txt`](results/receptive_field.txt) | Exact closed form confirmed against instantiated models; dense weights tie directly to sequence length, exploding to 1,115,666 params ($104.2\%$ of backbone) at native unaligned length. |
| **Reproduction Gate ($72.14\% \pm 2$)** | **No** | [`results/kaggle_t4/`](results/kaggle_t4/); earlier single runs: [`runs/mosi_gate/GATE_RECORD.md`](runs/mosi_gate/GATE_RECORD.md), [`runs/mosi_bs64_e200/eval.log`](runs/mosi_bs64_e200/eval.log) | Released code in the upstream loop, 5 seeds, six-case mean: $60.61 \pm 2.27$ at the paper's 30 epochs, $62.05 \pm 2.74$ with the README command (40 epochs), $64.97 \pm 1.46$ at 200 epochs. Earlier single run (command not recorded): $67.51\%$. |
| **Dead-Prompt Repair** | **Mechanism Only** | [`results/dead_prompt_repair.txt`](results/dead_prompt_repair.txt), [`tools/verify_dead_prompt_repair.py`](tools/verify_dead_prompt_repair.py) | Mathematical zero-gradient trap proven. Re-initialization with $\mathcal{N}(0, 0.02)$ restores non-zero gradients at step 2 (max displacement 0.029, output shift 0.953). |
| **Q2 Diagnostic Ladder ($L1 \to L2' \to L2$)** | **Partly (Vision Only)** | [`results/clip_extractor_results.md`](results/clip_extractor_results.md), [`results/clip_rungs_runs.csv`](results/clip_rungs_runs.csv) | Real OpenAI CLIP ViT-B/32 extracted across all 2,199 clips. Audio stays COVAREP (wav2vec2 not extracted). Synthetic $L2$ repurposed as noise stressor. |
| **Sequence Length Ladder ($50/100/200/\text{Native}$)** | **Yes** | [`results/pool_ladder.txt`](results/pool_ladder.txt), [`results/fidelity_audit.json`](results/fidelity_audit.json) | 18 converged 200-epoch runs across $L50, L100, L200$ plus 6 box native runs and 6 second-machine native runs ($n = 6 \text{ vs } 6$). |
| **Q3 Length-Invariant Operator** | **Yes** | [`lenmod/operator.py`](lenmod/operator.py), [`lenmod/invariant.py`](lenmod/invariant.py) | Multi-head cross-attention over 50 canonical learned queries; strictly 46,980 parameters across all 9 layers (5,220 per layer) at every length. |
| **Operator Ablations at $\ell = 200$** | **Yes** | [`results/arms_abcd_l200.csv`](results/arms_abcd_l200.csv), [`results/arms_cd_l200.md`](results/arms_cd_l200.md) | Evaluated Arms A (Dense), B (Invariant), C (Random-Init Frozen Dense), and D (Zero-Param Fixed Average Pool). Fixed pool matches dense baseline ($+0.33$, $p=0.82$). |
| **Primary Metric $G$: Generation Fidelity** | **Yes (Corrected)** | [`results/fidelity_audit.json`](results/fidelity_audit.json), [`results/intermodal_cka.json`](results/intermodal_cka.json) | Demonstrated that logged CKA fidelity ($0.32$ vs $0.15$) is driven by left-padding alignment ($0.58$ vs $0.25$ correlation to padding mask). Real-frame CKA is $0.02$. |
| **Primary Metric $M$: Margin over Backbone** | **No** | N/A | Excluded to prioritize real-data CLIP extraction and 200-epoch convergence grids. |
| **Generator-Bypassed Control** | **Yes** | [`results/kaggle_t4/`](results/kaggle_t4/) | Zeroing all 9 time-mixers (`--arm bypass`), 5 seeds. Paper's settings: matches the released code ($60.72$ vs $60.61$, exact $p = 0.96$). 200 epochs: $63.08$ vs $64.97$ ($-1.9$, lower in 4 of 5 seeds, exact $p = 0.15$ unpaired, $0.125$ paired), almost all in text-absent cases ($-3.5$; text-present $-0.2$); not detectable with 5 seeds. |
| **Replication Sample Size** | **$n = 3$ / $n = 5$ Seeds** | [`runs_e200/`](runs_e200/), [`results/kaggle_t4/`](results/kaggle_t4/) | SOP pre-registered fallback to 3 seeds executed across all 200-epoch fork-loop grids; the Kaggle released-code grid uses 5 seeds. |
| **Real CLIP Extractor & Merge Utility** | **Yes** | [`lenmod/extractors/clip_extractor.py`](lenmod/extractors/clip_extractor.py), [`tools/merge_multimodal_features.py`](tools/merge_multimodal_features.py) | Extracted 2,199 MP4 clips in 1,079s with 0 failures; verified against OpenAI reference at cosine $0.99886$. |

---

## 3. Finding H1: Missing-Type Prompt Dead-Gradient Trap

### 3.1. Theoretical & Code Mechanism
In `src/model.py:225–230`, the missing-type prompt tensor and its three modality couplings are defined as:
```python
self.missing_type_prompt = nn.Parameter(torch.zeros(num_combinations, prompt_len, proj_dim))
self.m_a = nn.Parameter(torch.zeros(proj_dim, proj_dim))
self.m_v = nn.Parameter(torch.zeros(proj_dim, proj_dim))
self.m_l = nn.Parameter(torch.zeros(proj_dim, proj_dim))
```
During the forward pass, these tensors interact bilinearly:
$$\tilde{P}_{\text{type}} = \operatorname{missing\_type\_prompt}[\text{code}] \times m_*$$
Because both sides of the product are initialized to exact zeros:
$$\frac{\partial \mathcal{L}}{\partial \operatorname{missing\_type\_prompt}} \propto m_* = 0, \quad \frac{\partial \mathcal{L}}{\partial m_*} \propto \operatorname{missing\_type\_prompt} = 0$$
Consequently, the gradient is analytically zero, and Adam updates with or without weight decay can never perturb the weights from zero. The all-zero tensors were first reported in [upstream issue #15](https://github.com/zrguo/MPLMM/issues/15) (March 2025). Exactly 48 tokens ($3 \times 16$) enter the MulT backbone as inert zeros across every forward pass.

### 3.2. Concrete Run Proof (`results/dead_prompt_repair.txt`)
Direct test output from [`tools/verify_dead_prompt_repair.py`](tools/verify_dead_prompt_repair.py) (50 Adam steps, seed 1, all 7 missing modality cases):

| Metric | Released Upstream Arm (`torch.zeros`) | Repaired Arm ($\mathcal{N}(0, 0.02)$) |
|---|:---:|:---:|
| **Initial Max Abs Value** | `0.00000` | `0.05832` |
| **First Step Max Abs Gradient (`missing_type_prompt`)** | `0.00000` | `0.00000` (zero initialization on step 1) |
| **First Step With Non-Zero Gradient** | **`None` (Never updates)** | **Step 2** |
| **Final Max Abs Value (`missing_type_prompt`)** | `0.00000` | `0.07817` |
| **Final Max Abs Value ($m_a, m_v, m_l$)** | `[0.0, 0.0, 0.0]` | `[0.07941, 0.07858, 0.08017]` |
| **Max Displacement from Initialization** | `0.00000` | `0.02944` |
| **Max Absolute Prompt Value ($|mp|$)** | `0.00000` | `0.01007` |
| **Output Shift When Masked Prompt Is Zeroed** | **`0.000000` (Zero functional impact)** | **`0.952560` (Active functional guidance)** |

### 3.3. Population Census Verification
- Audited across **55 of 55 converged 200-epoch runs** in `results/fidelity_audit.json` and `results/arms_abcd_l200.csv`:
  $$\text{flag } \texttt{missing\_type\_prompt\_all\_zeros} = \mathbf{True} \quad (100\% \text{ of runs})$$
- Audited across **all 30 real-CLIP runs** in `results/clip_rungs_runs.csv`:
  $$\text{flag } \texttt{missing\_type\_prompt\_all\_zeros} = \mathbf{True} \quad (30/30 \text{ runs})$$
- Direct inspection of checkpoint [`runs/mt_repair_e200/checkpoint.pt`](runs/mt_repair_e200) confirmed all-zero state tensors.
- **Scientific Takeaway**: Upstream Table 3 ablation numbers for "missing-type prompts" are mathematically irreproducible because the module never activated in the released codebase.

---

## 4. Finding H2: Baseline Non-Reproduction & Compounding Code Faults

### 4.1. The 4 Compounding Code Faults
1. **Wrong Split Evaluated (`train.py:160`)**: Upstream line 140 calculates `test_loss` but discards predictions; line 160 computes test metrics by calling `evaluate(..., test=False)`, thus logging metrics on the **229-sample validation split** rather than the 686-sample test split.
2. **Modality Corruption of Evaluation Splits (`mosidata.py:55–56`)**: In `get_loader`, `drop_rate` is applied indiscriminately to train, valid, and test sets. Validation loss and test evaluations fluctuate based on random missingness masks.
3. **Loss-Based Checkpoint Selection (`train.py:144, 154`)**: Upstream selects best checkpoints on validation loss, which frequently misaligns with binary classification accuracy.
4. **Defaults Differ from the Paper (`main.py:78–80`)**: 40 epochs, patience 10, `drop_rate = 0.6`; the paper states 30 epochs and a 70% missing rate. Effect not isolated.

### 4.2. Empirical Convergence Table
Evaluated on aligned CMU-MOSI ($50/50/50$, $d_a=5, d_v=20, d_l=300$):

| Configuration | Epochs | Batch Size | Patience | Drop Rate | Valid Acc-2 | Test Acc-2 (Reported) | Gap to Paper ($72.14\%$) | Evidence Artifact |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **Released Upstream Defaults** | 40 | 64 | 10 | 0.6 | not run | not run | — | none |
| **Gate run (split fix)**, random missing case per sample, *not* the six-case mean | 40 | 64 | 10 | 0.7 | $68.06\%$ | $69.82\%$ | not comparable | `runs/mosi_gate/GATE_RECORD.md` |
| **200-epoch run**, six-case mean (launch command not recorded) | 200 | 64 | 30 | 0.7 | — | **$67.51\%$** | **$-4.63$** | `runs/mosi_bs64_e200/eval.log` |
| **Released code, paper settings (P)**, six-case mean, 5 seeds | 30 | 64 | 10 | 0.7 | $68.52\%$ | **$60.61 \pm 2.27\%$** | **$-11.53$** | `results/kaggle_t4/` |
| **Released code, README command (R)**, six-case mean, 5 seeds | 40 | 64 | 10 | 0.7 | $68.80\%$ | **$62.05 \pm 2.74\%$** | **$-10.09$** | `results/kaggle_t4/` |
| **Released code, 200 epochs (E)**, six-case mean, 5 seeds | 200 | 64 | 30 | 0.7 | $70.09\%$ | **$64.97 \pm 1.46\%$** | **$-7.17$** | `results/kaggle_t4/` |
| **Published MPLMM Paper** | 30 | 64 | — | 0.7 | — | **$72.14\%$** | **$0.00\%$** | Guo et al. (ACL 2024) |

The P, R and E rows supersede the single runs above: the released code with runtime shims only (`kaggle/run_upstream.py`), every command logged, 5 seeds, and the P `released` runs reproduced exactly in a second Kaggle session. Their "Valid Acc-2" is what upstream prints (validation split, random missing case per sample).

### 4.3. Backbone Integrity Check
To verify that the underlying backbone was not corrupt:
- **From-Scratch MulT Training** ([`runs/scratch_check/train.log`](runs/scratch_check/train.log)): Achieved **$80.18\%$ binary accuracy** ($81.94\%$ non-zero) on complete data.
- **Frozen Backbone with Prompts** ([`runs/prompt_nodrop/train.log`](runs/prompt_nodrop/train.log)): Achieved **$78.05\%$ binary accuracy** ($78.24\%$ non-zero).
- Freezing the backbone and training 88,141 prompt parameters costs only **$2.13$ points** on complete data.
- **Deficit Localization**: In `runs/mosi_bs64_e200/eval.log`, the deficit is heavily concentrated in text-absent cases:
  - Text-present missing cases (Cases 1, 2, 5): Mean = **$77.85\%$** ($-2.82$ pts vs paper's $\sim 80.67\%$).
  - Text-absent missing cases (Cases 0, 3, 4): Mean = **$57.17\%$** ($-6.45$ pts vs paper's $\sim 63.62\%$).
- Same split in the 5-seed released-code E runs (`results/kaggle_t4/`): text-present $78.27\%$ ($-2.40$), text-absent $51.67\%$ ($-11.95$), below the $57.77\%$ of always predicting the larger class.

---

## 5. Finding H3: Quadratic Parameter Explosion of the Time-Mixing Layer

### 5.1. Mathematical Parameter Scaling Law
For target length $\ell_{\text{out}}$, prompt length $\ell_p = 16$, and input lengths $\sum \ell_{\text{in}}$:
$$\text{params} = \ell_{\text{out}} \times (\ell_p + \sum \ell_{\text{in}}) + \ell_{\text{out}}$$
Across the 9 time-mixing layers, parameter counts grow quadratically when modalities lengthen together.

### 5.2. Analytical vs. Instantiated Parameter Ledger (`results/param_audit.txt`)

| Component / Layer | MOSI Aligned ($50/50/50$) | Ladder $L100$ ($50/100/100$) | Ladder $L200$ ($50/200/200$) | MOSI Native ($50/375/500$) |
|---|:---:|:---:|:---:|:---:|
| `l_avp` ($\ell_l = 50$) | 5,850 | 10,850 | 20,850 | 44,600 |
| `a_lvp` ($\ell_a$) | 5,850 | 21,700 | 83,400 | 212,625 |
| `v_alp` ($\ell_v$) | 5,850 | 21,700 | 83,400 | 221,000 |
| `l_ap`, `l_vp` (2 single-source) | 6,700 | 11,700 | 21,700 | 45,450 |
| `a_lp`, `a_vp` (2 single-source) | 6,700 | 22,550 | 84,250 | 219,000 |
| `v_lp`, `v_ap` (2 single-source) | 6,700 | 22,550 | 84,250 | 229,500 |
| **Total 9 Time-Mixing Layers (Dense)** | **37,650** | **92,750** | **262,950** | **972,175** |
| 6 Channel-Mixing Layers | 19,680 | 19,680 | 19,680 | 19,680 |
| Missing-Signal Prompts | 9,000 | 15,000 | 27,000 | 55,500 |
| Missing-Type Coupling $m_*$ | 9,000 | 15,000 | 27,000 | 55,500 |
| **All Length-Dependent Parameters** | **55,650** | **125,750** | **325,950** | **1,083,175** |
| **Total Trainable Parameters (Dense)** | **88,141** | **155,241** | **349,441** | **1,115,666** |
| **Trainable % of Frozen MulT Backbone** | **8.23%** | **14.49%** | **32.62%** | **104.15% (Explosion!)** |
| **Total Trainable (Our Invariant Operator)** | **97,471** | **109,471** | **133,471** | **190,471 (17.78%)** |
| **Dense $\div$ Invariant Ratio** | **0.90×** | **1.42×** | **2.62×** | **5.86×** |
| **Time-Mixer Only Ratio (Dense $\div$ Invariant)** | **0.80×** | **1.97×** | **5.60×** | **20.69×** |

*Verification*: Closed-form equation and instantiated PyTorch models matched with zero residual.

### 5.3. Empirical Receptive-Field & Temporal Locality Proof
- **Receptive Field Test (`results/receptive_field.txt`)**:
  - Perturbing 1 input time step moves **50 of 50** output time steps at $L50$, and **375 of 375** steps at native.
  - Perturbing 1 feature channel moves **1 of 30** output feature channels.
- **Diagonal Mass Locality Ratio (`results/diag_mass_all.txt`)**:
  - Bandwidth $\pm 3$ test across all 12 source blocks on converged checkpoint `runs/mosi_bs64_e200/checkpoint.pt`:
    $$\text{Mean Ratio to Chance} = \mathbf{0.97} \quad (\text{range } 0.91 - 1.02)$$
  - Confirms zero temporal locality or translation equivariance; weights behave identically to unconstrained random linear maps.

---

## 6. Finding H4: The Length-Invariant Cross-Attention Generator & Ladder Benchmark

### 6.1. Length Ladder Accuracy Matrix (200 Epochs, $n = 3$ Seeds)
Evaluated across fixed-interval average-pooled sequences (`results/pool_ladder.txt`):

| Ladder Rung | Input Lengths ($L/A/V$) | Dense Baseline (Arm A) | Invariant Generator (Arm B) | Difference ($B - A$) | Welch $p$-value |
|---|:---:|:---:|:---:|:---:|:---:|
| **$L50$** | $50 / 50 / 50$ | $61.30\% \pm 2.75\%$ | $64.04\% \pm 1.25\%$ | $+2.74\%$ | $0.22$ |
| **$L100$** | $50 / 100 / 100$ | $65.93\% \pm 1.85\%$ | $66.54\% \pm 0.32\%$ | $+0.61\%$ | $0.63$ |
| **$L200$** | $50 / 200 / 200$ | $66.65\% \pm 2.07\%$ | $66.85\% \pm 1.32\%$ | $+0.20\%$ | $0.89$ |
| **Native (Box)** | $50 / 375 / 500$ | $66.13\% \pm 1.43\%$ | $66.27\% \pm 0.70\%$ | $+0.14\%$ | $0.80$ |
| **Native (Second Machine)** | $50 / 375 / 500$ | $66.01\% \pm 1.58\%$ | $65.94\% \pm 0.75\%$ | $-0.08\%$ | $0.94$ |
| **Native Pooled ($n = 6 \text{ vs } 6$)** | $50 / 375 / 500$ | **$66.07\%$** | **$66.11\%$** | **$+0.04\%$** | **TOST $p = 0.033$** |

### 6.2. Two One-Sided Tests (TOST) Equivalence Bound
- At native length across the 12 pooled runs (blocking on machine):
  $$\Delta = +0.04\%, \quad 90\% \text{ CI: } [-1.59\%, +1.67\%], \quad \text{TOST}(\pm 2.0\%) \implies p = \mathbf{0.033}$$
- Formally confirms that the Length-Invariant operator is **statistically equivalent to the dense baseline within $\pm 2$ accuracy points** while slashing parameters by **$5.86\times$**.

### 6.3. Computational Throughput & Resource Scaling
Measured on RTX 3060 ($12\text{ GiB}$) using gradient accumulation ($16 \times 4$):

| Configuration | Train Epoch Time | Throughput | Peak CUDA VRAM | Trainable Params |
|---|:---:|:---:|:---:|:---:|
| **$L50$ Dense Baseline** | $4.11\text{s} \pm 0.28\text{s}$ | $312.5\text{ smp/s}$ | $0.19\text{ GiB}$ | 88,141 |
| **$L50$ Invariant Cross-Attn** | $4.87\text{s} \pm 0.29\text{s}$ | $263.6\text{ smp/s}$ | $0.19\text{ GiB}$ | 97,471 |
| **Native Dense Baseline** | $16.63\text{s} \pm 0.11\text{s}$ | $77.2\text{ smp/s}$ | $3.56\text{ GiB}$ | 1,115,666 |
| **Native Invariant Cross-Attn** | $17.40\text{s} \pm 0.15\text{s}$ | $73.8\text{ smp/s}$ | $3.57\text{ GiB}$ | **190,471** |

*Note on Compute*: The invariant operator saves parameters ($83\%$ reduction at native), not wall-clock time, due to attention head overhead. Upstream batch size 64 triggers CUDA OOM on this hardware.

---

## 7. Finding H5: Four-Arm Inductive Bias Ablation at $\ell=200$ (Arms A, B, C, D)

### 7.1. Full Experimental Grid (`results/arms_abcd_l200.csv`, `results/arms_cd_l200.md`)
Tested at $\ell = 200$ across 12 runs ($n = 3$ seeds each, 200 epochs, `when=30`):

| Arm | Variant Code | Operator Description | Trainable Params | Six-Case Mean $\pm$ SD | Complete Data (Case 6) | Text Present | Text Absent | Logged a/v CKA |
|:---:|---|---|---:|:---:|:---:|:---:|:---:|:---:|
| **A** | `baseline` | Dense `MLPLayer` (Paper) | 349,441 | $66.65\% \pm 2.07\%$ | $77.79\%$ | $77.85\%$ | $55.45\%$ | $0.273$ |
| **B** | `invariant` | Length-Invariant Cross-Attention | 133,471 | $66.85\% \pm 1.32\%$ | $78.51\%$ | $78.46\%$ | $55.25\%$ | $0.154$ |
| **C** | `frozen_dense`| Dense frozen at random init | **86,491** | $65.15\% \pm 0.52\%$ | $78.40\%$ | $77.90\%$ | $52.41\%$ | $0.267$ |
| **D** | `pool_fixed` | Fixed average pool (Zero Params) | **86,491** | **$66.98\% \pm 0.79\%$** | $77.79\%$ | $78.10\%$ | $55.86\%$ | $0.279$ |

### 7.2. Statistical Analysis
- **Omnibus One-Way ANOVA across 4 Arms**:
  $$F = 1.25, \quad p = \mathbf{0.354} \implies \text{No detectable difference among any arm.}$$
- **Pairwise Welch Tests vs. Dense Baseline (Arm A)**:
  - Arm B vs Arm A: $\Delta = +0.20\%, \text{ SE} = 1.42, t = 0.14, p = \mathbf{0.894}, 90\% \text{ CI: } [-2.98, +3.39]$
  - Arm C vs Arm A: $\Delta = -1.50\%, \text{ SE} = 1.23, t = -1.22, p = \mathbf{0.336}, 90\% \text{ CI: } [-4.84, +1.85]$
  - Arm D vs Arm A: $\Delta = +0.33\%, \text{ SE} = 1.28, t = 0.26, p = \mathbf{0.816}, 90\% \text{ CI: } [-2.90, +3.56]$
- **Core Scientific Finding**: Arm D completely removes all 262,950 time-mixing parameters, yet matches the dense baseline within $+0.33\%$. The learned time-mixing layer is **unnecessary** on these features.
- **CKA Fidelity Equivalence**: Fixed average pooling (Arm D) scores $0.279$ CKA fidelity—exceeding the trained dense module ($0.273$).

---

## 8. Finding H6: Refutation of the SOP Robustness Degradation Hypothesis

### 8.1. The Empirical Sequence Scaling Trend
The project SOP hypothesized that the dense time-mixing layer would degrade sharply as sequence length increased due to unconstrained parameterization.
- **Observed Empirical Trajectory**:
  - $\ell = 50$: $61.30\% \pm 2.75\%$
  - $\ell = 100$: $65.93\% \pm 1.85\%$
  - $\ell = 200$: $66.65\% \pm 2.07\%$
  - Native ($\ell = 375/500$): $66.13\% \pm 1.43\%$
- **Ordinary Least Squares (OLS) Regression**: Over $\ell = 50 \to 200$, performance improves by **$+2.0$ points per doubling** ($p = 0.0018, n = 18$).
- Native performance is essentially level with $\ell = 200$ ($66.13\%$ vs $66.65\%$).
- **Takeaway**: The hypothesis of length-induced accuracy degradation is **empirically refuted**. The length-invariant operator is justified by parameter efficiency ($5.86\times$ reduction) and memory safety, not by empirical robustness degradation.

---

## 9. Finding H7: Deconstruction of Generation Fidelity as a Padding Artefact

### 9.1. Dataset Padding Geometry (`results/intermodal_cka.json`)
CMU-MOSI feature tensors are dominated by left-padding:
- Text padding fraction: **$75.3\%$**
- Audio padding fraction: **$87.6\%$**
- Vision padding fraction: **$88.9\%$**
- Clip durations (valid unpadded frames) correlate across modalities at $r = 0.992 - 0.998$.

### 9.2. Deconstruction Matrix (`results/fidelity_audit.json`, 18 Runs)

| Evaluated Metric | Dense Baseline | Invariant Operator | Welch $p$-value | Physical Interpretation |
|---|:---:|:---:|:---:|---|
| **Audio/Vision CKA as Logged (Time-Flattened)** | **$0.318$** | **$0.147$** | $< 0.001$ | **Artefact**: Dense module overfits to left-padding alignment |
| **Audio/Vision CKA (Real Non-Padded Frames Only)** | **$0.028$** | **$0.022$** | **$0.35$** | **True Coupling**: Indistinguishable between operators ($p=0.35$) |
| **Audio/Vision CKA vs. 0/1 Padding Mask** | **$0.578$** | **$0.249$** | $< 0.001$ | Directly measures agreement with padding layout |
| **Text CKA (Real Frames Only)** | **$0.109$** | **$0.021$** | $< 0.001$ | Dense retains slight geometric proximity |
| **Text Sentiment Correlation ($r$)** | **$0.086$** | **$0.158$** | **$0.005$** | Invariant operator generates **$1.84\times$ more sentiment** |
| **Reference Real Text Correlation ($r$)** | $0.562$ | $0.560$ | $0.82$ | Ground-truth benchmark ceiling |

### 9.3. Audit Verification Standard
From [`results/fidelity_audit.log`](results/fidelity_audit.log):
- Every checkpoint rebuilt from disk replicated stored evaluation metrics with absolute numerical deviation $\le \mathbf{1.8 \times 10^{-7}}$.
- None of the CKA metrics predict test accuracy: Spearman $\rho = -0.005$ (logged), $-0.138$ (masked), $-0.014$ (debiased).

---

## 10. Finding H8: Real Foundation Vision (CLIP ViT-B/32) Evaluation & Correlation Audit

### 10.1. Extractor Verification (`results/clip_extractor_results.md`)
- **Extraction**: Extracted all 2,199 raw MOSI clips (93 YouTube monologues) at 30 fps using frozen OpenAI CLIP ViT-B/32 in 1,079s with zero failures.
- **Cosine Agreement with Reference CLIP**: $\mathbf{0.99886}$ on 640×360 frames.
- **Zero-Shot Verification**: $2,198 / 2,199$ middle frames classified as *"a photo of a person talking to the camera"*.
- **Zero-Shot Sentiment Probe**: $r = 0.166$ ($p = 1.2 \times 10^{-5}$) against sentiment labels.

### 10.2. Speaker Variance Decomposition
- Between-speaker share of clip-level feature variance:
  - **CLIP ViT-B/32**: **$92.7\%$**
  - **FACET (L1)**: **$62.8\%$**
  - **COVAREP (Audio)**: **$40.5\%$**
  - **GloVe-300 (Text)**: **$11.1\%$**
- Raw linear ridge regression on CLIP yields test $r = \mathbf{-0.004}$ ($95\%$ CI: $[-0.074, 0.070]$) due to speaker overfitting.

### 10.3. Inter-Modal Coupling Audit
- Once speaker identity is removed via per-speaker centering:
  - Vision–Audio coupling excess falls from $0.185 \to 0.003$ for CLIP ($p=0.10$), and $0.092 \to -0.001$ for FACET ($p=0.65$).
  - Vision–Text coupling survives centering and is **higher for CLIP than FACET**:
    $$\text{CLIP: } \mathbf{0.020} \quad \text{vs.} \quad \text{FACET: } \mathbf{0.014} \quad (p = 0.002)$$
  - Real-frame masked Audio/Vision CKA: **$0.026$ at L1 vs. $0.026$ at L2-CLIP**.

### 10.4. Real Foundation Accuracy Matrix (Complete-Data Selection, 200 Epochs, $n = 3$)

| Rung | Vision Modality Representation | Dense Baseline (Arm A) | Invariant Operator (Arm B) | Difference ($B - A$) | Exact Permutation $p$ |
|---|---|:---:|:---:|:---:|:---:|
| **$L1$** | FACET 20-d (Hand-crafted) | $61.96\% \pm 2.15\%$ | $63.51\% \pm 1.15\%$ | $+1.55\%$ | $0.50$ |
| **$L2\text{-CLIP}$** | Real CLIP ViT-B/32 (512-d) | $61.03\% \pm 2.25\%$ | $59.73\% \pm 5.09\%$ | $-1.30\%$ | $0.80$ |
| **$L2'\text{-CLIP}$ (PCA)** | CLIP $\to$ PCA-20 (Label-Free) | $61.61\% \pm 6.10\%$ | $61.95\% \pm 3.28\%$ | $+0.34\%$ | $0.90$ |

- **Contrast $L1 \to L2\text{-CLIP}$**: Dense changes by only **$-0.93$ points** ($p = 0.60$).
- **Contrast $L1 \to L2'\text{-CLIP}$ (PCA)**: Dense changes by only **$-0.35$ points** ($p = 0.90$).
- **Verdict on Literature Claim**: The paper's premise that foundation visual features cause prompt degradation due to weaker correlation is **not supported for vision**.

---

## 11. Finding H9: Invalidation of Label-Aware (PLS) Projection on Speaker-Disjoint Splits

### 11.1. The Mechanism of Shortcut Memorization
SOP Section IV.C prescribed fitting Partial Least Squares (PLS) on training labels to isolate correlation. Because CMU-MOSI splits are speaker-disjoint (zero video overlap between train and test), PLS memorizes the average sentiment of training speakers rather than generalizable sentiment features.

### 11.2. Correlation Breakdown Matrix (`results/clip_extractor_results.md`)

| Linear Fit to Label | Train Correlation ($r$) | Valid Correlation ($r$) | Test Correlation ($r$) | Speaker-Level Train Correlation ($r$) |
|---|:---:|:---:|:---:|:---:|
| **CLIP $\to$ PLS-20 (SOP Prescription)** | **$0.673$** | **$0.006$** | **$0.029$** | **$0.991$ (Complete Memorization)** |
| **Synthetic $L2'$ PLS-20** | **$0.671$** | **$-0.054$** | **$0.068$** | **$0.911$ (Complete Memorization)** |
| **CLIP $\to$ PCA-20 (Label-Free Control)** | $0.345$ | $0.200$ | $0.053$ | — |
| **FACET 20-d ($L1$ Reference)** | $0.341$ | $0.237$ | $0.178$ | $0.615$ |

### 11.3. Impact on Model Training
- The model exploits the training-speaker shortcut, ignoring language features:
  - **Unscaled PLS-20**: Median row norm was $13.7$ vs $1.07$ for FACET ($13\times$ scale). All 3 dense baseline seeds collapsed to the **$42.23\%$ majority-class constant** (best epochs 1–2).
  - **Rescaled PLS-20**: Rescaled to FACET norm; Dense reached $49.34\% \pm 8.62\%$, Invariant reached $48.72\% \pm 6.11\%$. Text-present missing cases dropped by **$18 - 25$ points**.
- **Takeaway**: Label-aware dimension reduction on speaker-independent benchmarks is structurally invalid without speaker-grouped cross-fitting.

---

## 12. Finding H10: Synthetic High-Dimensional Nuisance Noise Stressor

### 12.1. Nature of the Synthetic $L2 / L2'$ Dataset
The dataset generated by `tools/build_l2_dataset.py` was initially labelled foundation features, but audit revealed:
$$X_{\text{synthetic}} = X_{L1} U + Z$$
where $U$ is an orthonormal projection and $Z \sim \mathcal{N}(0, 0.8)$ is temporally smoothed Gaussian noise in the orthogonal complement.
- This represents an **orthogonal nuisance noise stressor**, not foundation-model representations.

### 12.2. Stressor Performance Ledger (200 Epochs, Complete-Data Selection, $n = 3$)

| Model Variant | Operator Configuration | Six-Case Mean $\pm$ SD | Complete Data (Case 6) | Rank Separation |
|---|---|:---:|:---:|:---:|
| **Dense Baseline (Arm A)** | `mlp_dense` | $54.54\% \pm 0.33\%$ | $55.03\% \pm 3.26\%$ | — |
| **Length-Invariant (Arm B)**| `cross_attn` | **$58.41\% \pm 0.62\%$** | $53.51\% \pm 2.15\%$ | **$+3.87\%$ (Complete separation, $p=0.10$)** |
| **Frozen Dense (Arm C)** | `mlp_dense_frozen` | $52.63\% \pm 1.45\%$ | $53.12\% \pm 1.80\%$ | Below Baseline |
| **Fixed Pool (Arm D)** | `avg_pool_fixed` | $52.49\% \pm 1.10\%$ | $52.95\% \pm 1.65\%$ | Below Baseline |

- **Finding**: Under high-dimensional synthetic nuisance noise, the Length-Invariant operator's attention bottleneck filters noise effectively, achieving a **$+3.87\%$ advantage** over the dense baseline. This advantage is unique to orthogonal noise and does not appear on clean foundation features (H8).

---

## 13. Finding H11: Training Loop Discrepancy & Bitwise Determinism Characterization

### 13.1. Upstream Loop vs. Fork Loop Discrepancy
- On the identical pooled $\ell = 50$ cell at 200 epochs:
  - Upstream Loop (`src/train.py`, batch 64): **$68.93\%$** (Single seed, default 666, `drop_rate = 0.6`)
  - Our Fork Loop (`lenmod/trainer.py`, batch 16 accum 4, `drop_rate = 0.7`): **$61.30\% \pm 2.75\%$**
  - **Loop Discrepancy Gap = $7.63$ points**.
  - Localization: Complete data is $77.13\%$ vs $70.12\%$; text-absent is $60.77\%$ vs $50.07\%$.

### 13.2. Bitwise Determinism Test (`results/native_v2_seed1_identity.txt`)
- Upstream loop enforces `cudnn.deterministic = True`, yielding byte-identical checkpoints (MD5 `8840b40c...`).
- Our fork seeds RNGs but omitted `torch.use_deterministic_algorithms(True)`:
  - Two same-seed, same-machine runs diverged at Epoch 1 (Train Loss: $1.321796$ vs $1.321862$).
  - Native seed-1 rerun spread across machines:
    - Dense Baseline: $68.57\% \to 67.78\% \to 67.58\%$
    - Invariant Operator: $66.41\% \to 66.87\% \to 66.67\%$
  - **Empirical Hardware Spread**: Bounded at **$\sim 1.0$ accuracy point**. Single-run differences $<1.0\%$ cannot be distinguished from GPU kernel accumulation jitter.
- Upstream loop on Kaggle: the 5 P `released` runs from two separate sessions (backbone re-pretrained in between) are identical to the 4 decimals recorded (`results/kaggle_t4/README.md`).

### 13.3. Training Epoch Budget Impact
- Evaluating 200 vs. 40 epochs across 14 seed-matched cells:
  $$\Delta_{\text{mean}} = \mathbf{+0.67\%} \quad (p = 0.17, \text{Not Statistically Significant})$$
- Refutes the preliminary hypothesis that 40 epochs truncated convergence by 7 points (the gap was driven by the loop difference).
- This holds for our fork loop only. In the upstream loop (`results/kaggle_t4/`, 5 seeds) training length does matter: 200 epochs beats the paper's 30 by $+4.36$ (exact $p = 0.0079$), and the best-validation epoch of the 200-epoch runs is 55 to 152.

---

## 14. Complete Upstream Code Fault & Environment Bug Census

| # | File & Location | Nature of Bug / Fault | Measured Operational Consequence | Verified Engineering Repair |
|---|---|---|---|---|
| **1** | `src/model.py:225–230` | Bilinear product of zero-initialized tensors in `missing_type_prompt` and couplings $m_*$. | Exact zero gradient across all training steps; 48 inert tokens in all 55/55 runs; Table 3 ablation invalid. | Initialize tensors with $\mathcal{N}(0, 0.02)$ (`tools/verify_dead_prompt_repair.py`). |
| **2** | `src/train.py:160` | Post-training evaluation computed with `test=False` (evaluates validation split). | Reports 229 validation samples instead of 686 test samples; test loss computed and discarded. | Replace with `evaluate(..., test=True)`. |
| **3** | `src/mosidata.py:55–56` | Modality dropout applied to valid and test dataloaders in `get_loader`. | Validation selection and final metrics evaluated on randomly corrupted triplets. | Restrict `drop_rate` to train; evaluate fixed forced missing codes 0–6. |
| **4** | `src/train.py:144, 154` | Checkpoint selection and LR plateau decay triggered on validation loss rather than accuracy. | Contributes to reproduction gap when loss and accuracy misalign. | Select checkpoints on clean complete-data validation (`--valid_drop_rate 0.0`). |
| **5** | `main.py:78–80` | Defaults: 40 epochs, patience 10, drop rate 0.6. | Differ from the paper's 30 epochs and 0.7; effect not isolated. | Publish the exact configuration behind each table. |
| **6** | `src/model.py:187–201` | Time-mixing pointwise Conv1d applied after transpose; sequence length in channel slot. | Parameters scale quadratically with length, exploding to 1,115,666 ($104.2\%$ of backbone) at native length. | Replace with `LengthInvariant` cross-attention operator ($46,980$ constant params). |
| **7** | `src/model.py:469–472` | The `is_Fusion` flag executes two textually identical code branches. | Dead configuration flag; provides no architectural differentiation. | Deprecate flag or implement true local temporal convolution. |
| **8** | `utils.py:81`, `train.py:159` | `torch.load` invoked without `weights_only=False` on full pickled models. | Crashes with unpickling error on PyTorch $\ge 2.6$. | Pass `weights_only=False` to `torch.load`. |
| **9** | `src/train.py:27` | `ReduceLROnPlateau` instantiated with deprecated `verbose=True`. | Raises `TypeError` on modern PyTorch versions. | Remove `verbose` argument. |
| **10**| `src/train.py:66, 119` | Unconditional `nn.DataParallel` wrapping whenever `batch_size > 10`. | Breaks on single-GPU systems and distributed containers. | Wrap conditionally only when `torch.cuda.device_count() > 1`. |

---

## 15. Master File & Artifact Evidence Index

### Results Tables & Data Ledgers
- [`results/kaggle_t4/`](results/kaggle_t4/): released-code reproduction grid on Kaggle T4 (P/R/E configs; released, repair_mtp, pool, bypass arms; 5 seeds), raw JSON and logs; see its README.
- [`results/arms_abcd_l200.csv`](results/arms_abcd_l200.csv): Full 12-run per-case evaluation table for Arms A, B, C, D at $\ell=200$.
- [`results/arms_cd_l200.md`](results/arms_cd_l200.md): Statistical significance write-up for the $\ell=200$ operator ablation.
- [`results/clip_extractor_results.md`](results/clip_extractor_results.md): End-term real CLIP ViT-B/32 build, verification, and results report.
- [`results/clip_rungs_runs.csv`](results/clip_rungs_runs.csv): 30-run results matrix for real CLIP, PCA, and PLS vision rungs.
- [`results/clip_rungs_tests.csv`](results/clip_rungs_tests.csv): Exact permutation tests and contrasts across CLIP visual rungs.
- [`results/dead_prompt_repair.txt`](results/dead_prompt_repair.txt): Verification data of dead-prompt gradients and repair dynamics.
- [`results/param_audit.txt`](results/param_audit.txt): Analytical parameter breakdown of MulT and MPLMM time-mixing layers.
- [`results/receptive_field.txt`](results/receptive_field.txt): Empirical verification of dense temporal receptive fields.
- [`results/diag_mass_all.txt`](results/diag_mass_all.txt): Locality ratio audit across all 9 generation layers.
- [`results/pool_ladder.txt`](results/pool_ladder.txt): Tensor geometry and SHA-256 hashes of the sequence ladder.
- [`results/intermodal_cka.json`](results/intermodal_cka.json): Clip-level masked and unmasked inter-modal CKA metrics.
- [`results/fidelity_audit.json`](results/fidelity_audit.json): Full 20-run fidelity audit data with bitwise verification bounds.
- [`results/native_v2_seed1_identity.txt`](results/native_v2_seed1_identity.txt): Bitwise verification log demonstrating non-determinism spread.

### Core Software Modules
- [`lenmod/operator.py`](lenmod/operator.py): Length-Invariant Cross-Attention generator and `swap_time_mixers`.
- [`lenmod/invariant.py`](lenmod/invariant.py): Multi-head attention implementation over canonical learned queries.
- [`lenmod/ablate.py`](lenmod/ablate.py): Implementation of Arms C (Frozen Dense) and D (Fixed Pooling).
- [`lenmod/hooks.py`](lenmod/hooks.py): PyTorch forward hooks for non-intrusive generation fidelity capture.
- [`lenmod/trainer.py`](lenmod/trainer.py): Single-GPU trainer with gradient accumulation and complete-data validation.
- [`lenmod/transfer.py`](lenmod/transfer.py): Selective state-dict transfer excluding dataset-specific projections.
- [`lenmod/extractors/clip_extractor.py`](lenmod/extractors/clip_extractor.py): Verified OpenAI CLIP ViT-B/32 feature extractor.
- [`run.py`](run.py): 7-step build-order experiment runner.
- [`kaggle/`](kaggle/): released-code grid (`run_upstream.py`, `run_grid.py`), `summarize.py`, `analyze.py` (exact tests); steps in `kaggle/README.md`.
- [`tools/eval_upstream_ckpt.py`](tools/eval_upstream_ckpt.py): scores an upstream checkpoint three ways (shipped, test random, six-case forced).

### Test Automation Suite (35 Tests; several need the data files, `pretrained/mosei.pt` or CUDA)
- [`tests/test_dead_prompts.py`](tests/test_dead_prompts.py): Proves missing-type prompt initialization bug.
- [`tests/test_operator.py`](tests/test_operator.py): Asserts exact parameter constancy ($46,980$) across sequence lengths.
- [`tests/test_hooks.py`](tests/test_hooks.py): Asserts CKA mathematical symmetry and hook capture fidelity.
- [`tests/test_transfer.py`](tests/test_transfer.py): Verifies backbone layer freezing and 5 missing projection keys.
- [`tests/test_memory.py`](tests/test_memory.py): Verifies batch 16 peak VRAM within 12 GB card bounds.
- [`tests/test_clip_extractor.py`](tests/test_clip_extractor.py): Validates CLIP extractor against reference weights.
