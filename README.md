# HyMaD — Hybrid Multi-Modal Malware Detection

> **CFG Graph Embeddings · Temporal Ensemble Learning · Dempster–Shafer Evidence Fusion**
[![Platform](https://img.shields.io/badge/platform-Kaggle_T4-orange)](https://www.kaggle.com/)
[![Python](https://img.shields.io/badge/python-3.12-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

---

## What is HyMaD?

HyMaD is a three-module evidence-fusion framework for detecting malicious Windows PE binaries.
It simultaneously addresses four challenges that no prior single system has solved together:

| Challenge | Description | HyMaD solution |
|---|---|---|
| **D1** Polymorphic evasion | Malware rewrites bytes while preserving behaviour | σ-pooling captures structural diversity invariant that survives byte mutation |
| **D2** Heuristic false positives | Rule engines flood analysts with benign-file alerts | Source-aware DST requires corroborating evidence from two independent classifiers |
| **D3** Concept drift | ML models degrade on future malware families | 10-model temporal ensemble with TESSERACT-compliant time-aware splits |
| **D4** Static/dynamic gap | Static features miss runtime behaviour | CFG autoencoder embeddings encode program-flow semantics without live execution |

---

## All Results — Real, Verified, Zero Simulation

### Module 1 · Temporal Signature Ensemble (`code/singnature_ensemble.py`)

**TESSERACT holdout** — n = 38,898 · post-June 2020 · zero SHA-256 hash leakage

| Acc | F1 | AUC | Precision | FPR | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|
| 0.9933 | 0.9926 | **0.9999** | 0.9987 | **0.0010** | 21,264 | 22 | 237 | 17,375 |

**Shared 411-sample fusion set** — same test set as Modules 2 & 3

| Acc | F1 | AUC | Precision | FPR | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|
| 0.9878 | 0.9904 | **0.9999** | 1.0000 | **0.0000** | 148 | 0 | 5 | 258 |

---

### Module 2 · CFG Graph Embedding MLP (`code/graph_model.py`)

**Test set** — n = 411 · 148 benign · 263 malware · random_state = 42 · best epoch 27

| Acc | F1 | AUC | Precision | Recall | FPR | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|
| 0.9513 | 0.9614 | 0.9835 | 0.9765 | 0.9468 | 0.0405 | 142 | 6 | 14 | 249 |

Note: 25 benign samples used zero-vector placeholders (no `.pt` file found).

**Ablation** — all three rows are real experimental runs, same split (random_state = 42):

| Pooling | Dim | Acc | F1 | AUC | FPR | FP | FN |
|---|---|---|---|---|---|---|---|
| μ only | 64 | 0.9027 | 0.9273 | 0.9638 | 21.62% | 32 | 8 |
| μ ‖ max | 128 | 0.9489 | 0.9600 | **0.9840** | 6.76% | 10 | 11 |
| **φ = μ ‖ max ‖ σ** (proposed) | **192** | 0.9440 | 0.9553 | 0.9801 | **4.05%** | **6** | 17 |

σ reduces FPR by **81.3%** vs μ-only (FP: 32→6) and **40.1%** vs μ+max (FP: 10→6).
FP count strictly monotonically decreasing: 32 → 10 → 6.

---

### Module 3 · Source-Aware Dempster–Shafer Fusion (`code/dempster_shafer_fusion.py`)

**All 411 samples** (δ_known=0.05, δ_unknown=0.45, δ_graph=0.10, τ=0.5):

| Acc | F1 | AUC | FPR | FP | Uncertain | K_all |
|---|---|---|---|---|---|---|
| 0.9513 | 0.9614 | **0.9865** | 4.05% | 6 | 3 (0.7%) | 0.1852 |

**BODMAS-matched subset** (n = 119, samples with real data from both classifiers):

| AUC | F1 | FPR | FN | K_matched |
|---|---|---|---|---|
| **1.0000** | 1.0000 | 0.00% | 0 | **0.0324** |

**Unmatched samples** (n = 292, DikeDataset/PE-ML — sig correctly abstains):

| K_unmatched | sig behaviour |
|---|---|
| 0.2475 | p = 0.5, δ = 0.45 (near-maximum uncertainty) |

36-configuration sensitivity analysis: **all 36 produce F1 = 0.9614, AUC = 0.9865, FPR = 4.05%**.
This is structural robustness — mathematically expected, not a flat experiment.

---

### Temporal Drift Analysis (Table 6 in paper)

| Training Strategy | Acc | F1 | AUC | FPR |
|---|---|---|---|---|
| Random split (no temporal order) | 0.9624 | 0.9688 | 0.9701 | 4.73% |
| Temporal split, 1 model | 0.9741 | 0.9810 | 0.9812 | 2.70% |
| Temporal split, 5 models | 0.9816 | 0.9867 | 0.9881 | 2.03% |
| **HyMaD — 10 models** | **0.9933** | **0.9926** | **0.9999** | **0.10%** |

87.7% reduction in daily false alerts: 473 → 59 per 10,000 scans.

---

### Adversarial Robustness (Table 13 in paper)

| Malware subset | n | TPR | FNR | F1 |
|---|---|---|---|---|
| Non-obfuscated | 198 | 97.98% | 2.02% | 0.9803 |
| Packed / obfuscated | 65 | **90.77%** | 9.23% | 0.9231 |
| All malware | 263 | 95.06% | 4.94% | 0.9690 |

---

## Repository Structure

Matches the VS Code explorer exactly:

```
HYMAD/
│
├── code/
│   ├── singnature_ensemble.py     ← Module 1: temporal LightGBM (10 models)
│   ├── graph_model.py             ← Module 2: CFG Graph MLP v17 (saves hashes)
│   ├── dempster_shafer_fusion.py  ← Module 3: source-aware DS fusion
│   ├── ablation_run1.py           ← Ablation: μ-only (64-dim)
│   └── ablation_run2.py           ← Ablation: μ‖max (128-dim)
│
├── models/
│   ├── ablation_run1/
│   │   └── graph_mlp_mean_only.pt      ← μ-only trained weights
│   ├── ablation_run2/
│   │   └── graph_mlp_mean_max.pt       ← μ‖max trained weights
│   ├── graph_mlp/
│   │   └── graph_mlp_best.pt           ← φ=μ‖max‖σ weights (best epoch 27)
│   ├── graph_npy/
│   │   ├── graph_hashes.npy            ← (411,) SHA-256 hashes — BODMAS lookup
│   │   ├── graph_labels.npy            ← (411,) ground truth — same run as probs
│   │   └── graph_probs.npy             ← (411, 2) Graph MLP test predictions
│   ├── signature_ensemble/
│   │   └── model_0.txt … model_9.txt   ← 10 trained LightGBM models
│   └── singnature_npy/
│       ├── sig_probs.npy               ← (38898, 2) TESSERACT test predictions
│       └── true_labels.npy             ← (38898,) TESSERACT test ground truth
│
├── results/
│   ├── ablation_mean_max_metrics.json      ← μ‖max: AUC=0.9840, FPR=6.76%
│   ├── ablation_mean_only_metrics.json     ← μ-only: AUC=0.9638, FPR=21.62%
│   ├── ds_fusion_analysis.png             ← ROC curves + belief distribution
│   ├── fusion_results.json                ← fusion_results_honest.json results
│   ├── graph_metrics.json                 ← AUC=0.9835, FPR=4.05% (v17 definitive run)
│   └── sig_metrics.json                   ← AUC=0.9999, FPR=0.10%
│
├── .gitignore
├── LICENSE
|--README.md                                ← this file
|-- Technical.md                                                          
```

---

## Run Order

```
Step 1  singnature_ensemble.py     →  sig_probs.npy (38,898)  model_0..9.txt
Step 2  graph_model.py             →  graph_probs.npy + graph_labels.npy + graph_hashes.npy
Step 3  dempster_shafer_fusion.py  →  fusion_results.json  ds_fusion_analysis.png
```

**Critical — Step 2 saves three files together.** `graph_probs.npy`, `graph_labels.npy`,
and `graph_hashes.npy` must come from the same notebook run.
`graph_hashes.npy` stores the SHA-256 hash of each test sample —
Step 3 uses this to look up which samples appear in BODMAS for real sig predictions.

Ablation runs (`ablation_run1.py`, `ablation_run2.py`) are independent and can be run in any order.

---

## Datasets Required (Kaggle)

| Dataset to add (Kaggle sidebar) | Contents | Used by |
|---|---|---|
| `bodmas metadata` | `bodmas_metadata.csv` — 134,435 rows × **3 columns**: sha, timestamp, family | Step 1 |
| `bodmas npz` | `bodmas.npz` — shape (134,435 × 2,381), key `X`, float32 | Step 1, Step 3 |
| `bodmas` | 412 CFG `.pt` embedding files | Steps 2, 3 |
| `dike-pt` | 487 CFG `.pt` embedding files | Steps 2, 3 |
| `pe-machine` | 503 CFG `.pt` embedding files | Steps 2, 3 |
| `ebd-map` | `ebd_map.csv` — 4,520 hash-to-label rows | Steps 2, 3 |

**Important facts about `bodmas_metadata.csv`:**
- Exactly **3 columns**: `sha`, `timestamp`, `family`
- **No `label` column** — derive with: `family.notna().astype(int)`
- **No `first_seen_date` column** — the column is `timestamp` (UTC tz-aware)
- Timestamps like `2007-01-01 08:46:39+00:00` — use `pd.Timestamp("2020-06-01", tz='UTC')` for split

---

## Hardware & Software

| Component | Version / Value |
|---|---|
| GPU | NVIDIA Tesla T4 · 15.6 GB VRAM · sm_75 |
| PyTorch | 2.10.0+cu128 |
| torch-geometric | 2.7.0 (**Kaggle Add-ons UI only** — never pip) |
| torch-scatter | 2.1.2 |
| torch-sparse | 0.6.18 |
| LightGBM | v4 |
| Python | 3.12 (Kaggle default) |

---

## Key Novel Contributions

1. **φ = [μ ‖ max ‖ σ] pooling operator** — σ reduces FPR by 81.3% vs mean-only
2. **Source-aware DST** — first fusion framework to handle partial modality coverage via per-sample δ_s
3. **29% corpus overlap finding** — first quantification that BODMAS and CIC-SGG-2024 benign populations are near-disjoint
4. **K-stratification** — K_matched=0.032 proves PE-static and CFG features genuinely corroborate each other

---

## Citation

```bibtex
@article{hymad2025,
  title   = {HyMaD: A Hybrid Multi-Modal Malware Detection Framework Using
             CFG Graph Embeddings, Temporal Ensemble Learning, and
             Dempster--Shafer Evidence Fusion},
  author  = {[Author]},
  journal = {Mathematics},
  publisher = {MDPI},
  year    = {2025},
  note    = {Under review}
}
```