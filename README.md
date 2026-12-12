# Adversarial ML on CIFAR-10: GA and GP black-box attacks vs. an ensemble defense

This project attacks a CIFAR-10 image classifier using two evolutionary methods, a **Genetic Algorithm (GA)** and **Genetic Programming (GP)**, and then tests whether an **ensemble of CNNs** defends against them.

- **Black-box attacks:** they can only send images to the model and read its outputs. Every image sent counts as one query.
- **Untargeted:** any wrong class counts as success.
- **Perturbation limit:** no pixel may change by more than **ε = 8/255** (L∞).

| | Result |
|---|---|
| Baseline (ResNet-18) clean test accuracy | **94.43%** |
| GA attack on the baseline (700 test images) | **98.43% attack success**, 2,362 queries per image |
| GP attack on the baseline (one program, 700 unseen images) | **85.14% attack success** with `checkerboard(x, cell=1px)` |
| Ensembles, clean test accuracy | hard voting 94.90% · soft voting 95.06% · stacking **95.07%** |
| Baseline GA examples transferred to the ensembles | only **8.4–9.1%** success |
| GA run directly on soft voting / stacking | **92%** success (baseline on the same images: 96%) |
| GA run directly on hard voting (label-only output) | **47%** success, 6,139 queries per image |

**Main finding.** The ensemble improves clean accuracy and blocks attacks crafted on a different model. Against an attacker who queries the ensemble directly, it gives little protection. The only large gain comes from hiding the output probabilities (hard voting), not from combining models.

📄 **Full report:** [`Project_A_Report.md`](Project_A_Report.md), with every setting, formula, number and figure.
📊 **Results tables (Word):** [`CIFAR10_Full_Results_ProjectA_final.docx`](CIFAR10_Full_Results_ProjectA_final.docx)

---

## Repository structure

```
.
├── README.md
├── Project_A_Report.md                      # full technical report
├── CIFAR10_Full_Results_ProjectA_final.docx # results tables and figures (Word)
├── notebooks/
│   ├── stage1_baseline.ipynb                # data splits, ResNet-18 baseline, attack images
│   ├── stage1b_leakage_audit.ipynb          # optional: duplicate / leakage / calibration checks
│   ├── stage2_ga_attack.ipynb               # Genetic Algorithm attack
│   ├── stage3_gp_attack.ipynb               # Genetic Programming attack
│   ├── stage4_ensemble_members.ipynb        # trains VGG-16-BN, MobileNetV2, DenseNet-121
│   └── stage5_ensemble_evaluation.ipynb     # ensembles + transfer and direct attacks + final tables
└── report_figures/                          # all figures used in the report
```

Each notebook writes its helper module into `project/` when it runs (`common.py`, `attacks.py`, `gp.py`, `zoo.py`), so the notebooks are self-contained.

Trained models and large outputs are **not** stored in the repository, because GitHub limits files to 100 MB. Running the notebooks recreates them.

---

## Pipeline

```
Stage 1  baseline + data splits + fixed attack images
   ├── Stage 1b leakage audit (optional)
   ├── Stage 2  GA attack on the baseline
   ├── Stage 3  GP attack on the baseline
   └── Stage 4  train 3 ensemble members
            └── Stage 5  ensembles + final evaluation (needs Stages 1–4)
```

### Stage 1: Data and baseline
- **Data:** CIFAR-10 split into **45,000 train / 5,000 holdout** (500 per class, seed 0) and the **10,000** official test images.
- **Model:** ResNet-18 (CIFAR version, 11.17 M parameters). Normalization is the first layer inside the model, so inputs are in [0, 1].
- **Training:** SGD with Nesterov momentum 0.9, lr 0.1, 2 warm-up epochs then cosine decay, weight decay 5e-4, batch 256, **100 epochs**, crop and flip augmentation, mixed precision.
- **Results:** test accuracy **94.43%**, holdout accuracy 95.12%.
- **Attack images:** **1,000 correctly classified test images** (100 per class), split into GP-train 200 / validation 100 / **test 700**.
- **Frozen model:** identified by its SHA-256 hash, which every later notebook checks.
- **`BlackBoxModel` wrapper:** the only way the attacks reach the model. It has no gradients, counts queries, validates inputs, and supports a score mode and a label-only mode.

### Stage 2: GA attack
Each image gets its own GA search for a perturbation.

| Component | Setting |
|---|---|
| Chromosome | ±1 signs on r×r blocks per colour channel, **coarse to fine**: r = 4 → 8 → 16 → 32 (48 → 3,072 genes) |
| Decoding | δ = ε · nearest_upsample(signs), so every pixel moves by exactly ±ε |
| Fitness | −max(margin, 0) − 0.1 · L2/(ε√3072), with margin = log p_true − max_other log p |
| Selection | tournament k = 3, elitism 2 |
| Crossover | block-wise uniform, p = 0.7 |
| Mutation | sign flip, p = 0.1. It decays ×0.8 after 5 generations without improvement; at the minimum, the search moves to the next finer scale |
| Population and budget | population 20; at most 10,000 queries per image; stops 5 generations after the first success |

Design history: v1 (Gaussian genes) reached **46.6%** success, v2 (sign genes) **53.0%**, and the final coarse-to-fine version **98.4%**.

| Query budget | 100 | 500 | 1,000 | 2,000 | 5,000 | 10,000 |
|---|---|---|---|---|---|---|
| GA success | 21.0% | 35.1% | 40.7% | 51.9% | 84.3% | **98.4%** |

### Stage 3: GP attack
GP evolves **one program**, a tree of image operations, that turns any image into an adversarial one.

| Part | Setting |
|---|---|
| Terminals | the input image `x`, plus random constants inside each operation |
| Functions (10) | gaussian_blur, sharpen, sine_grating, checkerboard, brightness, contrast, color_shift, posterize, blend, edge_masked_blend |
| Perturbation limit | x_adv = clip(x + ε · tanh((P(x) − x)/ε)) |
| Fitness | ASR + 0.1 · mean sigmoid(−margin) − 0.05 · size/40 − 0.02 · L2 |
| Settings | population 200, 40 generations, tournament k = 5, crossover 0.8, subtree mutation 0.1, parameter mutation 0.08, max depth 7, max 40 nodes |
| Diversity | clone penalty, 10% random immigrants, duplicate detection |

**Best program:** `checkerboard(x, cell=1px)`, a ±ε one-pixel checkerboard that works on any image.

| GP-train | Validation | **Unseen test (700)** |
|---|---|---|
| 88.0% | 84.0% | **85.14%** |

### Stage 4: Ensemble members
All members were trained with the same recipe as the baseline, for 60 epochs each.

| Member | Parameters | Test accuracy |
|---|---|---|
| VGG-16-BN | 14.72 M | 92.92% |
| MobileNetV2 | 2.30 M | 93.03% |
| DenseNet-121 | 6.96 M | 94.62% |

Pairwise disagreement between members is 6.6–7.2%. All three are wrong on only 2.43% of test images.

### Stage 5: Ensemble defense and final evaluation
The three combination rules:
- **Hard voting:** majority of the members' labels; only the label is visible to the attacker.
- **Soft voting:** average of the members' probabilities.
- **Stacking:** logistic regression on the 30 member probabilities, trained on the 5,000 holdout images.

Each ensemble is tested on clean images, on the baseline's adversarial images (**transfer**), and with GA and GP run **directly** against it.

| Target | Attack | Setting | N | Adv. accuracy | **Attack success** | Mean L2 | Queries / image |
|---|---|---|---|---|---|---|---|
| Baseline | GA | direct | 700 | 1.57% | **98.43%** | 1.719 | 2,362 |
| Baseline | GP | direct | 700 | 14.86% | **85.14%** | 1.720 | 1,060 (amortized) |
| Hard voting | GA | transfer | 700 | 89.86% | 9.10% | 1.714 | — |
| Hard voting | GA | direct, label-only | 100 | 53.00% | **47.00%** | 1.727 | 6,139 |
| Hard voting | GP | direct, label-only | 700 | 31.71% | 68.35% | 1.718 | 370 (amortized) |
| Soft voting | GA | transfer | 700 | 90.29% | 8.41% | 1.709 | — |
| Soft voting | GA | direct | 100 | 8.00% | **92.00%** | 1.726 | 3,380 |
| Soft voting | GP | direct | 700 | 32.43% | 67.68% | 1.713 | 380 (amortized) |
| Stacking | GA | transfer | 700 | 89.71% | 8.73% | 1.712 | — |
| Stacking | GA | direct | 100 | 8.00% | **92.00%** | 1.721 | 3,397 |
| Stacking | GP | direct | 700 | 26.86% | 72.93% | 1.712 | 362 (amortized) |

All attacks satisfy L∞ = 8/255, and every adversarial image was re-verified independently. On the same 100 images used for the direct GA attacks, the baseline's success rate is 96%. The complete table is in the report.

---

## Figures

| GA adversarial examples | GP adversarial examples |
|---|---|
| ![GA examples](report_figures/s2_fig_examples.png) | ![GP examples](report_figures/s3_fig_examples.png) |

![Attack success comparison](report_figures/s5_fig_asr_comparison.png)
*Attack success on the baseline and the three ensembles: transfer from the baseline vs. direct attack.*

---

## How to run

The notebooks are written for **Kaggle** (GPU **T4**, Internet **on** to download CIFAR-10).

1. Upload a notebook to Kaggle and set the accelerator to GPU T4.
2. Run the notebooks in order. For each later stage, attach the earlier notebooks' outputs with *Add Input → Your Work*:

| Order | Notebook | Needs outputs of | Time on a T4 |
|---|---|---|---|
| 1 | `stage1_baseline.ipynb` | — | ≈ 25 min |
| 1b | `stage1b_leakage_audit.ipynb` (optional) | Stage 1 | a few min |
| 2 | `stage2_ga_attack.ipynb` | Stage 1 | ≈ 65 min |
| 2 | `stage3_gp_attack.ipynb` | Stage 1 | ≈ 10 min |
| 2 | `stage4_ensemble_members.ipynb` | Stage 1 | ≈ 90 min |
| 3 | `stage5_ensemble_evaluation.ipynb` | Stages 1, 2, 3, 4 | ≈ 30–60 min |

- Stages 2, 3 and 4 are independent, so they can run at the same time.
- Each notebook has a `QUICK_TEST` flag at the top. Set it to `True` for a few-minute smoke test.
- Inputs are found automatically under `/kaggle/input/`. Stage 5 lists any missing stage by name.

To run outside Kaggle, you need Python 3.10+, PyTorch with CUDA, torchvision, NumPy, pandas, matplotlib and scikit-learn. Adjust the input and output paths in the first cells.

**Software used:** Python 3.13, PyTorch 2.11, torchvision 0.26, NumPy 2.1, scikit-learn, on a Tesla T4.

---

## Limitations

- Each configuration was run once with one seed, so there are no confidence intervals.
- The direct GA on the ensembles used 100 images, not 700.
- The label-only GA is a simple decision-based attacker.
- Only untargeted L∞ attacks at ε = 8/255 were studied.
- Using the full ε budget leaves a faint block or checkerboard texture in flat image regions.

See section 13 of the [full report](Project_A_Report.md) for details.
