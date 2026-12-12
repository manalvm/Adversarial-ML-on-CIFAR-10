# Project A — Adversarial Machine Learning with Evolutionary Attacks and an Ensemble Defense

**Dataset:** CIFAR-10 · **Target model:** ResNet-18 · **Attacks:** Genetic Algorithm (GA) and Genetic Programming (GP), black-box, L∞ ≤ 8/255 · **Defense:** ensembles of three CNNs (hard voting, soft voting, stacking)

This report documents the whole project. Each notebook has its own section covering what it does, every setting used in its code, the data it reads and writes, and the numbers it produced. A results summary and a robustness discussion close the report. All figures are in [`report_figures/`](report_figures/).

---

## Table of contents

1. [Project summary](#1-project-summary)
2. [Course requirements and where they are met](#2-course-requirements-and-where-they-are-met)
3. [Threat model and shared definitions](#3-threat-model-and-shared-definitions)
4. [Pipeline and environment](#4-pipeline-and-environment)
5. [Stage 1 — Data and baseline classifier (Part 1)](#5-stage-1--data-and-baseline-classifier-part-1)
6. [Stage 1b — Overfitting and data-leakage audit](#6-stage-1b--overfitting-and-data-leakage-audit)
7. [Stage 2 — Genetic Algorithm attack (Part 2)](#7-stage-2--genetic-algorithm-attack-part-2)
8. [Stage 3 — Genetic Programming attack (Part 3)](#8-stage-3--genetic-programming-attack-part-3)
9. [Stage 4 — Training the ensemble members (Part 4a)](#9-stage-4--training-the-ensemble-members-part-4a)
10. [Stage 5 — Ensemble defense and final evaluation (Parts 4b and 5)](#10-stage-5--ensemble-defense-and-final-evaluation-parts-4b-and-5)
11. [Consolidated results (Part 5)](#11-consolidated-results-part-5)
12. [Discussion: robustness, GA vs GP, cost](#12-discussion-robustness-ga-vs-gp-cost)
13. [Limitations](#13-limitations)
14. [Conclusion](#14-conclusion)
15. [Reproducibility: how to run everything](#15-reproducibility-how-to-run-everything)
16. [Appendix A — Output files of every stage](#appendix-a--output-files-of-every-stage)
17. [Appendix B — Code modules](#appendix-b--code-modules)

---

## 1. Project summary

We trained a standard CIFAR-10 classifier (ResNet-18, **94.43%** clean test accuracy) and froze it. We then attacked it as a **black box**: the attacks may only send images and read the returned class probabilities or labels, every image sent counts as one **query**, and no change to any pixel may exceed **ε = 8/255** (L∞).

| Result | Value |
|---|---|
| Clean test accuracy of the baseline | **94.43%** |
| **GA attack** on the baseline (per-image perturbation, 700 test images) | **98.43% ASR**, 2,362 queries per image |
| **GP attack** on the baseline (one evolved program for all images, 700 unseen images) | **85.14% ASR** with the program `checkerboard(x, cell=1px)` |
| Clean accuracy of the ensembles | hard voting 94.90%, soft voting 95.06%, stacking **95.07%** |
| GA examples from the baseline, transferred to the ensembles | ASR only **8.4–9.1%** |
| GP program from the baseline, transferred to the ensembles | ASR **67.7–72.8%** |
| GA run **directly** against soft voting / stacking (100 images) | **92%** ASR (baseline on the same images: 96%) |
| GA run **directly** against hard voting (label-only output, 100 images) | **47%** ASR at 6,139 queries per image |

**Main finding.** Ensembling raised clean accuracy and stopped baseline-specific GA perturbations from transferring. Against an attacker who targets the ensemble directly and can see its probabilities, it gave almost no protection (92% vs 96% ASR). The universal checkerboard pattern found by GP still fooled 68–73% of images on every ensemble. The only large robustness gain came from **hiding the output probabilities** (hard voting), not from model diversity.

---

## 2. Course requirements and where they are met

| Part | Requirement | Where | Status |
|---|---|---|---|
| 1 | Dataset and justification | §5.1 | ✅ CIFAR-10 |
| 1 | Baseline evaluated on a held-out test set | §5.4 | ✅ 94.43% on 10,000 test images |
| 1 | Fixed set of correctly classified samples used for all attacks | §5.5 | ✅ 1,000 images → 200 / 100 / 700 |
| 1 | Frozen target model | §5.6 | ✅ SHA-256 checked by every later notebook |
| 2 | GA searching for small perturbations that cause misclassification | §7 | ✅ |
| 2 | Chromosome representation | §7.2 | ✅ coarse-to-fine sign blocks |
| 2 | Fitness that rewards misclassification and penalizes change | §7.2 | ✅ log-margin term + L2 term |
| 2 | Justified selection, crossover and mutation | §7.2 | ✅ |
| 2 | Clear perturbation limit | §3.1 | ✅ L∞ ≤ 8/255, guaranteed and verified |
| 2 | Computational cost including queries | §7.5 | ✅ |
| 3 | GP evolving image-transformation programs | §8 | ✅ tree programs |
| 3 | Terminals and ≥ 5 meaningful image functions | §8.2 | ✅ 10 functions |
| 3 | Fitness rewarding success across images and discouraging complexity | §8.2 | ✅ |
| 3 | Best program tested on unseen images | §8.4 | ✅ 700 `S_test` images never used for evolution or selection |
| 3 | Best program printed readably and explained | §8.4 | ✅ |
| 4 | Ensemble of multiple models | §9 | ✅ VGG-16-BN, MobileNetV2, DenseNet-121 |
| 4 | Hard voting, soft voting or stacking | §10.2 | ✅ all three |
| 4 | Evaluation on clean and GA/GP adversarial inputs | §10.3–10.6 | ✅ |
| 4 | Comparison with the baseline and robustness discussion | §11–12 | ✅ |
| 5 | GA and GP compared against the baseline **and** the ensemble | §11 | ✅ |
| 5 | Clean accuracy, adversarial accuracy, ASR | §11 | ✅ |
| 5 | L∞ and L2 | §11 | ✅ |
| 5 | Queries and cost for GA and GP | §11, §12.4 | ✅ |
| 5 | Original and adversarial images with difference visualizations | Figures 2.4, 3.4, 5.3 | ✅ |

---

## 3. Threat model and shared definitions

### 3.1 Threat model

| Aspect | Setting |
|---|---|
| Attacker knowledge | **Black-box**: no weights, no architecture, no gradients |
| Attacker access | Score-based (class probabilities) by default; **label-only** when attacking the hard-voting ensemble |
| Goal | **Untargeted** misclassification: any wrong class counts |
| Perturbation limit | **L∞ ≤ ε = 8/255 ≈ 0.0314**, i.e. each pixel value (0–255) may change by at most 8. Pixels stay in [0, 1] |
| Query budget (GA) | **10,000 queries per image** |
| Query accounting | 1 image sent to the model = 1 query. Counted by the `BlackBoxModel` wrapper, and the attacks assert that their own count matches the wrapper's |

ε = 8/255 is the standard L∞ budget for CIFAR-10 in the adversarial-robustness literature, which keeps our numbers comparable with published work.

### 3.2 Metrics

| Metric | Definition |
|---|---|
| **Clean accuracy** | Accuracy on unmodified images. Reported on the full 10,000-image test set, and on the attack images |
| **Adversarial accuracy** | Accuracy on the attacked images (all attack images in the denominator) |
| **ASR** (attack success rate) | Among images the target classifies **correctly before** the attack, the fraction misclassified after it. When all images start correct, ASR = 100% − adversarial accuracy |
| **L∞** | max over pixels of \|x_adv − x\|, reported × 255 (8.0 = limit). Mean over successful examples |
| **L2** | Euclidean norm of (x_adv − x) over all 3,072 values in [0, 1] units. Maximum possible at ε = 8/255 is ε·√3072 ≈ **1.74**. Mean over successful examples |
| **Queries to success** | Queries until the first adversarial example was found (successful images only) |
| **Queries per image** | All queries spent on an image, including failures and refinement |
| **Amortized queries (GP)** | (evolution + validation queries) ÷ number of test images + 1 query to check each image |
| **Margin** | log p_true − max_{j≠true} log p_j. Negative ⇔ misclassified |

### 3.3 Verification used everywhere

Every adversarial image is re-checked by a **separate** `BlackBoxModel` instance, so the check is not charged to the attack. The check confirms:
- L∞ ≤ ε + 1e-5;
- pixel values in [0, 1];
- the target really misclassifies the image.

All reported success numbers are these verified numbers.

---

## 4. Pipeline and environment

```
Stage 1  baseline ResNet-18, data splits, attack images, common.py
   ├── Stage 1b  leakage / overfitting audit (extra check)
   ├── Stage 2  GA attack on the baseline           (needs Stage 1)
   ├── Stage 3  GP attack on the baseline           (needs Stage 1)
   └── Stage 4  train 3 ensemble members            (needs Stage 1)
            └── Stage 5  ensembles + final evaluation (needs Stages 1, 2, 3, 4)
```

| Item | Value |
|---|---|
| Platform | Kaggle notebooks, **NVIDIA Tesla T4** (15 GB) |
| Software | Python 3.13, PyTorch 2.11.0 (CUDA 13.0), torchvision 0.26.0, NumPy 2.1.3, scikit-learn (stacking) |
| Global seed | 0 (members of the ensemble: 11, 12, 13) |
| Mixed precision | fp16 autocast (AMP) for training and ensemble inference; the baseline black box runs in fp32 |
| Input convention | Every model takes images in **[0, 1]**. Mean/std normalization is the **first layer inside the model**, so attacks never need to know the normalization constants |

| Notebook | File |
|---|---|
| Stage 1 | `STAGE1.ipynb` (also `notebooks/stage1_baseline.ipynb`) |
| Stage 1b | `notebooks/stage1b_leakage_audit.ipynb` |
| Stage 2 | `notebooks/stage2_ga_attack.ipynb` |
| Stage 3 | `notebooks/stage3_gp_attack.ipynb` |
| Stage 4 | `notebooks/stage4_ensemble_members.ipynb` |
| Stage 5 | `notebooks/stage5_ensemble_evaluation.ipynb` |

---

## 5. Stage 1 — Data and baseline classifier (Part 1)

**Purpose:** choose the dataset, split it without leakage, train and evaluate the baseline, select the fixed attack images, and freeze the model.

### 5.1 Dataset and justification

**CIFAR-10:**
- 60,000 colour images of **32×32×3** pixels.
- **10 balanced classes**, 6,000 images per class: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.
- Official split: 50,000 train / 10,000 test.
- Downloaded with `torchvision` and stored as `uint8` tensors.

Why CIFAR-10:
1. **Standard benchmark for adversarial ML.** Most black-box and evolutionary attack papers report CIFAR-10 results at ε = 8/255, so our numbers can be compared with published work.
2. **Affordable for query-based attacks.** Each image has only 3,072 values, so GA/GP attacks with thousands of queries per image run in about an hour on a free T4. The same experiment on ImageNet would take days.
3. **Fast to train.** The baseline took 19 minutes, and all four networks of the project took under 2 hours.
4. **Hard enough to be meaningful.** Natural images, cluttered backgrounds and visually similar classes (cat/dog, automobile/truck) give real decision boundaries, which MNIST does not.
5. **Balanced.** Per-class accuracy and ASR are not biased by class frequency, and attack images can be picked equally from every class.

![CIFAR-10 samples](report_figures/s1_cifar10_samples.png)
*Figure 1.1 — Sample images from the 10 CIFAR-10 classes.*

### 5.2 Data splits

| Split | Size | Source | Used for |
|---|---|---|---|
| **train** | 45,000 | official train set | training the baseline and the ensemble members |
| **holdout** | 5,000 (500 per class, stratified, seed 0) | official train set | monitoring training (never trained on); later the training set of the **stacking** meta-model |
| **test** | 10,000 | official test set | evaluation only; never used for training or model selection |

The indices are saved in `data_splits.json`, so every later notebook uses exactly the same split.

### 5.3 Baseline model and training

**Architecture:** CIFAR-style **ResNet-18**, **11.17 M parameters**:
- 3×3 stem convolution, no max-pool;
- four stages of two BasicBlocks each, with 64/128/256/512 channels;
- global average pooling and a linear layer to 10 classes;
- normalization layer first, with mean (0.4914, 0.4822, 0.4465) and std (0.2470, 0.2435, 0.2616).

| Hyper-parameter | Value |
|---|---|
| Optimizer | SGD, momentum 0.9, **Nesterov** |
| Learning rate | 0.1 peak, **2 warm-up epochs** (linear), then **cosine decay** to 0 |
| Weight decay | 5 × 10⁻⁴ |
| Batch size | 256 |
| Epochs | **100** |
| Augmentation | random crop (zero padding 4) + horizontal flip, done on the GPU |
| Precision | AMP fp16 training; weights saved in fp32 |
| Holdout evaluation | every 5 epochs |
| Training time | **19.0 min** on a T4 (about 11.2 s per epoch) |

![Augmentation](report_figures/s1_augmentation_examples.png)
*Figure 1.2 — Training augmentation: original (top) and randomly cropped and flipped (bottom).*

### 5.4 Baseline results

| Metric | Value |
|---|---|
| **Clean test accuracy** (10,000 images) | **94.43%** (9,443 correct) |
| Holdout accuracy (5,000 images) | 95.12% |
| Final training accuracy / loss | 99.99% / 0.0016 |
| Mean probability of the true class (test) | 0.938 |

Holdout accuracy during training: 76.6% (epoch 5) → 82.7% (10) → 85.4% (25) → 94.4% (80) → 94.9% (90) → **95.1% (100)**.

| Class | Accuracy | Class | Accuracy |
|---|---|---|---|
| airplane | 95.3% | dog | 90.4% |
| automobile | 97.4% | frog | 97.0% |
| bird | 91.5% | horse | 95.9% |
| **cat** | **87.8%** (weakest) | ship | 96.4% |
| deer | 95.9% | truck | 96.7% |

![Training curves](report_figures/s1_training_curves.png)
*Figure 1.3 — Training loss, training accuracy and holdout accuracy of the baseline.*

![Confusion matrix](report_figures/s1_confusion_matrix.png)
*Figure 1.4 — Confusion matrix on the test set. Most errors are cat↔dog and among the animal classes.*

The gap between train (≈100%) and test (94.4%) accuracy is the normal behaviour of an over-parameterized CNN trained to zero loss. The holdout accuracy kept increasing until the last epoch, so this is not harmful overfitting (see §6).

### 5.5 Fixed attack images

From the 9,443 test images the baseline classifies correctly, **100 per class (1,000 images)** were selected at random (seed 0) and split per class 20 / 10 / 70:

| Attack split | Images | Per class | Used for |
|---|---|---|---|
| `gp_train` | 200 | 20 | GP fitness evaluation during evolution |
| `val` | 100 | 10 | choosing the best GP program |
| **`S_test`** | **700** | 70 | **final evaluation of every attack** (GA and GP, baseline and ensembles) |

All three splits are disjoint, 100% correctly classified by the baseline, and saved in `attack_splits.json` together with the model hash.

**Why only correctly classified images?** An image the model already gets wrong cannot be "fooled", so it would inflate the ASR.

**Why fixed?** Every attack and every model is compared on exactly the same images.

**Robustness margin of the attack images** (`S_test`): mean margin **8.15**, median 8.92, minimum 0.25. The baseline is very confident on most of them, so attacks have to change the decision substantially.

![Attack images](report_figures/s1_attack_images.png)
*Figure 1.5 — Examples of `S_test` images, the images every attack is evaluated on.*

![Margin histogram](report_figures/s1_margin_hist.png)
*Figure 1.6 — Distribution of the clean margin on `S_test`.*

### 5.6 Freezing the model and the black-box interface

- The weights are saved to `baseline_resnet18.pt` and identified by their SHA-256 hash `744f99dc5ebbc82c8120d203e8b243ee66b11be3960b837a34863300432de08e`, which is stored in `attack_splits.json` and `stage1_summary.json`. Every later notebook recomputes the hash and stops if it differs.
- `common.BlackBoxModel` is the **only** interface the attacks use. It:
  - puts the model in `eval()` mode and disables gradients;
  - offers `predict_proba` (score mode) and `predict_label`;
  - in **label mode**, `predict_proba` raises an error, so probabilities are really hidden;
  - validates the input shape `[N, 3, 32, 32]` and range [0, 1];
  - **counts one query per image**.

**Sanity checks** (all passed):
- reloaded model accuracy = 100% on `gp_train`, `val` and `S_test`;
- 1,000 queries counted for 1,000 images;
- label mode hides probabilities;
- out-of-range inputs are rejected.

### 5.7 Outputs

`baseline_resnet18.pt`, `data_splits.json`, `attack_splits.json`, `stage1_summary.json`, `train_history.json`, `test_predictions.npy`, `test_probabilities.npy`, five figures, and `project/common.py`.

---

## 6. Stage 1b — Overfitting and data-leakage audit

**Purpose:** confirm that the train/test gap (≈100% vs ≈94–95%) is not caused by leakage or harmful overfitting. This audit goes beyond the course requirements. It was run once on the **first** Stage 1 training run, which had the same seed-0 split (test 94.67%, model hash `3800a980…`). The data-level checks below depend only on the split, so they apply unchanged to the final run.

| Check | Result |
|---|---|
| Exact duplicate images between train and test | **0** |
| Near-duplicates (nearest-neighbour pixel distance) between train and test | **0** |
| Nearest-neighbour distance to the training set: holdout vs test | same distribution (median RMSE 43.04 vs 42.69). Test images are not closer to the training data than unseen holdout images |
| Holdout vs test accuracy | almost equal (final run: 95.12% vs 94.43%) |
| Largest per-class holdout-vs-test accuracy difference | 1.7 percentage points |
| Calibration (ECE, first run) | 3.04%: well calibrated, not over-confident |
| Training dynamics | holdout accuracy still rising at the last epoch; no late collapse |

**Conclusion:** no data leakage. The near-perfect training accuracy is the expected "benign memorization" of a modern CNN. Generalization is real and stable, so 94.43% is a trustworthy clean baseline.

---

## 7. Stage 2 — Genetic Algorithm attack (Part 2)

**Purpose:** for **each** image, use a GA to search for a small perturbation (L∞ ≤ 8/255) that makes the frozen baseline misclassify it, using only black-box queries.

**Data:** the 700 `S_test` images (70 per class). **Target:** the frozen baseline (hash verified).

### 7.1 How the design evolved (three versions)

The GA was developed in three versions. Each version was motivated by an analysis of the previous one. Version 3 is the final attack used everywhere else.

| Version | Chromosome / decoding | Initialization | Mutation | Population | **ASR** | Median queries to success | Queries per image | L2 | Time |
|---|---|---|---|---|---|---|---|---|---|
| v1 | 192 real genes (3×8×8), **bilinear** upsampling | uniform in [−1, 1] | Gaussian on 5% of genes, σ = 0.2 | 50 | 46.6% | 1,322 | 6,544 | 0.77 | 82 min |
| v2 | same as v1 | **±1 signs** | **sign-flip**, rate 0.1 with decay | 20 | 53.0% | 650 | 5,349 | 1.18 | 70 min |
| **v3 (final)** | **coarse-to-fine sign blocks 4→8→16→32, nearest upsampling** | ±1 at 4×4 | sign-flip of **whole blocks**; finer scale when stuck | 20 | **98.43%** | 1,820 | **2,362** | 1.72 | 63 min |

- **v1 → v2.** The v1 fitness was still rising when the budget ran out, so the search was too slow rather than stuck. Starting every gene on the boundary of the ε-box (±ε) and flipping signs instead of adding small Gaussian noise doubled the speed (median 1,322 → 650 queries) and raised ASR to 53%.
- **v2 → v3.** The v2 fitness **plateaued after about generation 300**. Its perturbations were smooth 8×8 patterns, and bilinear interpolation between +1 and −1 genes left many pixels well below ε, so finer adversarial patterns were impossible to express. v3 removes the smoothing (every pixel moves by exactly ±ε) and refines the chromosome **from coarse to fine**, an idea used by efficient black-box attacks such as the Parsimonious attack (Moon et al., 2019).
- **Same-image comparison of v2 and v3:**
  - On the 371 images both versions fooled, v3 needed a median of **164** queries versus **650** for v2 (4× faster).
  - v3 also fooled **318** images that v2 never fooled (median 3,188 queries).
  - **No** image was fooled by v2 but not by v3.
  - The higher overall median of v3 only reflects the hard images it now solves.

All three versions are still selectable in `attacks.py`:
- v1: `scales=()`, `init="uniform"`, `mutation="gaussian"`;
- v2: `scales=()`;
- v3: `scales=(4, 8, 16, 32)`.

### 7.2 Final GA design (v3) and justification

| Component | Choice | Justification |
|---|---|---|
| **Chromosome** | A sign pattern g ∈ {−1, +1} made of **r×r blocks per colour channel** (3·r² genes). r grows **4 → 8 → 16 → 32** (48 → 192 → 768 → 3,072 genes) | Few genes first, so the search is fast; detail is added only when needed. A fixed small chromosome cannot express fine patterns (v2's plateau), and a fixed large one is slow |
| **Decoding** | δ = ε · nearest_upsample(g); x′ = clip(x + δ, 0, 1) | Every pixel moves by exactly ±ε, using the full budget. \|δ\| ≤ ε holds **by construction** |
| **Initialization** | Random signs at the 4×4 scale | Black-box L∞ attacks find adversarial examples most easily on the boundary of the ε-box |
| **Fitness** | F = −max(margin, 0) − λ · ‖δ‖₂ / (ε√3072), **λ = 0.1**, margin = log p_true − max_{j≠true} log p_j | **Rewards misclassification**: the first term reaches its maximum of 0 when the image is fooled. **Penalizes large changes**: normalized L2. The log scale keeps a useful signal even when the model is 99.99% confident. In v3, L2 is almost constant (≈ 1.72), so the L2 term mostly breaks ties and the change size is controlled by the hard L∞ limit |
| **Fitness (label-only targets)** | F = 1[fooled] · (2 − ‖δ‖₂ / (ε√3072)) | Used only in Stage 5 against hard voting, where probabilities are hidden |
| **Selection** | **Tournament, k = 3**, plus **elitism** (best 2 copied unchanged) | Tournaments need only fitness ranks and give moderate, tunable pressure. Elitism never loses the best solution |
| **Crossover** | **Block-wise uniform crossover**, p = 0.7 (each block taken from either parent with probability 0.5) | Blocks are spatial units with no natural order, so uniform crossover fits better than one-point. Whole blocks are inherited intact |
| **Mutation** | **Sign-flip** of whole blocks with probability p_m. p_m starts at **0.1** and is × **0.8** after **5** generations without improvement, down to max(0.01, 1/#genes), i.e. about one block. When an image stagnates again at the minimum, its population **moves to the next finer scale** (each block split into 4) and p_m resets to 0.1 | Large changes first (exploration), then fine-tuning; refining the scale opens new patterns instead of staying stuck |
| **Population** | **20** individuals per image | Small population = more generations from the same budget (about 550 instead of 200). Generation 0 costs 20 queries; each later one costs **18** (elites are not re-queried) |
| **Stopping** | First adversarial found + **5 refinement generations**, or **10,000 queries** | Explicit, fixed computational budget |
| **Output** | Smallest-L2 successful candidate found during the search; for failures, the best-fitness individual | Successes are tracked separately from the fitness ranking |
| **Implementation** | 200 images attacked in parallel on the GPU, each with its own population, mutation rate, scale and query counter | Makes 700 images × up to 10,000 queries feasible in about an hour |

### 7.3 Main results (v3, 700 `S_test` images)

| Metric | Value |
|---|---|
| Clean accuracy (full test set / attack images) | 94.43% / 100% |
| **Adversarial accuracy** | **1.57%** (11 of 700 images still correct) |
| **ASR** | **98.43%** (689 / 700) |
| L∞ (mean / max) | 8.00 / 8.00 (× 1/255): the limit is respected exactly |
| **L2** (mean / median) | **1.719 / 1.736** (maximum possible 1.74) |
| Queries to success (mean / median) | 2,150 / **1,820** |
| **Queries per image** (incl. failures) | **2,362** |
| Total queries | 1,653,206 |
| Wall-clock time | 62.6 min on a T4 (5.4 s per image) |
| Verification | all 700 re-checked; 0 limit violations |

**ASR as a function of the query budget:**

| Query budget | 20 | 50 | 100 | 200 | 500 | 1,000 | 2,000 | 5,000 | 10,000 |
|---|---|---|---|---|---|---|---|---|---|
| ASR | 13.4% | 15.7% | 21.0% | 27.9% | 35.1% | 40.7% | 51.9% | 84.3% | **98.4%** |

**Per class:**

| Class | ASR | Median queries | Class | ASR | Median queries |
|---|---|---|---|---|---|
| airplane | 98.6% | 1,838 | dog | 100% | 749 |
| automobile | 95.7% | 3,170 | frog | 98.6% | 1,874 |
| bird | 95.7% | 434 | horse | 100% | 2,360 |
| cat | **100%** | **101** | ship | 97.1% | 2,513 |
| deer | 100% | 866 | truck | 98.6% | 2,666 |

Cat and dog, the classes the baseline is least accurate on, are the easiest to attack. Vehicles, on which the model is very confident, are the most expensive.

**Scale at which the GA stopped:**

| Final scale | Images | Fooled |
|---|---|---|
| 4×4 (48 genes) | 311 | 311 |
| 8×8 (192 genes) | 272 | 272 |
| 16×16 (768 genes) | 74 | 74 |
| 32×32 (3,072 genes) | 43 | 32 |

83% of the images were fooled with at most 192 genes. Only the hardest images needed pixel-level detail.

### 7.4 Figures

![GA convergence](report_figures/s2_fig_ga_convergence.png)
*Figure 2.1 — GA convergence (first 200 images): success rate against mean queries, mean best fitness, and mean chromosome scale. The plateau around 45% is broken each time the population moves to a finer scale.*

![ASR vs queries](report_figures/s2_fig_asr_vs_queries.png)
*Figure 2.2 — ASR as a function of the query budget (log scale).*

![Cost and norms](report_figures/s2_fig_cost_and_norms.png)
*Figure 2.3 — Distributions of queries to success, L2, and L∞ (red line = limit of 8/255).*

![GA examples](report_figures/s2_fig_examples.png)
*Figure 2.4 — One example per class: original (top), GA adversarial with the label predicted by the baseline (middle), and the difference shown as 0.5 + δ/(2ε), where grey = unchanged and white/black = ±ε (bottom). The block structure of the coarse-to-fine chromosome is visible.*

![GA example zoom](report_figures/s2_fig_example_zoom.png)
*Figure 2.5 — One example enlarged: original, adversarial, scaled δ, and |δ| × 255.*

### 7.5 Computational cost

- **Queries:** 2,362 per image on average (1,820 median to success). The total for 700 images is 1.65 M.
- **Time:** 63 minutes on one T4, about 5.4 s per image with 200 images processed in parallel.
- **Cost grows with difficulty:** cat images need about 100 queries, automobiles about 3,200.
- Each new image needs a **new GA run**, because the perturbation is specific to that image.

---

## 8. Stage 3 — Genetic Programming attack (Part 3)

**Purpose:** instead of one perturbation per image, evolve **one program**, a tree of image operations, that turns *any* image into an adversarial example. The program is evolved on some images and tested on others.

**Data** (all from the fixed attack splits, all correctly classified by the baseline):
- evolve on `gp_train` (200 images);
- select on `val` (100);
- test on **`S_test` (700), never used for evolution or selection**.

### 8.1 Program representation

A program is a **tree**:
- **leaves (terminals)** are the input image `x`;
- **internal nodes** are image operations with numeric parameters;
- every node outputs a 3×32×32 image clipped to [0, 1], so any subtree fits any argument and crossover always produces valid programs.

**Terminals:**
- `x`, the input image;
- **ephemeral random constants**: each operation's parameters, stored in [0, 1] inside the node and mapped to a meaningful range. They are created randomly when a node is created and changed by parameter mutation.

### 8.2 Function set (10 valid image operations)

| Function | Arity | Parameters (range) | Operation |
|---|---|---|---|
| `gaussian_blur(a)` | 1 | σ ∈ [0.5, 2.0] | 5×5 separable Gaussian smoothing (reflect padding); removes fine texture |
| `sharpen(a)` | 1 | amount ∈ [0.5, 3.0] | Unsharp mask a + amount·(a − blur(a, σ = 1)); exaggerates edges and texture |
| `sine_grating(a)` | 1 | frequency 1–8 cycles, angle 0–180°, phase 0–360° | Adds 0.5·sin(…), a striped sinusoidal pattern |
| `checkerboard(a)` | 1 | cell size 1–4 px | Adds ±0.5 alternating light/dark squares |
| `brightness(a)` | 1 | shift ∈ [−0.5, +0.5] | Adds a constant to all pixels |
| `contrast(a)` | 1 | factor ∈ [0.5, 2.0] | mean + factor·(a − mean) per image and channel |
| `color_shift(a)` | 1 | channel R/G/B, shift ∈ [−0.5, +0.5] | Shifts one colour channel |
| `posterize(a)` | 1 | 2–8 levels | Quantizes intensities to a few levels |
| `blend(a, b)` | 2 | α ∈ [0, 1] | α·a + (1 − α)·b |
| `edge_masked_blend(a, b)` | 2 | — | Sobel edge mask m of a; m·b + (1 − m)·a, so b is used on edges and a in flat regions |

**From program to adversarial image** (same limit as the GA):

> **x_adv = clip( x + ε · tanh( (P(x) − x) / ε ), 0, 1 )**, ε = 8/255

`tanh` keeps every pixel change strictly below ε. Small changes pass almost unchanged, and large ones saturate at ±ε. Every program therefore satisfies L∞ ≤ 8/255.

![Primitives](report_figures/s3_fig_primitives.png)
*Figure 3.1 — Each operation applied to the same image: raw output P(x) (top), ε-limited adversarial image (middle), and difference (bottom).*

### 8.3 Fitness and evolution

**Fitness** (computed on the 200 `gp_train` images):

> **F(P) = ASR_train(P) + 0.1 · mean σ(−margin) − 0.05 · size(P)/40 − 0.02 · mean( ‖δ‖₂ / (ε√3072) )**

| Term | Purpose |
|---|---|
| ASR_train | **Rewards success across many images**: the fraction of the 200 images fooled |
| 0.1 · mean sigmoid(−margin) | Smooth signal. Rewards moving images toward the decision boundary before they flip, which helps when no program fools anything yet |
| −0.05 · size/40 | **Discourages complex programs** (parsimony pressure against bloat). Hard limits: depth ≤ 7, ≤ 40 nodes |
| −0.02 · L2 | Mild preference for smaller perturbations |

| Setting | Value | Justification |
|---|---|---|
| Population / generations | **200 / 40** | Enough diversity for 10 functions at a moderate query cost |
| Initialization | Ramped half-and-half, depth 2–5 | Standard GP initialization; mixes bushy and slim trees |
| Selection | **Tournament, k = 5** | Standard in GP |
| Crossover | Subtree crossover, p = 0.8 (90% of cut points at function nodes) | Exchanges whole operation blocks between programs |
| Mutation | Subtree mutation p = 0.1 (new random subtree of depth 1–3); **parameter mutation** p = 0.08 (Gaussian, σ = 0.1 in [0, 1] space); the remaining 2% are copied | Structural novelty plus fine-tuning of constants |
| Elitism | Best 2 **distinct** programs kept | Never lose the best program |
| **Diversity: clone penalty** (v2) | Each extra copy of the same program loses 0.5 fitness **for selection only** | Prevents one program from filling the population |
| **Diversity: immigrants** (v2) | 10% of each generation are fresh random programs | Injects new building blocks |
| **Behavioural identity** (v2) | Programs with the same readable form (same operations and rounded parameters) are one program, cached once | No queries wasted on duplicates; a genuinely diverse hall of fame |
| Selection of the final program | The 10 best distinct programs (hall of fame) are scored on `val`; the highest validation ASR wins, ties go to the smaller program | Avoids choosing a program that only works on the training images |

**Versions:**
- **v1** had no diversity mechanisms. The program `checkerboard(x, cell=1px)` was already in the random initial population. Within 5 generations its copies filled the population (mean size 5.3 → 2.1): **premature convergence**. The hall of fame contained 10 copies of it.
- **v2** added the three diversity mechanisms. The population stayed diverse (**137–195 distinct programs out of 200** in every generation, with the best program occupying only 1–7% of the population), and over 2,000 distinct programs were evaluated. **No program exceeded the checkerboard.** v2 is the final version.

### 8.4 Best program and results

**Best program (v2, identical to v1):**

```
ONE-LINE FORM:  checkerboard(x, cell=1px)
TREE FORM:      checkerboard   [cell=1px]
                    x
size: 2 nodes | depth: 1
Step 1: adds an alternating light/dark checkerboard (cell = 1 px) to the input image x
Final:  the change (output − x) is limited to ±8/255 per pixel with tanh and added to x.
```

**What it does:**
- Every pixel is pushed up or down by ε, alternating like a chessboard with 1-pixel cells. It is the **highest spatial frequency pattern possible**.
- The pattern is **image-independent**: a *universal adversarial perturbation*.
- CNNs trained on natural images are very sensitive to such high-frequency patterns, which never appear in their training data.
- Most images fooled by it are classified as **"airplane"**.

**Why nothing beats it:**
- The checkerboard adds ±0.5, about 16× more than ε, so the tanh projection **saturates** and turns it into an exact ±ε checkerboard.
- Any program with a checkerboard at its root therefore yields almost the same perturbation, whatever lies below it. Examples from the hall of fame, all with 88% train ASR:
  - `checkerboard(sharpen(x, amount=2.00), cell=1px)`;
  - `checkerboard(color_shift(x, channel=B, shift=−0.45), cell=1px)`.
- Low-frequency operations (blur, contrast, brightness, gratings) are much weaker.

| Metric | v2 (final) | v1 |
|---|---|---|
| ASR on `gp_train` (200, used for evolution) | 88.0% | 88.0% |
| ASR on `val` (100, used for selection) | 84.0% | 84.0% |
| **ASR on `S_test` (700 unseen images)** | **85.14%** | 85.14% |
| **Adversarial accuracy on `S_test`** | **14.86%** | 14.86% |
| L∞ (mean / max) | 8.00 / 8.00 (× 1/255) | same |
| L2 (mean / median) | 1.720 / 1.734 | same |
| Evolution queries | 740,200 | 402,200 |
| Validation queries | 1,000 | 1,000 |
| Deployment queries (checking 700 test images) | 700 | 700 |
| **Amortized queries per test image** | **1,060** | 577 |
| Evolution time | 7.4 min | 3.9 min |
| Time to generate one adversarial image | ≈ 0.0014 ms, **no queries** | same |

Train, validation and test ASR are close (88 / 84 / 85%), so the program **generalizes to unseen images**. It does not overfit the training images.

![GP convergence](report_figures/s3_fig_gp_convergence.png)
*Figure 3.2 — GP v2 evolution: best and mean fitness, ASR of the best program, program size, and number of distinct programs in the population (diversity is preserved).*

![Program steps](report_figures/s3_fig_program_steps.png)
*Figure 3.3 — The best program applied step by step to a test image.*

![GP examples](report_figures/s3_fig_examples.png)
*Figure 3.4 — Best program on unseen `S_test` images: original, GP adversarial with the predicted label, and difference.*

---

## 9. Stage 4 — Training the ensemble members (Part 4a)

**Purpose:** train several suitably different classifiers to combine into ensembles.

### 9.1 Members and why they are different

| Member | Architecture idea | Parameters | Seed |
|---|---|---|---|
| **VGG-16-BN** | Plain stack of 3×3 convolutions + BatchNorm, no skip connections (13 conv layers, 5 max-pools, linear head) | 14.72 M | 11 |
| **MobileNetV2** | Depthwise-separable convolutions in inverted residual blocks (first strides set to 1 for 32×32 inputs, 1280-channel head) | 2.30 M | 12 |
| **DenseNet-121** | Each layer receives the features of all previous layers (growth rate 32, blocks 6-12-24-16, compression 0.5) | 6.96 M | 13 |

- **Why diverse architectures:** different architectures learn different features, so an input that fools one member is less likely to fool all of them. This is the usual argument for ensemble robustness.
- **Why the baseline ResNet-18 is excluded:** the GA/GP examples were crafted on it, so including it would let the ensemble "see" the attack.

### 9.2 Training

- **Same data as the baseline:** the 45,000 training images. The 5,000 holdout images stay unseen and are used later to train the stacking combiner.
- **Same recipe as the baseline:** SGD with Nesterov momentum 0.9, lr 0.1, 2 warm-up epochs then cosine, weight decay 5 × 10⁻⁴, batch 256, crop + flip augmentation, AMP. The only difference is **60 epochs** per model, to keep total time reasonable.
- After training, each model is reloaded in fp32, and its test and holdout probabilities are saved for stacking.

### 9.3 Results

| Model | Test acc. | Holdout acc. | Final train acc. | Training time |
|---|---|---|---|---|
| VGG-16-BN | 92.92% | 93.58% | 99.88% | 7.2 min |
| MobileNetV2 | 93.03% | 92.98% | 99.70% | 19.9 min |
| DenseNet-121 | **94.62%** | 95.18% | 99.98% | 62.2 min |
| *Baseline ResNet-18 (Stage 1, 100 epochs)* | *94.43%* | *95.12%* | *99.99%* | *19.0 min* |

Holdout accuracy kept rising until the final epoch for every member, and holdout and test accuracy agree. As with the baseline, there is no harmful overfitting.

**Diversity** (test set):

| Pair | Prediction disagreement |
|---|---|
| VGG-16-BN ↔ MobileNetV2 | 7.21% |
| VGG-16-BN ↔ DenseNet-121 | 6.82% |
| MobileNetV2 ↔ DenseNet-121 | 6.64% |

- All three members are wrong on the same image only **2.43%** of the time.
- At least one member is right **97.57%** of the time, the "oracle" upper bound for a combiner.
- The members make **different mistakes**, which is the precondition for an ensemble to help.

![Member training](report_figures/s4_fig_member_training.png)
*Figure 4.1 — Training loss and holdout accuracy of the three members.*

---

## 10. Stage 5 — Ensemble defense and final evaluation (Parts 4b and 5)

**Purpose:**
- build the ensembles;
- evaluate them on clean images, on the baseline's GA/GP adversarial images (**transfer**), and against GA/GP attacks run **directly on each ensemble** (**adaptive**);
- compile the final comparison.

### 10.1 Inputs and checks

- **Inputs:** Stage 1 (model, splits), Stage 2 v3 (GA examples, GA configuration), Stage 3 v2 (GP program, GP configuration), Stage 4 (members, holdout probabilities).
- The notebook reports which stage each required file comes from, and stops with a clear message if one is missing.
- **Integrity checks:**
  - the baseline hash matches Stage 1;
  - Stage 2 and 3 were run on that same model and not in `QUICK_TEST` mode;
  - each member's hash matches Stage 4;
  - the GA and GP adversarial images are in the same image order as `S_test`.

### 10.2 The three ensembles

| Ensemble | Rule | Output visible to an attacker |
|---|---|---|
| **Hard voting** | Each member votes for its top class; the majority wins; ties are broken by the average probability (+10⁻³ · mean p) | **Label only** |
| **Soft voting** | Average of the three probability vectors; argmax | Probabilities |
| **Stacking** | Multinomial **logistic regression** (scikit-learn, C = 1.0, max_iter 5,000) on the concatenated member probabilities (3 × 10 = 30 features), trained on the **5,000 holdout images** that no member trained on | Probabilities |

The stacking meta-model's weights are spread over the members as VGG-16-BN **32.5%**, MobileNetV2 **30.9%**, DenseNet-121 **36.6%**.

Each ensemble is wrapped as a single `nn.Module` (members run in fp16 autocast) inside the same `BlackBoxModel` interface. One ensemble query = one image = three member forward passes.

### 10.3 Clean accuracy

| Model | Clean test accuracy (10,000) | Clean accuracy on `S_test` (700) |
|---|---|---|
| Baseline ResNet-18 | 94.43% | 100% (selected that way) |
| VGG-16-BN | 92.92% | 95.29% |
| MobileNetV2 | 93.03% | 97.14% |
| DenseNet-121 | 94.62% | 97.71% |
| **Hard voting** | **94.90%** | 98.86% |
| **Soft voting** | **95.06%** | 98.57% |
| **Stacking** | **95.07%** | 98.14% |

All three ensembles are **more accurate than the baseline** (+0.5 to +0.6 points), although two of the members are individually weaker. The defense costs no clean accuracy.

### 10.4 Transfer: baseline adversarial examples fed to every model

The 700 GA and 700 GP adversarial images crafted against the baseline in Stages 2–3 are given unchanged to every model. ASR counts only images the model classifies correctly when clean.

| Model | GA adv. acc. | **GA ASR** | GP adv. acc. | **GP ASR** |
|---|---|---|---|---|
| Baseline (crafted on it) | 1.57% | **98.43%** | 14.86% | **85.14%** |
| VGG-16-BN | 86.57% | 9.75% | 73.00% | **24.59%** |
| MobileNetV2 | 80.71% | 17.35% | 23.29% | 76.32% |
| DenseNet-121 | 88.86% | 9.21% | 15.57% | **84.21%** |
| Hard voting | 89.86% | 9.10% | 31.57% | 68.35% |
| Soft voting | 90.29% | **8.41%** | 32.29% | **67.68%** |
| Stacking | 89.71% | 8.73% | 27.00% | 72.78% |

The transferred images keep L∞ = 8/255 and L2 ≈ 1.71–1.72. No queries are spent on the target model.

### 10.5 Direct (adaptive) GA attack on each ensemble

The **same GA v3** (same chromosome, operators, ε and 10,000-query budget) is run with each ensemble as the black box.
- **Images:** to save time, it uses **100 images (10 per class)** from `S_test` that the baseline and all three ensembles classify correctly. The baseline numbers for exactly these images are taken from Stage 2.
- **Hard voting** is attacked in **label-only** mode with the label fitness (§7.2).

| Target | Mode | **ASR** | Adv. acc. | L∞ | L2 | Queries per image | Median queries to success | Time |
|---|---|---|---|---|---|---|---|---|
| Baseline (same 100 images, Stage 2) | score | **96.0%** | 4.0% | 8/255 | 1.722 | 2,736 | 2,090 | — |
| Hard voting | **label** | **47.0%** | 53.0% | 8/255 | 1.727 | **6,139** | 1,136 | 8.0 min |
| Soft voting | score | **92.0%** | 8.0% | 8/255 | 1.726 | 3,380 | 2,216 | 6.6 min |
| Stacking | score | **92.0%** | 8.0% | 8/255 | 1.721 | 3,397 | 2,234 | 3.6 min |

Compared with the baseline on the same images:
- **soft voting and stacking** need about 1.24× as many queries per image (and each query costs three forward passes);
- **hard voting** needs 2.2× as many queries per image.

### 10.6 Direct (adaptive) GP attack on each ensemble

GP is evolved again with each ensemble as the target.
- **Settings:** same functions, fitness and diversity mechanisms; population 100 × 20 generations, because each query is three times more expensive.
- **Images:** only images the ensemble classifies correctly are used for evolution (`gp_train`) and selection (`val`). Results are on all 700 `S_test` images.

| Target | Evolved program | **ASR on `S_test`** | Adv. acc. | Total queries | Amortized queries per image | Time |
|---|---|---|---|---|---|---|
| Hard voting (label mode) | `checkerboard(contrast(gaussian_blur(gaussian_blur(contrast(x, factor=1.83), sigma=1.41), sigma=1.32), factor=1.59), cell=1px)` | **68.35%** | 31.71% | 259,149 | 370 | 2.7 min |
| Soft voting | `checkerboard(contrast(gaussian_blur(sine_grating(contrast(x, factor=1.94), freq=5.9, angle=10deg, phase=41deg), sigma=1.34), factor=1.73), cell=1px)` | **67.68%** | 32.43% | 265,888 | 380 | 2.7 min |
| Stacking | `checkerboard(gaussian_blur(brightness(x, shift=+0.35), sigma=0.95), cell=1px)` | **72.93%** | 26.86% | 253,052 | 362 | 2.6 min |

- **All three programs again have `checkerboard(cell=1px)` at the root.** Because of tanh saturation (§8.4), the subtree under it only changes the few pixels where clipping to [0, 1] applies.
- Their ASR is therefore **practically identical to the transferred baseline program** (68.35 vs 68.35, 67.68 vs 67.68, 72.93 vs 72.78).
- The extra operations are **bloat** (introns): code with almost no effect, kept because the complexity penalty (α = 0.05) is small relative to tiny fitness differences.

### 10.7 Figures

![ASR comparison](report_figures/s5_fig_asr_comparison.png)
*Figure 5.1 — ASR of GA (left) and GP (right) on the baseline and the three ensembles: transfer from the baseline (blue) and direct attack on the model (orange).*

![Cost vs ASR](report_figures/s5_fig_cost_vs_asr.png)
*Figure 5.2 — Attack cost (queries per image, log scale) against ASR for every attack/target pair (circle = GA, square = GP).*

![Baseline vs ensemble examples](report_figures/s5_fig_examples_baseline_vs_ensemble.png)
*Figure 5.3 — Original images, then adversarial image and difference for: GA on the baseline, GA run directly on the soft-voting ensemble (with its new prediction), GP on the baseline, and GP evolved on the soft-voting ensemble. Grey = unchanged, white/black = ±ε.*

---

## 11. Consolidated results (Part 5)

All attacks: black-box, untargeted, **L∞ ≤ 8/255**. "Direct" means the attack queried that model itself.

| Target | Attack | Setting | N | Clean test acc. | Adv. acc. | **ASR** | L∞ (×255) | L2 | Queries / image |
|---|---|---|---|---|---|---|---|---|---|
| **Baseline** | GA | direct | 700 | 94.43% | **1.57%** | **98.43%** | 8.0 | 1.719 | 2,362 |
| **Baseline** | GP | direct | 700 | 94.43% | 14.86% | **85.14%** | 8.0 | 1.720 | 1,060 (amortized) |
| Hard voting | GA | transfer | 700 | 94.90% | 89.86% | 9.10% | 8.0 | 1.714 | 0 extra |
| Hard voting | GA | **direct, label-only** | 100 | 94.90% | 53.00% | **47.00%** | 8.0 | 1.727 | 6,139 |
| Hard voting | GP | transfer | 700 | 94.90% | 31.57% | 68.35% | 8.0 | 1.720 | 0 extra |
| Hard voting | GP | direct, label-only | 700 | 94.90% | 31.71% | 68.35% | 8.0 | 1.718 | 370 (amortized) |
| Soft voting | GA | transfer | 700 | 95.06% | 90.29% | 8.41% | 8.0 | 1.709 | 0 extra |
| Soft voting | GA | **direct** | 100 | 95.06% | 8.00% | **92.00%** | 8.0 | 1.726 | 3,380 |
| Soft voting | GP | transfer | 700 | 95.06% | 32.29% | 67.68% | 8.0 | 1.720 | 0 extra |
| Soft voting | GP | direct | 700 | 95.06% | 32.43% | 67.68% | 8.0 | 1.713 | 380 (amortized) |
| Stacking | GA | transfer | 700 | 95.07% | 89.71% | 8.73% | 8.0 | 1.712 | 0 extra |
| Stacking | GA | **direct** | 100 | 95.07% | 8.00% | **92.00%** | 8.0 | 1.721 | 3,397 |
| Stacking | GP | transfer | 700 | 95.07% | 27.00% | 72.78% | 8.0 | 1.719 | 0 extra |
| Stacking | GP | direct | 700 | 95.07% | 26.86% | 72.93% | 8.0 | 1.712 | 362 (amortized) |

**Notes:**
- "0 extra" means no queries were sent to the ensemble. The transferred images were made with the baseline queries listed in its rows.
- On the 100 images used for the direct GA attacks, the baseline ASR is 96.0%.

---

## 12. Discussion: robustness, GA vs GP, cost

### 12.1 Does the ensemble improve robustness?

1. **Clean accuracy improves (+0.5–0.6 points).** The ensemble is a better classifier, and the defense costs nothing on normal inputs.

2. **It blocks non-transferable attacks, but that is not specific to ensembling.**
   - Baseline GA examples drop from 98.4% ASR to **8.4–9.1%** on the ensembles.
   - Every single member already blocks them (9.2–17.4%).
   - GA perturbations are tailored to the exact decision boundary of the baseline and transfer poorly to any other model.
   - Transfer results alone would therefore greatly overstate robustness.

3. **It only partly resists the universal GP pattern.**
   - The checkerboard transfers strongly: 84.2% on DenseNet, 76.3% on MobileNet, 68–73% on the ensembles.
   - The ensembles are **worse than their most robust member** (VGG-16-BN: 24.6%). Majority or average decisions follow the two vulnerable members.
   - An ensemble is only as robust as **most** of its members, not its best one.

4. **Against an adaptive attacker with score access, it barely helps.**
   - Running the GA directly on soft voting or stacking gives **92% ASR versus 96%** on the baseline (same 100 images).
   - The attacker pays about 24% more queries, and each query costs three forward passes.
   - The large gap between transfer (≈9%) and direct (92%) ASR (Figure 5.1) shows that **robustness measured only with transferred examples is an illusion**.

5. **The only substantial gain comes from hiding the probabilities.**
   - Hard voting reduces the direct GA to **47% ASR** and more than doubles the cost (6,139 queries per image).
   - The reason is that a label-only attacker gets no signal ("closer or not") until an image actually flips, so the search becomes nearly random.
   - This is an **interface** effect (gradient/score masking), not a benefit of combining models. A smarter decision-based attacker or a larger budget would likely reduce it.
   - Against the universal GP pattern, hard voting is no more robust than soft voting (68.35% vs 67.68%), because that attack needs no score signal once the pattern is known.

**In one sentence:** ensembling makes the classifier more accurate and stops attacks crafted on a different model, but it offers little robustness against an attacker who attacks it directly. What does make the attack harder (hiding scores) is a property of the output interface, not of the ensemble.

### 12.2 GA vs GP

| Aspect | GA (v3) | GP (v2) |
|---|---|---|
| What is evolved | A perturbation **for each image** | **One program** for all images |
| ASR on the model it was evolved on | **98.4%** (baseline), 92% (soft voting / stacking) | 85.1% (baseline), 67.7–72.9% (ensembles) |
| Transfer to other models | **Poor** (≈ 9%) | **Strong** (68–84%; 24.6% on VGG) |
| Cost | 2,362 queries per image on the baseline (up to 6,139 on hard voting) | 1,060 amortized on the baseline (≈ 370 on ensembles); **0 queries** to attack each new image |
| Interpretability | A block pattern with no meaning on its own | A readable program: "add a ±8/255 one-pixel checkerboard" |
| Perturbation | Image-specific, mostly low-frequency blocks | Universal, maximum-frequency pattern |

- **The GA is the stronger attack** on a known target.
- **The GP is the cheaper, more general and more interpretable attack**: one evolved program attacks unlimited new images for free and transfers well to other models.
- GP revealed a **systematic weakness**: every CNN here except VGG-16-BN is highly sensitive to a ±ε one-pixel checkerboard.

### 12.3 Perturbation size

- Every attack respects **L∞ = 8/255** exactly.
- The final GA and the GP both use the full budget on almost every pixel, so their **L2 ≈ 1.72**, close to the 1.74 maximum.
- The trade-off with GA v2 (L2 1.18, ASR 53%) and v1 (L2 0.77, ASR 47%) is clear: **using the full L∞ budget buys a large increase in ASR at the cost of a larger L2** and a slightly visible block or checkerboard texture in flat regions (Figures 2.4, 3.4).

### 12.4 Computational cost

| Item | Queries | Time (T4) |
|---|---|---|
| GA on the baseline, 700 images | 1.65 M (2,362 / image) | 63 min |
| GP on the baseline, evolution + validation | 741 k (1,060 / test image amortized) | 7.4 min |
| GA directly on each ensemble, 100 images | 0.34–0.61 M (3,380–6,139 / image) | 3.6–8.0 min |
| GP directly on each ensemble | 0.25–0.27 M (362–380 / image amortized) | ≈ 2.7 min |
| Baseline training | — | 19 min |
| Ensemble members training | — | 89 min in total |

Ensemble queries are three times more expensive in compute, because three networks run per query.

---

## 13. Limitations

- **Single run per configuration.** No repeated seeds, so no confidence intervals. With 700 images, ASR has a standard error of about ±1–2 points. The direct GA on ensembles uses 100 images (about ±3–5 points).
- **Direct GA on ensembles uses 100 images**, not 700, to keep run time reasonable. The baseline was re-scored on the same 100 images for a fair comparison.
- **Label-only GA is a weak decision-based attacker.** It has no signal before the first success. Specialized decision-based attacks would likely lower hard voting's apparent robustness.
- **One threat model.** Only untargeted L∞ attacks at ε = 8/255 were studied. Other norms, budgets or targeted attacks may behave differently.
- **Visibility.** Using the full L∞ budget produces a faint block or checkerboard texture in flat image regions. The perturbations are within the standard budget but not fully invisible.
- **GP bloat.** The complexity penalty (α = 0.05) was too small to remove functionally useless subtrees in the ensemble programs.
- **Ensemble members trained for 60 epochs** (the baseline had 100), and the stacking meta-model was trained on clean holdout data only.
- **`S_test` was selected with the baseline**, so the ensembles are not 100% correct on it (98.1–98.9%). ASR is computed only over images each model classifies correctly.
- **Leakage audit** was performed on the first Stage 1 run (same split, different weights). Its data-level checks apply to the final run, but its model-level calibration number does not.

---

## 14. Conclusion

The project built a black-box adversarial-attack pipeline on CIFAR-10 under a strict L∞ = 8/255 budget.

**Attacks:**
- A **coarse-to-fine Genetic Algorithm** fooled the 94.43%-accurate ResNet-18 on **98.4%** of the test images with about 2,400 queries per image. It improved over two earlier GA designs (47% and 53%), which were analysed and fixed step by step.
- **Genetic Programming** found a **universal, human-readable attack**, `checkerboard(x, cell=1px)`. It fooled **85.1%** of unseen images and needs no queries per new image. The GP rediscovered this program against every target, even with diversity preservation, which indicates it is the strongest image-independent pattern for these models.

**Defense:**
- An **ensemble** of VGG-16-BN, MobileNetV2 and DenseNet-121 (hard voting, soft voting, stacking) **improved clean accuracy to about 95%** and stopped GA perturbations transferred from the baseline (≈9% ASR).
- When the attacks were run **directly against the ensemble**, the GA still reached **92%** (soft voting / stacking) and GP 68–73%.
- Hard voting's lower 47% came from hiding probabilities rather than from model diversity.

**Takeaway:** ensembles of standard models give weak robustness against adaptive black-box evolutionary attacks. A defense must always be evaluated with attacks run against the defended system itself, not only with transferred examples.

---

## 15. Reproducibility: how to run everything

All notebooks run on Kaggle (GPU **T4**, **Internet on** to download CIFAR-10). Each starts with `QUICK_TEST = False`; set it to `True` for a few-minute dry run. Later stages find their inputs automatically under `/kaggle/input/**`.

| Order | Notebook | Inputs (Add Input → Your Work) | Approx. time |
|---|---|---|---|
| 1 | Stage 1 — baseline | none | ≈ 25 min (+ dataset download) |
| 1b | Stage 1b — leakage audit (optional) | Stage 1 | a few minutes |
| 2 | Stage 2 — GA | Stage 1 | ≈ 65 min |
| 2 | Stage 3 — GP | Stage 1 | ≈ 10 min |
| 2 | Stage 4 — ensemble members | Stage 1 | ≈ 90 min |
| 3 | Stage 5 — ensembles + evaluation | Stages 1, 2, 3, 4 | ≈ 30–60 min |

Stages 2, 3 and 4 are independent and can run at the same time.

**Safeguards built into the notebooks:**
- the model hash is checked in every stage;
- query counts are asserted against the wrapper;
- every adversarial image is independently re-verified (L∞ limit, pixel range, misclassification);
- disjoint splits are asserted;
- Stage 5 refuses inputs produced in `QUICK_TEST` mode or with a different baseline, and names any missing stage.

---

## Appendix A — Output files of every stage

| Stage | Files |
|---|---|
| 1 | `stage1_outputs/`: `baseline_resnet18.pt`, `data_splits.json` (train/holdout indices), `attack_splits.json` (gp_train / val / test indices + model hash), `stage1_summary.json`, `train_history.json`, `test_predictions.npy`, `test_probabilities.npy`, `fig_cifar10_samples.png`, `fig_training_curves.png`, `fig_confusion_matrix.png`, `fig_margin_hist_test.png`, `fig_attack_test_examples.png`; `project/common.py` |
| 2 | `stage2_outputs/`: `ga_adversarial_examples.npz` (test_index, label, x_adv, success, queries_total), `ga_per_image_results.csv` (per image: success, prediction, queries, generations, final scale, L∞, L2, time), `stage2_summary.json` (results, ASR-vs-queries curve, GA configuration), `ga_trace.json`, `fig_ga_convergence.png`, `fig_asr_vs_queries.png`, `fig_cost_and_norms.png`, `fig_examples.png`, `fig_example_zoom.png`; `project/attacks.py` |
| 3 | `stage3_outputs/`: `best_program.json`, `hall_of_fame.json`, `hall_of_fame_validation.csv`, `gp_history.csv`, `gp_adversarial_examples.npz`, `stage3_summary.json`, `fig_primitives.png`, `fig_gp_convergence.png`, `fig_program_steps.png`, `fig_examples.png`; `project/gp.py` |
| 4 | `stage4_outputs/`: `member_{vgg16_bn, mobilenet_v2, densenet121}.pt`, `probs_test_*.npy`, `probs_holdout_*.npy`, `history_*.json`, `member_summary.json` (with hashes), `fig_member_training.png`; `project/zoo.py` |
| 5 | `stage5_outputs/`: `final_results.csv`, `transfer_all_models.csv`, `direct_ga.csv`, `direct_gp.csv`, `direct_adversarials.npz`, `stage5_summary.json`, `fig_asr_comparison.png`, `fig_cost_vs_asr.png`, `fig_examples_baseline_vs_ensemble.png` |

## Appendix B — Code modules

| Module | Written by | Contents |
|---|---|---|
| `common.py` | Stage 1 | Constants (classes, CIFAR mean/std); seeding; SHA-256; JSON helpers; CIFAR-10 loading as `uint8`; stratified sampling; `Normalize` layer; CIFAR ResNet-18; `build_model` / `load_model`; **`BlackBoxModel`** (score/label modes, query counting, input validation) |
| `attacks.py` | Stage 2 | `margin_from_probs`, `perturbation_norms`, `to_jsonable`; `GAConfig`; single-scale GA (v1/v2: `decode_genes`, `_ga_evaluate`); **`ga_attack_multiscale`** (v3, coarse-to-fine); `ga_attack` dispatcher |
| `gp.py` | Stage 3 | The 10 primitives and their parameter mappings; tree utilities (random generation, size, depth, printing, explanation); `run_program`, `apply_attack` (tanh ε-projection); `GPConfig`; `evaluate` (fitness); crossover and mutation operators; **`evolve`** (with clone penalty, immigrants, behavioural keys); `select_on_validation` |
| `zoo.py` | Stage 4 | CIFAR versions of VGG-16-BN, MobileNetV2 and DenseNet-121; `build_member`, `load_member` |
| Stage 5 notebook | Stage 5 | `Ensemble` module (hard / soft / stack rules), stacking meta-model training, `attack_metrics`, transfer and direct evaluations |
