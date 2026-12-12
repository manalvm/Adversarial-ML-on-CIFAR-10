# Evolving Interpretable, Transferable Attack Programs with Genetic Programming and Evaluating Diversity-Selected Ensembles Against Evolutionary Black-Box Attacks

**Course:** Machine Learning — Individual Project
**Topic:** Project A — Adversarial Machine Learning
**Techniques:** Genetic Algorithms (GA), Genetic Programming (GP), Ensemble Learning

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Problem Statement and Background](#2-problem-statement-and-background)
3. [Conceptual Overview: GA vs. GP vs. Ensemble](#3-conceptual-overview-ga-vs-gp-vs-ensemble)
4. [Related Work and Positioning](#4-related-work-and-positioning)
5. [Research Gap and Novelty](#5-research-gap-and-novelty)
6. [Research Questions and Hypotheses](#6-research-questions-and-hypotheses)
7. [Threat Model](#7-threat-model)
8. [Dataset Selection and Justification](#8-dataset-selection-and-justification)
9. [Part 1 — Baseline Classifier](#9-part-1--baseline-classifier)
10. [Part 2 — Genetic Algorithm Attack](#10-part-2--genetic-algorithm-attack)
11. [Part 3 — Genetic Programming Attack](#11-part-3--genetic-programming-attack)
12. [Part 4 — Ensemble Learning for Robustness](#12-part-4--ensemble-learning-for-robustness)
13. [Part 5 — Performance Evaluation Protocol](#13-part-5--performance-evaluation-protocol)
14. [Experimental Matrix](#14-experimental-matrix)
15. [Statistical Methodology](#15-statistical-methodology)
16. [Implementation Plan and Software Stack](#16-implementation-plan-and-software-stack)
17. [Project Structure](#17-project-structure)
18. [Timeline](#18-timeline)
19. [Expected Results and Discussion Points](#19-expected-results-and-discussion-points)
20. [Threats to Validity and Limitations](#20-threats-to-validity-and-limitations)
21. [Ethical Considerations](#21-ethical-considerations)
22. [Mapping to Course Requirements](#22-mapping-to-course-requirements)
23. [References](#23-references)

---

## 1. Executive Summary

Deep image classifiers can be fooled by small, carefully designed input changes (adversarial examples). This project builds a complete, reproducible adversarial-evaluation pipeline on **CIFAR-10** and uses it to study three things:

1. **A Genetic Algorithm (GA) attack**: a per-image black-box attack that searches for a small perturbation `δ` under a fixed L∞ budget (ε = 8/255). It serves as a strong, carefully engineered evolutionary baseline.
2. **A Genetic Programming (GP) attack**, the main contribution. GP evolves a single, human-readable **image-transformation program** (a tree of image operations) that turns *any* input image into an adversarial one. Every program ends in an ε-projection, so GP and GA are compared under **the same perturbation budget**. We also study whether **lexicase selection**, which treats each image as a separate test case, produces programs that generalize better to unseen images than standard tournament selection.
3. **An ensemble defense**: ensembles of architecturally diverse classifiers, combined by hard voting, soft voting and stacking. Ensemble members are chosen **by a GA that maximizes "vulnerability diversity"** and are compared with randomly chosen ensembles. Robustness is measured under **transfer** attacks and under **adaptive** attacks (GA/GP run directly against the ensemble).

All methods are evaluated on the **same fixed set of correctly classified test images**, against the **same frozen target model**, with the **same budget**, and reported with clean accuracy, adversarial accuracy, attack success rate (ASR), L∞/L2 norms, query counts and wall-clock time, averaged over 5 random seeds and checked with significance tests.

---

## 2. Problem Statement and Background

### 2.1 Adversarial examples

Given a classifier `f: X → {1..K}` and an input `x` with true label `y` such that `f(x) = y`, an **adversarial example** is `x' = x + δ` where

- `f(x') ≠ y` (untargeted attack), and
- `‖δ‖_p ≤ ε` (the change is small, usually imperceptible).

### 2.2 Why evolutionary methods?

Most classical attacks (FGSM, PGD, C&W) are **white-box**: they need gradients of the model. In practice an attacker often has only **black-box query access**: they send an image and get back probabilities (score-based) or only a label (decision-based). Evolutionary algorithms are **gradient-free**, population-based, and handle non-convex, noisy objectives well, so they fit the black-box setting naturally.

### 2.3 Why ensembles?

An adversarial example crafted on one model often **transfers** to other models. Combining several *diverse* models, whose vulnerabilities do not overlap, can make it harder for one perturbation to fool the majority. Whether this holds against **query-based evolutionary attacks** (as opposed to gradient-based transfer attacks) is far less studied.

---

## 3. Conceptual Overview: GA vs. GP vs. Ensemble

| Aspect | Genetic Algorithm (GA) | Genetic Programming (GP) | Ensemble Learning |
|---|---|---|---|
| **What evolves / is built** | A fixed-length vector of numbers (the perturbation `δ`) | A variable-size **program** (tree of image operations) | A combination of several classifiers |
| **Scope of output** | One perturbation **per image** | One program that works **across many images** (universal) | One defended classifier |
| **Representation** | Real-valued chromosome | Expression tree (typed functions + terminals) | Set of members + aggregation rule |
| **Role in this project** | Attacker (per-image baseline) | Attacker (universal, interpretable; main novelty) | Defender (and GA is reused to *select* members) |
| **Interpretability** | Low (pixel noise) | High (readable program) | Medium (vote breakdown) |
| **Generalization test** | N/A (per image) | Evaluated on **unseen** images | Evaluated on clean and adversarial inputs |

**One-line intuition:**
- GA answers: *"What exact noise breaks this particular image?"*
- GP answers: *"What recipe of image operations breaks images in general?"*
- Ensemble answers: *"Can several different models together resist both?"*

---

## 4. Related Work and Positioning

### 4.1 Evolutionary per-image attacks (crowded area)

| Work | Year | Idea | How we differ |
|---|---|---|---|
| GenAttack (Alzantot et al., GECCO) | 2019 | GA black-box attack, far fewer queries than earlier methods | We re-implement a comparable GA as a **baseline**, not as the contribution |
| POBA-GA | 2022 | GA attack that optimizes perturbation size | Same as above |
| EvoBA | 2021 | Evolution strategy as a strong black-box baseline | Same as above |
| Two-stage frequency-domain DE | 2024 | Differential evolution in the frequency domain | We use low-resolution upsampled perturbations for dimension reduction and justify the choice |
| MoCo-EA | 2026 | Bézier crossover exploiting adversarial mode connectivity | We do not claim GA operator novelty |

**Takeaway:** improving the GA attack itself is **not** our contribution. The GA must be strong and fair so that the GP and ensemble comparisons mean something.

### 4.2 Universal perturbations via evolution

| Work | Year | Idea | How we differ |
|---|---|---|---|
| EUPA (IEEE TAI) | 2024 | Integer-coded GA evolves one **fixed noise pattern** for all images | We evolve a **program** whose output depends on the input image |
| Float-coded penalty-driven EA for UAPs | 2026 | Float-coded GA for universal perturbations | Same as above |

### 4.3 Compositions of image operations

| Work | Year | Idea | How we differ |
|---|---|---|---|
| Universal unrestricted attacks via MOE (image filters) | 2021 | Nested multi-objective EA tunes parameters of **known filters**; unrestricted (no ε bound) | We use **tree-based GP** that discovers the structure, with a **strict ε-projection** so results are comparable with GA |
| MES-VCSP | 2023 | Multi-objective search over **sequences** of semantic perturbations | We evolve **trees** (non-linear composition, blending, masking), not linear sequences |
| Compositional framework for attack discovery | 2026 | Grammar of **attack-algorithm** blocks (losses, schedulers, gradient modules); gradient-based | We compose **image operations**, fully black-box |
| Art-Attack | 2022 | Evolves overlapping transparent shapes | Not GP; not budget-matched |

### 4.4 Ensembles and robustness

| Work | Year | Finding | How we use it |
|---|---|---|---|
| TREND | 2023 | Ensembles of carefully chosen diverse networks are more robust | Motivates our **diversity-based member selection** |
| LOTOS | 2024 | Layer-wise orthogonalization lowers transferability between members | Supports architectural diversity |
| FVDE | 2024 | Models differ in **frequency** vulnerabilities, and ensembling them helps | Our GP has frequency-like operators (`sin_pattern`, `jpeg_quantize`), which lets us analyze this |
| Ensemble Diversity Facilitates Transferability | 2024 | Diversity among **surrogate** ensembles helps the *attacker* | Gives a counter-hypothesis to test |
| Diversified feature selection and stochastic aggregation | 2024 | Ensembles are **not necessarily** more robust under realistic black-box attacks | Motivates our **adaptive** evaluation |

**Takeaway:** ensemble robustness has mostly been measured against **gradient-based or transfer** attacks. Measuring it against **query-based evolutionary attacks**, including **decision-only (hard-voting)** feedback, is underexplored.

---

## 5. Research Gap and Novelty

1. **GP-evolved, input-dependent, budget-constrained attack programs.** In our literature search we did not find work that uses **tree-based GP** to evolve **image-transformation programs** that are (a) black-box, (b) universal across images, (c) human-readable, and (d) strictly L∞-bounded so they can be compared fairly with per-image GA attacks.
   > Note: before claiming "first", run an extended search of the GECCO, EvoStar/EvoApplications and IEEE TEVC proceedings. In the report, phrase it as *"to the best of our knowledge"*.
2. **Lexicase selection for adversarial program evolution.** Each training image is a separate test case. Lexicase selection keeps programs that are specialists on hard images, which may improve generalization to unseen images. We found no prior use of lexicase selection for adversarial attack generation.
3. **GA-based ensemble member selection for vulnerability diversity**, a single framework that uses all three course techniques: GA selects the defenders, and GA/GP attack them.
4. **Information-limiting vs. diversity.** We separate two effects: *does hard voting protect because it hides scores (gradient/score masking), or because the members are diverse?*

---

## 6. Research Questions and Hypotheses

| ID | Research Question | Hypothesis |
|---|---|---|
| **RQ1** | Can GP evolve a single readable program that fools the baseline on **unseen** images under the same ε as GA? How do its ASR and query cost compare with GA? | H1: GP reaches lower per-image ASR than GA but much lower **per-image query cost** (the program is evolved once and then applied for free), and gives interpretable attacks. |
| **RQ2** | Does **lexicase selection** produce GP programs that generalize better than **tournament selection**? | H2: Lexicase gives higher test-set ASR and a smaller train–test gap. |
| **RQ3** | Is an ensemble whose members are **chosen by GA for vulnerability diversity** more robust than a randomly chosen ensemble of the same size? | H3: The GA-selected ensemble has higher adversarial accuracy under both transfer and adaptive attacks, with similar clean accuracy. |
| **RQ4** | How do **hard voting, soft voting and stacking** compare in robustness, and how much of hard voting's robustness comes from hiding scores? | H4: Hard voting looks most robust against score-based GA, but the gap shrinks when the attacker uses a decision-based fitness, which shows partial *information masking* rather than true robustness. |

---

## 7. Threat Model

| Property | Setting |
|---|---|
| **Attacker goal** | Untargeted misclassification |
| **Attacker knowledge** | **Black-box**: no weights, no gradients, no architecture |
| **Feedback** | (a) **Score-based**: softmax probabilities; (b) **Decision-based**: top-1 label only (for hard voting) |
| **Perturbation constraint** | L∞ ≤ ε = 8/255 (main); ablation at ε ∈ {4/255, 16/255} |
| **Pixel domain** | Images in [0, 1]; adversarial images are clipped to [0, 1] |
| **Query budget** | GA: 10,000 queries per image. GP: fixed total evolution budget (reported) plus 1 query per test image at deployment |
| **Target model** | **Frozen** throughout all attack experiments |

---

## 8. Dataset Selection and Justification

**Primary dataset: CIFAR-10** (Krizhevsky, 2009)
- 60,000 32×32 RGB images, 10 classes (50k train / 10k test).
- **Why it fits:**
  - It is the standard benchmark for adversarial robustness (used by RobustBench and most attack papers), so results can be compared with published numbers.
  - The small images keep GA/GP search affordable: a 32×32×3 = 3,072-dimensional input lets us run thousands of fitness evaluations per experiment on one GPU.
  - It has enough classes and visual complexity for transfer and ensemble effects to show up (unlike MNIST).
  - It is publicly available through `torchvision`, which makes the work reproducible.

**Optional secondary dataset: GTSRB** (German Traffic Sign Recognition Benchmark), to show the method on a safety-relevant domain if time allows.

**Data protocol:**
- Normalization is handled *inside* the model wrapper, so attacks always operate in [0, 1] pixel space.
- After training the baseline, select **1,000 test images that the baseline classifies correctly**, stratified (100 per class), with a fixed seed.
- Split them into:

| Split | Size | Used for |
|---|---|---|
| `S_gp_train` | 200 | Evolving GP programs |
| `S_val` | 100 | GP model selection and **GA ensemble-member selection** |
| `S_test` | 700 | **All** final attack evaluations (GA, GP, ensembles) |

GA attacks run per image on `S_test`. GP programs never see `S_test` during evolution.

---

## 9. Part 1 — Baseline Classifier

| Item | Choice |
|---|---|
| Architecture | ResNet-18 (CIFAR variant) |
| Training | SGD, lr 0.1, momentum 0.9, weight decay 5e-4, cosine schedule, 100–200 epochs, standard augmentation (random crop + horizontal flip) |
| Expected clean accuracy | ≈ 93–95% |
| Output | Frozen checkpoint `baseline_resnet18.pt` with its SHA-256 hash recorded |

The baseline is **not** adversarially trained, so the robustness effects come from ensembling alone.

---

## 10. Part 2 — Genetic Algorithm Attack

### 10.1 Representation (chromosome)

- The perturbation is encoded at **reduced resolution**: a chromosome `g ∈ [-1, 1]^(8×8×3)` (192 genes).
- Decoding: `δ = ε · upsample_bilinear(g → 32×32×3)`, then `x' = clip(x + δ, 0, 1)`.
- **Justification:** this cuts dimensionality from 3,072 to 192, which speeds convergence and produces smoother, less perceptible perturbations. Because |g| ≤ 1, the ε-constraint holds by construction. An ablation at full resolution (32×32×3) checks that this choice is not what drives the results.

### 10.2 Fitness function

For score-based feedback with probabilities `p = f(x')`:

```
margin(x') = log p_y − max_{j≠y} log p_j          # < 0 means misclassified
fitness(g) = −max(margin(x'), −κ) − λ · ‖δ‖₂ / ‖ε·1‖₂
```

- The first term rewards pushing the true-class confidence below the runner-up (C&W-style margin), capped at confidence κ.
- The second term **penalizes large perturbations** (normalized L2), so the attack prefers the smallest successful change.
- Default: λ = 0.1, κ = 0.

For decision-based feedback (hard voting, RQ4):

```
fitness(g) = 1[f(x') ≠ y] · (1 + (1 − ‖δ‖₂/‖ε·1‖₂))  +  γ · agreement(x')
```

- If the image is misclassified, the individual gets a success bonus plus a reward for a smaller perturbation.
- `agreement(x')` is the fraction of ensemble members already fooled, used *only* in the variant where the attacker can see vote counts (γ = 0.5). In the strict label-only variant γ = 0, so the GA gets only the binary success signal.
- Both variants are reported.

### 10.3 Operators and justification

| Operator | Choice | Justification |
|---|---|---|
| Population | 50 | Balances diversity against queries per generation |
| Selection | Tournament (k = 3) + elitism (top 2) | Adjustable selection pressure; elitism never loses the best solution |
| Crossover | Uniform crossover, p_c = 0.7 | Genes are spatial blocks without a natural linear order, so uniform crossover beats one-point |
| Mutation | Gaussian, p_m = 0.05 per gene, σ adaptive (σ = 0.2, multiplied by 0.95 after stagnation of 10 generations), then clipped to [-1, 1] | Large steps early for exploration, finer steps later |
| Initialization | Uniform in [-1, 1] | No prior |
| Stopping | First successful adversarial with the fitness plateau for 5 generations, **or** 10,000 queries | Matches the query budget |

### 10.4 Cost reporting

For every image: number of queries until first success, total queries, wall-clock time, and success (yes/no). Reported as mean, median and distribution (CDF of queries to success).

### 10.5 Reference (non-evolutionary) baseline

**Square Attack** (score-based, black-box, from `torchattacks`) under the same ε and query budget, to show where the GA stands relative to a state-of-the-art non-evolutionary method. White-box **PGD-20** is reported only as an upper bound on vulnerability.

---

## 11. Part 3 — Genetic Programming Attack

### 11.1 Program semantics

A GP individual is a typed expression tree `P` that maps an image to an image. The final adversarial image is produced by a **fixed wrapper** that enforces the budget:

```
x_adv = clip( x + ε · tanh( (P(x) − x) / ε ), 0, 1 )
```

- `tanh` softly limits the change to (−ε, ε), so **every** program satisfies the L∞ constraint and GP is directly comparable with GA.
- The program depends on the input image, so operations like `edge_mask(x)` adapt to each image's content. This is what separates it from a fixed universal noise pattern.

### 11.2 Type system (strongly-typed GP)

| Type | Meaning |
|---|---|
| `Img` | 3×32×32 tensor in [0, 1] |
| `Mask` | 1×32×32 tensor in [0, 1] |
| `Float` | Scalar parameter (ephemeral random constant) |

### 11.3 Terminals

| Terminal | Type | Description |
|---|---|---|
| `x` | `Img` | The input image |
| `rand_float` | `Float` | Ephemeral random constant in [0, 1] |
| `rand_freq` | `Float` | Ephemeral constant in {1, …, 8} (spatial frequency) |
| `rand_angle` | `Float` | Ephemeral constant in [0, π) |

### 11.4 Function set (10 valid image operations; the requirement is at least 5)

| Function | Signature | What it does |
|---|---|---|
| `gaussian_blur(img, σ)` | `Img, Float → Img` | Smooths the image (σ ∈ [0.3, 2]); removes the high-frequency detail classifiers rely on |
| `sharpen(img, a)` | `Img, Float → Img` | Unsharp masking; amplifies edges and texture |
| `sin_pattern(img, f, θ)` | `Img, Float, Float → Img` | Adds a sinusoidal grating of frequency `f` and orientation `θ`; probes frequency sensitivity |
| `checkerboard(img, s)` | `Img, Float → Img` | Adds an alternating ± pattern of cell size `s`; targets high-frequency vulnerability |
| `brightness(img, b)` | `Img, Float → Img` | Global brightness shift |
| `contrast(img, c)` | `Img, Float → Img` | Scales pixel deviation from the mean |
| `channel_shift(img, c, v)` | `Img, Float, Float → Img` | Shifts one colour channel |
| `jpeg_quantize(img, q)` | `Img, Float → Img` | Differentiable-free DCT 8×8 block quantization; adds compression artefacts |
| `edge_mask(img)` | `Img → Mask` | Sobel magnitude, normalized; marks where changes are least visible |
| `masked_blend(a, b, m)` | `Img, Img, Mask → Img` | `m·a + (1−m)·b`; applies one operation only in textured regions |
| `blend(a, b, α)` | `Img, Img, Float → Img` | `α·a + (1−α)·b` |

All functions are implemented as batched PyTorch tensor operations, so one program evaluates all 200 training images in a single forward pass.

### 11.5 Fitness function

Evaluated on the 200 images in `S_gp_train`:

```
ASR_train(P)  = (1/N) Σ 1[f(x_adv_i) ≠ y_i]
soft(P)       = (1/N) Σ sigmoid(−margin(x_adv_i))     # smooth signal when ASR is flat
fitness(P)    = ASR_train(P) + 0.1·soft(P) − α · size(P)/max_size − β · mean‖δ_i‖₂/‖ε·1‖₂
```

- **Rewards attack success across many images** (the spec requirement).
- **Parsimony pressure** (`α = 0.01`) discourages bloated programs (the spec requirement). Max depth is 8 and max nodes is 40.
- The `β` term (= 0.05) mildly prefers smaller perturbations.

### 11.6 Evolutionary setup

| Parameter | Value |
|---|---|
| Population | 300 |
| Generations | 50 |
| Initialization | Ramped half-and-half, depth 2–5 |
| Crossover | Subtree crossover, p = 0.8 |
| Mutation | Subtree mutation p = 0.15 and point/ephemeral mutation p = 0.05 |
| Elitism | Hall of Fame (top 5) |
| Bloat control | Depth limit 8 + parsimony term |
| **Selection (compared, RQ2)** | (a) Tournament k = 7; (b) **ε-lexicase** (each image is a case; the per-case error is the margin; ε = median absolute deviation) |

### 11.7 Query cost accounting

- **Evolution cost:** `population × generations × |S_gp_train|` = 300 × 50 × 200 = **3,000,000 queries**, paid **once**.
- **Deployment cost:** **1 query per new image** (only to check success; zero if applied blindly).
- **Amortized cost per image** after attacking `M` images = `3e6 / M + 1`. We plot amortized cost against `M` and mark the break-even point where GP becomes cheaper than per-image GA.

### 11.8 Generalization and interpretability

- The best program (selected on `S_val`) is evaluated **once** on `S_test` (700 unseen images).
- It is printed in readable form, for example:

```
masked_blend(
    sin_pattern(x, f=4.0, θ=0.79),
    contrast(x, c=0.62),
    edge_mask(x)
)
```

- **Explanation in the report:** "Adds a diagonal grating of frequency 4 only in textured (edge) regions, where it is hardest to see, and slightly lowers contrast in flat regions."
- **Ablation:** remove each sub-tree in turn and measure the drop in ASR, to show which operation matters most.
- **Per-class analysis:** ASR per class shows which classes the program targets.

---

## 12. Part 4 — Ensemble Learning for Robustness

### 12.1 Model pool (diverse by design)

| # | Model | Diversity source |
|---|---|---|
| M1 | ResNet-18 (seed 1) — same as baseline | Reference |
| M2 | ResNet-18 (seed 2) | Seed only |
| M3 | VGG-16-BN | Architecture (no skip connections) |
| M4 | MobileNetV2 | Architecture (depthwise convolutions) |
| M5 | DenseNet-121 | Architecture (dense connections) |
| M6 | ViT-Tiny (patch 4) | Architecture (attention, no convolution) |
| M7 | ResNet-18 trained with Gaussian-noise augmentation | Training procedure |

All are trained on the CIFAR-10 training set with the same budget and evaluated for clean accuracy.

> **Important:** to keep the comparison with the *baseline* fair, the main ensembles **exclude M1** (otherwise the GA/GP attacks crafted on the baseline are partly white-box with respect to one member). A variant that includes M1 is reported separately.

### 12.2 Ensembles compared

| Ensemble | Members | Selection |
|---|---|---|
| **E-rand** | 3 models drawn at random (5 draws, averaged) | Random |
| **E-homog** | M2 + two more ResNet-18 seeds | Low diversity (control) |
| **E-GA** | 3 models chosen by GA | Maximizes vulnerability diversity (below) |
| **E-all** | M2–M7 | Everything |

### 12.3 GA-based member selection (third use of GA)

- **Chromosome:** binary mask over the pool (6 bits), constrained to exactly k = 3 ones (repair operator), optionally with real-valued voting weights.
- **Fitness:** robust accuracy of the resulting ensemble on adversarial examples generated **on `S_val` only** (GA and GP adversarials crafted against each single model), plus a small clean-accuracy term:

```
fitness = robust_acc_val(ensemble) + 0.2 · clean_acc_val(ensemble)
```

- Search space is small (C(6,3) = 20), so exhaustive search is used to **verify** that the GA finds the optimum. With weights, the space is continuous and the GA is genuinely needed.
- **No leakage:** selection uses `S_val` attacks only, and all reported numbers come from `S_test`.

### 12.4 Aggregation strategies

| Strategy | Rule | Attacker feedback exposed |
|---|---|---|
| **Hard voting** | Majority of top-1 labels (ties → highest mean prob.) | Label only (decision-based) |
| **Soft voting** | Argmax of mean probabilities | Full probability vector |
| **Stacking** | Logistic-regression meta-learner on concatenated member probabilities, trained on a held-out 5k slice of the CIFAR-10 training set | Full probability vector |

### 12.5 Diversity metrics (for analysis)

- **Pairwise transfer rate:** fraction of adversarials crafted on model A that also fool model B.
- **Disagreement rate** on clean and adversarial inputs.
- **Q-statistic** (Yule) between members.

These are correlated with ensemble robustness to test H3.

---

## 13. Part 5 — Performance Evaluation Protocol

### 13.1 Two attack scenarios (both are mandatory)

| Scenario | Description | Why |
|---|---|---|
| **Transfer** | Adversarials crafted on the **baseline** (GA per-image, GP program) are fed to each ensemble | Required by the spec; measures transferability |
| **Adaptive** | GA and GP are run **directly against the ensemble** (score-based for soft/stacking; score- and decision-based for hard voting) | Without this, robustness claims are not credible. Ensembles often look robust under transfer and then fail under adaptive attack |

### 13.2 Metrics

| Metric | Definition |
|---|---|
| **Clean accuracy** | Accuracy on the full CIFAR-10 test set (10k) |
| **Adversarial accuracy** | Accuracy on adversarial versions of `S_test` |
| **Attack Success Rate (ASR)** | Fraction of `S_test` images (originally correct for that model) that become misclassified |
| **L∞ norm** | `max |δ|`, which must be ≤ ε; reported as a sanity check |
| **L2 norm** | `‖δ‖₂`, mean and median |
| **SSIM / LPIPS** (optional) | Perceptual similarity |
| **Queries** | Mean and median queries to success (GA); total evolution queries and amortized per-image cost (GP) |
| **Wall-clock time** | Per image (GA) and per run (GP), same hardware |
| **Transfer rate** | Success on target given success on source |

### 13.3 Visualizations

1. Grid: original | adversarial | |difference| × 10 (amplified) for GA and GP, one example per class.
2. ASR vs. number of queries (GA) with Square Attack overlaid.
3. GP convergence: best and mean fitness per generation, tournament vs. lexicase.
4. Train vs. test ASR for GP (generalization gap).
5. Amortized query cost curve: GP vs. GA.
6. Heatmap of the pairwise transfer matrix between pool models.
7. Bar chart of adversarial accuracy: baseline vs. E-rand vs. E-homog vs. E-GA, per aggregation strategy, under transfer and adaptive attacks.
8. Robustness vs. ε curves (4/255, 8/255, 16/255).

---

## 14. Experimental Matrix

| Exp | Attacker | Target | Scenario | Answers |
|---|---|---|---|---|
| E1 | GA, Square, PGD (ref.) | Baseline | Direct | Baseline vulnerability, GA strength |
| E2 | GP-tournament, GP-lexicase | Baseline | Direct (train→test) | RQ1, RQ2 |
| E3 | GA, GP | All ensembles × {hard, soft, stack} | Transfer | Part 4 / RQ3 |
| E4 | GA, GP | All ensembles × {hard, soft, stack} | Adaptive | RQ3, RQ4 |
| E5 | GA (score vs. decision fitness) | Hard-voting ensembles | Adaptive | RQ4 (information masking) |
| E6 | GA, GP | Baseline + E-GA | ε ∈ {4, 8, 16}/255 | Sensitivity |
| E7 | Ablations | Baseline | — | GA resolution; GP sub-tree removal; GP without parsimony |

---

## 15. Statistical Methodology

- **5 independent seeds** for every stochastic experiment (GA, GP, ensemble draws).
- Report **mean ± standard deviation**, and median for skewed quantities (queries).
- **Paired comparisons** on the same images: **Wilcoxon signed-rank test** (per-image success or margin); **McNemar's test** for paired binary success between two attacks or models.
- **Multiple comparisons:** Holm–Bonferroni correction.
- **Effect sizes:** Cliff's delta, or the difference in ASR with a 95% bootstrap confidence interval (1,000 resamples).
- All random seeds, configs and model hashes are logged for reproducibility.

---

## 16. Implementation Plan and Software Stack

| Component | Tool |
|---|---|
| Deep learning | PyTorch, torchvision |
| GA & GP | **DEAP** (typed GP via `PrimitiveSetTyped`; custom lexicase selection) |
| Reference attacks | `torchattacks` (Square, PGD) |
| Stacking meta-learner | scikit-learn |
| Metrics | NumPy, SciPy (statistics), `torchmetrics` / `lpips` (optional) |
| Plotting | matplotlib, seaborn |
| Experiment tracking | YAML configs + CSV/JSON logs (optionally Weights & Biases) |
| Hardware | One CUDA GPU (Colab or Kaggle is enough for CIFAR-10) |

**Engineering details:**
- A `QueryCounter` wrapper around every model counts every forward call per image. This is the single source of truth for cost.
- A `BlackBoxModel` wrapper exposes only `predict_proba` or `predict_label`, which **enforces** the black-box threat model in code.
- All GP functions are batched so that fitness evaluation over 200 images is a single GPU call.
- Caching: clean predictions and the fixed `S_*` index lists are saved to disk.

---

## 17. Project Structure

```
ML PROJECT/
├── README.md
├── Research_Proposal_Project_A.md
├── configs/
│   ├── baseline.yaml
│   ├── ga_attack.yaml
│   ├── gp_attack.yaml
│   └── ensemble.yaml
├── data/                      # CIFAR-10 (downloaded by torchvision)
├── splits/                    # fixed index lists: S_gp_train, S_val, S_test
├── models/                    # trained checkpoints (+ SHA-256 hashes)
├── src/
│   ├── data.py                # loading, normalization, split creation
│   ├── models.py              # architectures + BlackBoxModel/QueryCounter wrappers
│   ├── train.py               # train baseline and pool models
│   ├── attacks/
│   │   ├── ga_attack.py
│   │   ├── gp_primitives.py   # typed image operations
│   │   ├── gp_attack.py       # evolution, tournament & lexicase
│   │   └── reference.py       # Square / PGD
│   ├── ensemble/
│   │   ├── aggregators.py     # hard, soft, stacking
│   │   └── ga_selection.py    # GA member selection
│   ├── evaluate.py            # metrics, transfer/adaptive protocol
│   └── stats.py               # Wilcoxon, McNemar, bootstrap
├── experiments/               # one script per experiment E1..E7
├── results/                   # CSV/JSON logs
├── figures/
└── report/
```

---

## 18. Timeline

| Week | Milestone |
|---|---|
| 1 | Topic confirmed with instructor; environment; CIFAR-10 pipeline; train baseline |
| 2 | Train model pool (M2–M7); create fixed splits; wrappers and query counter |
| 3 | GA attack + Square/PGD references; experiment E1 |
| 4 | GP primitives and evolution (tournament); first readable programs |
| 5 | Lexicase selection; experiment E2; GP ablations |
| 6 | Ensembles (hard/soft/stacking); GA member selection; experiment E3 (transfer) |
| 7 | Adaptive attacks E4, E5; ε sweep E6 |
| 8 | Statistics, figures, write report; final reproducibility check |

---

## 19. Expected Results and Discussion Points

- **GA vs. GP:** GA should reach a higher per-image ASR (it optimizes each image separately), while GP gives a **reusable, interpretable** attack with a far lower **amortized** per-image query cost. The discussion centres on the trade-off between *specificity and generality*.
- **Lexicase vs. tournament:** we expect lexicase to keep behavioural diversity and narrow the train–test gap. If it does not, report and analyze that honestly. A negative result is still a result.
- **What GP discovers:** if the evolved programs keep choosing high-frequency operators (checkerboard, sharpening, gratings), this supports the frequency-vulnerability view of CNNs (FVDE). It is also a good place to discuss why a ViT member may resist differently.
- **Ensembles:** we expect E-GA > E-rand > E-homog in robustness. Transfer robustness will likely look much better than adaptive robustness. Quantifying this gap is a key contribution.
- **Hard voting:** it may look robust against score-based attacks only because it hides probabilities. E5 tests this directly (information masking vs. real robustness).

---

## 20. Threats to Validity and Limitations

| Threat | Mitigation |
|---|---|
| Overfitting GP to training images | Strict train/val/test split; report generalization gap |
| Information leakage in ensemble selection | Selection on `S_val` attacks only; evaluate on `S_test` |
| Weak attacks give false robustness | Adaptive attacks + Square/PGD references + query-vs-ASR curves |
| Gradient/score masking by hard voting | Decision-based fitness variant (E5) |
| Hyper-parameter bias | Same tuning budget for every method; report all settings |
| Single dataset | Optional GTSRB replication; discuss generality |
| Small images (32×32) | Acknowledge; cost of scaling to ImageNet noted as future work |
| Novelty claim | Extended literature search before submission; "to the best of our knowledge" wording |

---

## 21. Ethical Considerations

Adversarial attack research is dual-use. This project:
- uses only public benchmark data and self-trained models;
- attacks no deployed real-world system;
- frames all findings as **robustness evaluation** to help build stronger defenses;
- reports defensive implications (which ensemble configurations resist evolutionary attacks) alongside the attack results.

---

## 22. Mapping to Course Requirements

| Requirement (Project A) | Where addressed |
|---|---|
| Select and justify image dataset | §8 |
| Train baseline, evaluate on held-out test set | §9 |
| Fixed set of correctly classified samples used for all attacks | §8 (S_test), §13 |
| Target classifier fixed during attacks | §7, §9 (frozen + hash) |
| GA: chromosome representation | §10.1 |
| GA: fitness rewarding misclassification and penalizing change | §10.2 |
| GA: justified selection, crossover, mutation | §10.3 |
| GA: perturbation limit + query cost | §7, §10.1, §10.4 |
| GP: image-transformation programs | §11.1 |
| GP: terminals + ≥ 5 meaningful image functions | §11.3, §11.4 (10 functions) |
| GP: fitness across multiple images + complexity penalty | §11.5 |
| GP: test on separate unseen images | §8, §11.8 |
| GP: print and explain best program | §11.8 |
| Ensemble of multiple models / configurations | §12.1, §12.2 |
| Hard / soft voting / stacking | §12.4 |
| Ensemble on clean + GA/GP adversarial inputs | §13.1 |
| Compare ensemble vs. baseline robustness | §13, §14 |
| Clean acc., adversarial acc., ASR | §13.2 |
| L∞ and L2 perturbation size | §13.2 |
| Queries / computational cost for GA and GP | §10.4, §11.7, §13.2 |
| Original / adversarial / difference visualizations | §13.3 |
| Discuss strengths, weaknesses, limitations | §19, §20 |

---

## 23. References

1. Alzantot, M. et al. *GenAttack: Practical Black-box Attacks with Gradient-Free Optimization.* GECCO 2019. https://arxiv.org/abs/1805.11090
2. Ilie, A., Popescu, M., Stefanescu, A. *EvoBA: An Evolution Strategy as a Strong Baseline for Black-Box Adversarial Attacks.* 2021. https://arxiv.org/abs/2107.05754
3. Chen, J. et al. *POBA-GA: Perturbation Optimized Black-Box Adversarial Attacks via Genetic Algorithm.* https://scispace.com/papers/poba-ga-perturbation-optimized-black-box-adversarial-attacks-5v9o0l3b3ags
4. Kim, H. S., Luo, G., Chen, C. *MoCo-EA: Exploiting Adversarial Mode Connectivity for Efficient Evolutionary Attacks.* 2026. https://scispace.com/papers/moco-ea-exploiting-adversarial-mode-connectivity-for-gvmlhvxpm6wi
5. Song, X. et al. *A Two-Stage Frequency-Domain Generation Algorithm Based on Differential Evolution for Black-Box Adversarial Samples.* Expert Systems with Applications, 2024. https://scispace.com/papers/a-two-stage-frequency-domain-generation-algorithm-based-on-364toj2ald
6. Gupta, N., Khosravy, M., Pasquali, A. et al. *Deep Learning Security Breach by Evolutionary Universal Perturbation Attack (EUPA).* IEEE Transactions on Artificial Intelligence, 2024. https://scispace.com/papers/deep-learning-security-breach-by-evolutionary-universal-2oljyeu7o4
7. Wang, S., Khosravy, M., Gupta, N. et al. *Towards Robust Universal Perturbation Attacks: A Float-Coded, Penalty-Driven Evolutionary Approach.* 2026. https://arxiv.org/abs/2601.12624
8. *Effective Universal Unrestricted Adversarial Attacks using a MOE Approach.* 2021. https://arxiv.org/abs/2103.00250
9. Sun, J. et al. *Multi-objective Evolutionary Search of Variable-length Composite Semantic Perturbations (MES-VCSP).* 2023. https://scispace.com/papers/multi-objective-evolutionary-search-of-variable-length-28xhe18asw
10. Radionov, R., Levina, A. B. *A Compositional Framework for Automated Discovery of Adversarial Attacks.* 2026. https://scispace.com/papers/a-compositional-framework-for-automated-discovery-of-mxhh1xw4r1nx
11. *Art-Attack: Black-Box Adversarial Attack via Evolutionary Art.* 2022. https://arxiv.org/abs/2203.04405
12. *TREND: Transferability-Based Robust ENsemble Design.* IEEE Transactions on Artificial Intelligence, 2023. https://scispace.com/papers/trend-transferability-based-robust-ensemble-design-29k7kswn
13. Ebrahimpour-Boroojeny, A., Sundaram, H., Chandrasekaran, V. *LOTOS: Layer-wise Orthogonalization for Training Robust Ensembles.* 2024. https://scispace.com/papers/lotos-layer-wise-orthogonalization-for-training-robust-3a4tei2hf88n
14. He, S. et al. *Frequency Vulnerabilities Diversity Ensemble for Improving Adversarial Robustness (FVDE).* 2024. https://scispace.com/papers/frequency-vulnerabilities-diversity-ensemble-for-improving-40o6c2ilvl
15. Tang, B. et al. *Ensemble Diversity Facilitates Adversarial Transferability.* 2024. https://scispace.com/papers/ensemble-diversity-facilitates-adversarial-transferability-5n6a6ukga72k
16. Zhang, F. et al. *Improving Adversarial Robustness of Ensemble Classifiers by Diversified Feature Selection and Stochastic Aggregation.* Mathematics, 2024. https://scispace.com/papers/improving-adversarial-robustness-of-ensemble-classifiers-by-37jb20xgxm
17. *An Evolutionary Algorithm for Black-Box Adversarial Attack Against Explainable Methods.* TMLR, 2025. https://openreview.net/forum?id=MlUP5Euj6S
18. Andriushchenko, M. et al. *Square Attack: A Query-Efficient Black-Box Adversarial Attack via Random Search.* ECCV 2020.
19. Madry, A. et al. *Towards Deep Learning Models Resistant to Adversarial Attacks (PGD).* ICLR 2018.
20. Carlini, N., Wagner, D. *Towards Evaluating the Robustness of Neural Networks.* IEEE S&P 2017.
21. Spector, L. *Assessment of Problem Modality by Differential Performance of Lexicase Selection in Genetic Programming.* GECCO 2012. La Cava, W. et al. *ε-Lexicase Selection for Regression.* GECCO 2016.
22. Fortin, F.-A. et al. *DEAP: Evolutionary Algorithms Made Easy.* JMLR 2012.
23. Krizhevsky, A. *Learning Multiple Layers of Features from Tiny Images (CIFAR-10).* 2009.
24. Croce, F. et al. *RobustBench: A Standardized Adversarial Robustness Benchmark.* NeurIPS Datasets & Benchmarks 2021.
