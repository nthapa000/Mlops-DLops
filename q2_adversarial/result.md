# Results - Assignment 5 Question 2: Adversarial Attacks and Detection

This document provides a comprehensive report on the implementation and evaluation of adversarial attacks and detection models using the ResNet architecture on CIFAR-10.

## Part (i): FGSM Attack (Scratch vs. IBM ART)

### 1. Classification Performance
- **Model:** ResNet18 (non-pretrained, trained from scratch).
- **Dataset:** CIFAR-10 (trained on 50% subset, tested on full 10k set).
- **Clean Test Classification Accuracy:** **79.74%**  
  > [!NOTE]
  > Exceeded the target of ≥ 72%.

### 2. FGSM Attack Accuracy Comparison (ε = 0.03)
| Implementation | Accuracy | Perturbation Impact |
| :--- | :--- | :--- |
| **Clean (No Attack)** | 79.74% | baseline |
| **FGSM From Scratch** | **31.80%** | Higher impact (-47.94%) |
| **FGSM IBM ART** | **43.70%** | Moderate impact (-36.04%) |

### 3. Perturbation Strength vs. Accuracy Drop
The following ε values were evaluated on 1000 test samples:
- **ε = 0.01:** Scratch (62.1%) vs ART (65.9%)
- **ε = 0.05:** Scratch (20.3%) vs ART (28.4%)
- **ε = 0.10:** Scratch (11.5%) vs ART (15.7%)
- **ε = 0.30:** Scratch (6.0%) vs ART (10.7%)

### 4. Analysis
The from-scratch implementation of FGSM (using manual gradient sign calculation) consistently resulted in a more potent attack compared to the IBM ART implementation at identical ε values. Visual inspection (viewable on WandB) shows slightly more visible "salt-and-pepper" noise in the scratch version, though both remained relatively subtle for small ε.

---

## Part (ii): Adversarial Detection (ResNet-34)

### 1. Detection Performance
Adversarial detectors were implemented using a ResNet-34 binary classifier (Clean vs. Adversarial) trained on unnormalized [0, 1] pixel space with $\epsilon = 0.3$.

| Attack Type | Detection Accuracy | Target Status |
| :--- | :--- | :--- |
| **PGD (Projected Gradient Descent)** | **99.4%** | Exceeded ≥ 70% ✅ |
| **BIM (Basic Iterative Method)** | **99.5%** | Exceeded ≥ 70% ✅ |

### 2. Comparison
Both PGD and BIM attacks were detected with extremely high accuracy (99%+). By training on the **raw unnormalized pixel space**, the detector successfully learned the high-frequency perturbation patterns that are often smoothed out during standard normalization.

---

## Visual Samples and Logging (WandB)
10 samples each for FGSM (triplets), PGD (pairs), and BIM (pairs) were successfully logged to **Weights & Biases**.

**Live Dashboard:** [WandB Project: Q2-Adversarial-ART](https://wandb.ai/m25csa019-iit-jodhpur/Q2-Adversarial-ART/runs/oq4j17yx)

### Local Visualizations
- `outputs/fgsm_visual.png`: Original vs. Scratch vs. ART FGSM comparison.
- `outputs/eps_vs_acc.png`: Perturbation strength vs. accuracy drop plot.
- `outputs/detection_visual_v2.png`: Samples of detected PGD and BIM adversarial images.
