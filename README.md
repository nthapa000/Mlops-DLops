# MLOps - DLOps: Assignment 5 (LoRA and Adversarial Attacks)

**Author:** Nishant Thapa  
**Roll No.:** M25CSA019  
**IIT Jodhpur, India**

---

## 🔗 Project Links

| Resource | Link |
|---|---|
| 📊 **WandB Dashboard (Q1)** | [DLOps-Assignment5-ViT-CIFAR100](https://wandb.ai/m25csa019-iit-jodhpur/DLOps-Assignment5-ViT-CIFAR100) |
| 📊 **WandB Dashboard (Q2)** | [Q2-Adversarial-ART](https://wandb.ai/m25csa019-iit-jodhpur/Q2-Adversarial-ART/runs/oq4j17yx) |
| 🤗 **HuggingFace Model** | [vit-small-cifar100-lora](https://huggingface.co/m25csa019/vit-small-cifar100-lora) |
| 📂 **GitHub Branch** | [Assignment 5](https://github.com/nthapa000/Mlops-DLops/tree/Assignment---5) |

---

## 🐳 Installation & Setup (Docker)

This project is designed to run smoothly within Docker containers on a 32-core CPU server.

### 1. Prerequisite
Ensure you have Docker installed. If using a GPU, ensure `nvidia-container-toolkit` is configured.

### 2. Build & Run Question 1 (ViT + LoRA)
```bash
cd ques_1
docker build -t q1_lora .
docker run -p 8888:8888 q1_lora
```
*Access Jupyter Notebook at `http://localhost:8888` (no token required).*

### 3. Build & Run Question 2 (Adversarial)
```bash
cd q2_adversarial
docker build -t q2_adversarial .
docker run q2_adversarial
```

---

## 💻 Local Setup (Without Docker)

### 1. Install Dependencies
```bash
pip install -r ques_1/requirements.txt
pip install -r q2_adversarial/requirements.txt
```

### 2. Run Training/Testing
- **Q1:** Run `python ques_1/q1_assign_(1).py`
- **Q2:** Run `python q2_adversarial/q2_adversarial.py` (Attack training) or `python q2_adversarial/q2_fix_detection.py` (Detection training)

---

## 📊 Question 1: ViT-S + LoRA on CIFAR-100

### 1. Experiment Summary
We fine-tuned a ViT-Small model pre-trained on ImageNet using various LoRA configurations (Rank and Alpha) on the CIFAR-100 dataset.

| LoRA Layers | Rank | Alpha | Dropout | Test Acc (%) | Trainable Params |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **None (head only)** | - | - | 0.1 | 77.03% | 38,500 |
| Q, K, V | 2 | 2 | 0.1 | 49.68% | 55,296 |
| Q, K, V | 2 | 4 | 0.1 | 59.68% | 55,296 |
| Q, K, V | 2 | 8 | 0.1 | 61.13% | 55,296 |
| Q, K, V | 4 | 2 | 0.1 | 61.10% | 110,592 |
| Q, K, V | 4 | 4 | 0.1 | 69.13% | 110,592 |
| Q, K, V | 4 | 8 | 0.1 | 72.33% | 110,592 |
| Q, K, V | 8 | 2 | 0.1 | 56.43% | 221,184 |
| Q, K, V | 8 | 4 | 0.1 | 71.23% | 221,184 |
| **Q, K, V (Best)** | **8** | **8** | **0.1** | **77.30%** | **221,184** |

### 2. Optuna Optimization
Using Optuna for hyperparameter search, we found the optimal configuration:
- **Best Rank:** 16
- **Best Alpha:** 32
- **Best Validation Accuracy:** **85.03%**

### 3. Visualizations (Q1)
| Training Curves | LoRA Gradient Norms |
|:---:|:---:|
| ![Training Curves](ques_1/q1_results/lora_training_curves.png) | ![Gradient Norms](ques_1/q1_results/lora_gradient_norms.png) |

---

## 🛡️ Question 2: Adversarial Attacks and Detection

### 1. Part (i): FGSM Attack (Scratch vs. IBM ART)
ResNet18 trained from scratch on CIFAR-10 achieved **79.74%** clean accuracy.

| Setting | Accuracy (ε = 0.03) | Performance Drop |
| :--- | :---: | :---: |
| **Clean (No Attack)** | 79.74% | baseline |
| **FGSM From Scratch** | **31.80%** | -47.94% |
| **FGSM IBM ART** | **43.70%** | -36.04% |

**Perturbation Strength (ε) vs. Accuracy:**
- **ε = 0.05:** Scratch (20.3%) vs ART (28.4%)
- **ε = 0.10:** Scratch (11.5%) vs ART (15.7%)
- **ε = 0.30:** Scratch (6.0%) vs ART (10.7%)

### 2. Part (ii): Adversarial Detection (ResNet-34)
We trained a ResNet-34 binary classifier to detect adversarial samples.

| Attack Type | Detection Accuracy | Target Requirement |
| :--- | :---: | :---: |
| **PGD (Projected Gradient Descent)** | **99.4%** | ≥ 70% ✅ |
| **BIM (Basic Iterative Method)** | **99.5%** | ≥ 70% ✅ |

### 3. Qualitative Results (Q2)

**Visual Comparison: Original vs. Adversarial (FGSM)**
![FGSM Comparison](q2_adversarial/outputs/fgsm_visual.png)

**Adversarial Detection Samples (PGD & BIM)**
![Detection Samples](q2_adversarial/outputs/detection_visual_v2.png)

---

## 📝 Observations & Insights
- **LoRA Impact:** Increasing Rank and Alpha significantly improves learning capacity. The Rank=8, Alpha=8 configuration matched the full-head fine-tuning performance with fewer trainable parameters.
- **Attack Potency:** The manual (from-scratch) FGSM implementation proved more aggressive than the IBM ART version, likely due to subtle differences in gradient application.
- **Detection Robustness:** Training on raw unnormalized pixel space allowed the detector to achieve near-perfect accuracy (99%+) by focusing on high-frequency noise patterns.

---

## 📁 Repository Structure
- `ques_1/`: ViT+LoRA experiment code and results.
- `q2_adversarial/`: Adversarial attack and detection code.
- `requirements.txt`: Combined project dependencies.
- `Dockerfile`: Production-ready container environment.
