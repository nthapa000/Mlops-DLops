# Assignment 5 — ViT-S Fine-tuning on CIFAR-100 with LoRA (PEFT)

> **Course**: DLOps | **Dataset**: CIFAR-100 | **Model**: ViT-Small (patch16-224)

---

## 🔗 Links

| Resource | Link |
|---|---|
| 📊 WandB Project | [DLOps-Assignment5-ViT-CIFAR100](https://wandb.ai/YOUR_ENTITY/DLOps-Assignment5-ViT-CIFAR100) |
| 🤗 HuggingFace Model | [vit-small-cifar100-lora](https://huggingface.co/YOUR_USERNAME/vit-small-cifar100-lora) |

---

## 📁 Project Structure

```
Assignment5/
├── q1_vit_cifar100.ipynb   # Main step-by-step notebook
├── requirements.txt         # Python dependencies
├── Dockerfile               # Docker container setup
├── generate_notebook.py     # Script used to generate the notebook
└── checkpoints/             # Saved model weights (auto-created)
    ├── no_lora_best.pt
    ├── lora_r2_a2_best.pt
    └── ...
```

---

## 🐳 Setup & Run with Docker (Recommended)

### 1. Build the Docker image

```bash
cd Assignment5
docker build -t vit-cifar100-lora .
```

### 2. Run with GPU support

```bash
docker run --gpus all -it --rm \
  -p 8888:8888 \
  -v $(pwd):/workspace \
  -e WANDB_API_KEY=your_wandb_api_key \
  -e HF_TOKEN=your_huggingface_token \
  vit-cifar100-lora
```

### 3. Open Jupyter Notebook

Navigate to `http://localhost:8888` and open `q1_vit_cifar100.ipynb`.

---

## 💻 Setup & Run Locally (Without Docker)

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the notebook

```bash
jupyter notebook q1_vit_cifar100.ipynb
```

Or run all cells non-interactively:

```bash
jupyter nbconvert --to notebook --execute q1_vit_cifar100.ipynb --output executed_output.ipynb
```

---

## 📋 Notebook Steps

| Step | Description |
|------|-------------|
| 1 | Install dependencies |
| 2 | Imports & global configuration |
| 3 | Load CIFAR-100 dataset (224×224, ImageNet normalization) |
| 4 | Training & evaluation helper functions |
| 5 | WandB login |
| 6 | **Experiment A**: Head-only fine-tuning (no LoRA) |
| 7 | **Experiment B**: LoRA fine-tuning — all 9 rank×alpha combinations |
| 8 | Train-val loss/accuracy tables per experiment |
| 9 | Overall test accuracy summary table |
| 10 | Training curves, class-wise accuracy histogram, LoRA gradient plots |
| 11 | Optuna hyperparameter search (rank, alpha) |
| 12 | Train best Optuna model for full 10 epochs |
| 13 | Push best model to HuggingFace Hub |
| 14 | Final results summary |

---

## 📊 Q1 Results

### Experiment Configuration

| Setting | Value |
|---------|-------|
| LoRA Target Modules | Query, Key, Value |
| Ranks | 2, 4, 8 |
| Alphas | 2, 4, 8 |
| Dropout | 0.1 |
| Epochs | 10 |
| Optimizer | AdamW (lr=3e-4) |
| Scheduler | CosineAnnealingLR |

### Test Accuracy Summary

| LoRA Layers | Rank | Alpha | Dropout | Test Acc (%) | Trainable Params |
|-------------|------|-------|---------|-------------|-----------------|
| None (head only) | — | — | — | *see WandB* | ~7,700 |
| Q, K, V | 2 | 2 | 0.1 | *see WandB* | *varies* |
| Q, K, V | 2 | 4 | 0.1 | *see WandB* | *varies* |
| Q, K, V | 2 | 8 | 0.1 | *see WandB* | *varies* |
| Q, K, V | 4 | 2 | 0.1 | *see WandB* | *varies* |
| Q, K, V | 4 | 4 | 0.1 | *see WandB* | *varies* |
| Q, K, V | 4 | 8 | 0.1 | *see WandB* | *varies* |
| Q, K, V | 8 | 2 | 0.1 | *see WandB* | *varies* |
| Q, K, V | 8 | 4 | 0.1 | *see WandB* | *varies* |
| Q, K, V | 8 | 8 | 0.1 | *see WandB* | *varies* |
| **Q, K, V (Optuna best)** | **best_r** | **best_α** | **0.1** | **best** | **—** |

> **Note**: Fill in actual values from WandB after running the notebook.

### Train-Val Tables per Experiment

See WandB dashboard for detailed per-epoch tables and the notebook Step 8 output.

---

## 🏆 Optuna Hyperparameter Search

- **Search space**: rank ∈ {2, 4, 8, 16}, alpha ∈ {2, 4, 8, 16, 32}
- **Trials**: 15
- **Objective**: Maximize validation accuracy
- **Pruner**: MedianPruner

---

## 📦 Model Weights

| Model | Location |
|-------|---------|
| No-LoRA best | `checkpoints/no_lora_best.pt` |
| LoRA best (per experiment) | `checkpoints/lora_r{rank}_a{alpha}_best.pt` |
| Optuna best (HuggingFace) | [HuggingFace Hub](https://huggingface.co/YOUR_USERNAME/vit-small-cifar100-lora) |

---

## 📝 Environment Variables

| Variable | Description |
|----------|-------------|
| `WANDB_API_KEY` | Your WandB API key |
| `HF_TOKEN` | Your HuggingFace token |
