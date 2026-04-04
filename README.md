# Mlops-DLops

## Assignment 5 — ViT-S Fine-tuning on CIFAR-100 with LoRA (PEFT)

Fine-tune a **ViT-Small** (pretrained on ImageNet-21k) on **CIFAR-100** with and without LoRA parameter-efficient fine-tuning.

### 🔗 Links
- 📊 [WandB Project](https://wandb.ai/YOUR_ENTITY/DLOps-Assignment5-ViT-CIFAR100)
- 🤗 [HuggingFace Model](https://huggingface.co/YOUR_USERNAME/vit-small-cifar100-lora)

### 📂 Assignment5/
- `q1_vit_cifar100.ipynb` — Full step-by-step notebook (14 steps)
- `requirements.txt` — Python library requirements
- `Dockerfile` — Docker container for GPU training
- `README.md` — Full documentation with tables and results

### Quick Start (Docker)
```bash
cd Assignment5
docker build -t vit-cifar100-lora .
docker run --gpus all -it -p 8888:8888 \
  -e WANDB_API_KEY=your_key \
  -e HF_TOKEN=your_token \
  vit-cifar100-lora
```
Open `http://localhost:8888` → run `q1_vit_cifar100.ipynb`
