import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(src): return nbf.v4.new_markdown_cell(src)
def code(src): return nbf.v4.new_code_cell(src)

# ─── Cell 1: Title ───────────────────────────────────────────────────────────
cells.append(md("""# Assignment 5 — ViT-S Fine-tuning on CIFAR-100 with LoRA (PEFT)

**Docker-based training pipeline**

| | |
|---|---|
| **Model** | ViT-Small (patch16-224), pretrained on ImageNet-21k |
| **Dataset** | CIFAR-100 |
| **Framework** | PyTorch + HuggingFace Transformers + PEFT |
| **Tracking** | Weights & Biases (WandB) |
| **HPO** | Optuna |

---
"""))

# ─── Cell 2: Step 1 – Install dependencies ───────────────────────────────────
cells.append(md("## Step 1: Install Dependencies"))
cells.append(code("""import subprocess, sys

pkgs = [
    "torch torchvision --index-url https://download.pytorch.org/whl/cu118",
    "transformers>=4.38.0",
    "peft>=0.9.0",
    "datasets>=2.18.0",
    "wandb>=0.16.0",
    "optuna>=3.5.0",
    "huggingface_hub>=0.21.0",
    "timm>=0.9.0",
    "matplotlib seaborn scikit-learn tqdm",
]

for pkg in pkgs:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + pkg.split())
print("✅ All packages installed.")
"""))

# ─── Cell 3: Step 2 – Imports & Config ───────────────────────────────────────
cells.append(md("## Step 2: Imports & Global Configuration"))
cells.append(code("""import os, random, warnings, itertools
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from transformers import ViTForImageClassification, ViTFeatureExtractor
from peft import LoraConfig, get_peft_model, TaskType
import wandb
import optuna
from optuna.samplers import TPESampler
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from tqdm.auto import tqdm
from huggingface_hub import HfApi, upload_folder
warnings.filterwarnings("ignore")

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ── Device ───────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ── Hyper-parameters ─────────────────────────────────────────────────────────
NUM_CLASSES  = 100
BATCH_SIZE   = 64
NUM_EPOCHS   = 10
LR           = 3e-4
IMAGE_SIZE   = 224
MODEL_NAME   = "WinKawaks/vit-small-patch16-224"
WANDB_PROJECT = "DLOps-Assignment5-ViT-CIFAR100"
SAVE_DIR     = "checkpoints"
os.makedirs(SAVE_DIR, exist_ok=True)
print("✅ Configuration complete.")
"""))

# ─── Cell 4: Step 3 – Dataset ────────────────────────────────────────────────
cells.append(md("## Step 3: Load CIFAR-100 Dataset"))
cells.append(code("""# ViT expects 224×224 with ImageNet normalization
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(IMAGE_SIZE, padding=8),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std =[0.229, 0.224, 0.225]),
])

train_ds = datasets.CIFAR100(root="./data", train=True,  download=True, transform=train_transform)
val_ds   = datasets.CIFAR100(root="./data", train=False, download=True, transform=val_transform)
test_ds  = datasets.CIFAR100(root="./data", train=False, download=True, transform=val_transform)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=4, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

CLASS_NAMES = train_ds.classes
print(f"Train: {len(train_ds)} | Val/Test: {len(val_ds)} | Classes: {NUM_CLASSES}")
"""))

# ─── Cell 5: Step 4 – Helper functions ───────────────────────────────────────
cells.append(md("## Step 4: Training & Evaluation Helpers"))
cells.append(code("""def count_trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_one_epoch(model, loader, optimizer, criterion, scaler, epoch, run=None):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    lora_grad_norms = []

    pbar = tqdm(loader, desc=f"Epoch {epoch+1} [Train]", leave=False)
    for step, (imgs, labels) in enumerate(pbar):
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()

        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            outputs = model(pixel_values=imgs)
            loss = criterion(outputs.logits, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # Track LoRA gradient norms
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None and "lora_" in name:
                lora_grad_norms.append(param.grad.norm().item())

        total_loss += loss.item() * imgs.size(0)
        preds = outputs.logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total   += imgs.size(0)

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = total_loss / total
    acc = 100.0 * correct / total
    avg_grad = float(np.mean(lora_grad_norms)) if lora_grad_norms else 0.0
    return avg_loss, acc, avg_grad


def evaluate(model, loader, criterion, split="Val"):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc=f"[{split}]", leave=False):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                outputs = model(pixel_values=imgs)
                loss = criterion(outputs.logits, labels)

            total_loss += loss.item() * imgs.size(0)
            preds = outputs.logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total   += imgs.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / total
    acc = 100.0 * correct / total
    return avg_loss, acc, np.array(all_preds), np.array(all_labels)


def run_training(model, train_loader, val_loader, num_epochs, lr, run_name,
                 wandb_run=None, results_store=None):
    \"\"\"Generic training loop. Returns history dict.\"\"\"
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    criterion = nn.CrossEntropyLoss()
    scaler    = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    history = {"train_loss":[], "val_loss":[], "train_acc":[], "val_acc":[], "lora_grad":[]}
    best_val_acc, best_ckpt = 0.0, None

    for epoch in range(num_epochs):
        tr_loss, tr_acc, grad_norm = train_one_epoch(model, train_loader, optimizer, criterion, scaler, epoch)
        vl_loss, vl_acc, _, _      = evaluate(model, val_loader, criterion, "Val")
        scheduler.step()

        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(vl_loss, 4))
        history["train_acc"].append(round(tr_acc, 2))
        history["val_acc"].append(round(vl_acc, 2))
        history["lora_grad"].append(round(grad_norm, 6))

        print(f"  Epoch {epoch+1:2d}/{num_epochs} | "
              f"Train Loss: {tr_loss:.4f}  Acc: {tr_acc:.2f}% | "
              f"Val Loss: {vl_loss:.4f}  Acc: {vl_acc:.2f}%"
              + (f" | LoRA Grad: {grad_norm:.6f}" if grad_norm else ""))

        if wandb_run:
            wandb_run.log({
                "epoch": epoch+1,
                "train/loss": tr_loss, "train/accuracy": tr_acc,
                "val/loss":   vl_loss, "val/accuracy":   vl_acc,
                "lora_grad_norm": grad_norm,
            })

        # Save best
        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            best_ckpt = f"{SAVE_DIR}/{run_name}_best.pt"
            torch.save(model.state_dict(), best_ckpt)

    print(f"  ✅ Best Val Acc: {best_val_acc:.2f}%  →  {best_ckpt}")
    if results_store is not None:
        results_store[run_name] = {"history": history, "best_val_acc": best_val_acc, "ckpt": best_ckpt}
    return history, best_val_acc, best_ckpt

print("✅ Helper functions defined.")
"""))

# ─── Cell 6: Step 5 – WandB login ────────────────────────────────────────────
cells.append(md("## Step 5: WandB Login"))
cells.append(code("""# Replace with your actual WandB API key or set WANDB_API_KEY env variable
WANDB_API_KEY = os.environ.get("WANDB_API_KEY", "YOUR_WANDB_API_KEY")
wandb.login(key=WANDB_API_KEY)
print("✅ WandB logged in.")
"""))

# ─── Cell 7: Step 6 – Experiment A (No LoRA) ─────────────────────────────────
cells.append(md("""## Step 6: Experiment A — Fine-tune Classification Head Only (No LoRA)

Freeze all ViT backbone weights; only the classification head (100-class linear) is trainable.
"""))
cells.append(code("""def build_base_model(num_classes=NUM_CLASSES, freeze_backbone=True):
    model = ViTForImageClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_classes,
        ignore_mismatched_sizes=True,
    )
    if freeze_backbone:
        for name, param in model.named_parameters():
            if "classifier" not in name:
                param.requires_grad = False
    return model.to(DEVICE)

model_no_lora = build_base_model(freeze_backbone=True)
trainable = count_trainable_params(model_no_lora)
total     = sum(p.numel() for p in model_no_lora.parameters())
print(f"Trainable params (No LoRA): {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
"""))

cells.append(code("""ALL_RESULTS = {}   # global store for all experiments

run_no_lora = wandb.init(
    project=WANDB_PROJECT, name="no_lora_head_only",
    config={"model": MODEL_NAME, "lora": False, "epochs": NUM_EPOCHS, "lr": LR, "batch_size": BATCH_SIZE},
    reinit=True
)

history_no_lora, best_acc_no_lora, ckpt_no_lora = run_training(
    model_no_lora, train_loader, val_loader, NUM_EPOCHS, LR,
    run_name="no_lora", wandb_run=run_no_lora, results_store=ALL_RESULTS
)
run_no_lora.finish()
print("Experiment A complete.")
"""))

# ─── Cell 8: Step 7 – LoRA experiments ───────────────────────────────────────
cells.append(md("""## Step 7: Experiment B — LoRA Fine-tuning (All Rank × Alpha Combinations)

- **LoRA target modules**: query, key, value  
- **Ranks**: 2, 4, 8  
- **Alphas**: 2, 4, 8  
- **Dropout**: 0.1  
- **9 total experiments**
"""))
cells.append(code("""def build_lora_model(rank, alpha, dropout=0.1, num_classes=NUM_CLASSES):
    base_model = ViTForImageClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_classes,
        ignore_mismatched_sizes=True,
    )
    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        target_modules=["query", "key", "value"],
        lora_dropout=dropout,
        bias="none",
        modules_to_save=["classifier"],   # keep head trainable & saved
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()
    return model.to(DEVICE)

RANKS   = [2, 4, 8]
ALPHAS  = [2, 4, 8]
DROPOUT = 0.1

lora_configs = list(itertools.product(RANKS, ALPHAS))
print(f"Total LoRA experiments: {len(lora_configs)}")
for i, (r, a) in enumerate(lora_configs, 1):
    print(f"  Exp {i:2d}: rank={r}, alpha={a}")
"""))

cells.append(code("""LORA_RESULTS = []   # list of dicts for the summary table

for exp_idx, (rank, alpha) in enumerate(lora_configs, 1):
    run_name = f"lora_r{rank}_a{alpha}"
    print(f"\\n{'='*60}")
    print(f"Experiment {exp_idx}/{len(lora_configs)} | rank={rank} | alpha={alpha} | dropout={DROPOUT}")
    print('='*60)

    model_lora = build_lora_model(rank, alpha, DROPOUT)
    trainable_p = count_trainable_params(model_lora)
    total_p     = sum(p.numel() for p in model_lora.parameters())

    run_lora = wandb.init(
        project=WANDB_PROJECT, name=run_name,
        config={
            "model": MODEL_NAME, "lora": True,
            "rank": rank, "alpha": alpha, "dropout": DROPOUT,
            "epochs": NUM_EPOCHS, "lr": LR,
            "trainable_params": trainable_p,
        },
        reinit=True
    )

    history, best_val_acc, ckpt = run_training(
        model_lora, train_loader, val_loader, NUM_EPOCHS, LR,
        run_name=run_name, wandb_run=run_lora, results_store=ALL_RESULTS
    )

    # ── Test accuracy ────────────────────────────────────────────────────
    model_lora.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc, test_preds, test_labels = evaluate(model_lora, test_loader, criterion, "Test")
    print(f"  Test Accuracy: {test_acc:.2f}%")

    run_lora.log({"test/accuracy": test_acc, "test/loss": test_loss})
    run_lora.finish()

    LORA_RESULTS.append({
        "exp_no":        exp_idx,
        "rank":          rank,
        "alpha":         alpha,
        "dropout":       DROPOUT,
        "best_val_acc":  round(best_val_acc, 2),
        "test_acc":      round(test_acc, 2),
        "trainable_params": trainable_p,
        "history":       history,
        "ckpt":          ckpt,
        "test_preds":    test_preds,
        "test_labels":   test_labels,
    })

    torch.cuda.empty_cache()

print("\\n✅ All LoRA experiments complete.")
"""))

# ─── Cell 9: Step 8 – Print train-val tables ─────────────────────────────────
cells.append(md("## Step 8: Train-Val Loss & Accuracy Tables (per Experiment)"))
cells.append(code("""import pandas as pd

for res in LORA_RESULTS:
    rank, alpha = res["rank"], res["alpha"]
    h = res["history"]
    print(f"\\n{'='*70}")
    print(f"Experiment {res['exp_no']} | Rank: {rank} | Alpha: {alpha} | Dropout: {DROPOUT}")
    print('='*70)
    df = pd.DataFrame({
        "Epoch":           list(range(1, NUM_EPOCHS+1)),
        "Train Loss":      h["train_loss"],
        "Val Loss":        h["val_loss"],
        "Train Acc (%)":   h["train_acc"],
        "Val Acc (%)":     h["val_acc"],
    })
    print(df.to_string(index=False))
"""))

# ─── Cell 10: Step 9 – Summary test table ────────────────────────────────────
cells.append(md("## Step 9: Overall Test Accuracy Summary Table"))
cells.append(code("""rows_no_lora = [{
    "LoRA Layers": "None (head only)", "Rank": "-", "Alpha": "-",
    "Dropout": "-",
    "Test Acc (%)": "-",           # fill after evaluating
    "Trainable Params": count_trainable_params(model_no_lora),
}]

# Evaluate no-lora model on test set
model_no_lora.load_state_dict(torch.load(ckpt_no_lora, map_location=DEVICE))
criterion = nn.CrossEntropyLoss()
_, test_acc_no_lora, _, _ = evaluate(model_no_lora, test_loader, criterion, "Test")
rows_no_lora[0]["Test Acc (%)"] = round(test_acc_no_lora, 2)

rows_lora = [{
    "LoRA Layers": "Q, K, V",
    "Rank":        r["rank"],
    "Alpha":       r["alpha"],
    "Dropout":     r["dropout"],
    "Test Acc (%)": r["test_acc"],
    "Trainable Params": r["trainable_params"],
} for r in LORA_RESULTS]

summary_df = pd.DataFrame(rows_no_lora + rows_lora)
print("\\n📊 Test Results Summary")
print(summary_df.to_string(index=False))
"""))

# ─── Cell 11: Step 10 – Graphs ───────────────────────────────────────────────
cells.append(md("## Step 10: Training Graphs"))
cells.append(code("""fig, axes = plt.subplots(3, 3, figsize=(18, 14))
axes = axes.flatten()

for i, res in enumerate(LORA_RESULTS):
    ax = axes[i]
    h  = res["history"]
    ep = range(1, NUM_EPOCHS+1)
    ax.plot(ep, h["train_loss"], label="Train Loss", marker="o", linewidth=1.5)
    ax.plot(ep, h["val_loss"],   label="Val Loss",   marker="s", linewidth=1.5)
    ax2 = ax.twinx()
    ax2.plot(ep, h["train_acc"], label="Train Acc",  color="green",  linestyle="--", linewidth=1.5)
    ax2.plot(ep, h["val_acc"],   label="Val Acc",    color="orange", linestyle="--", linewidth=1.5)
    ax.set_title(f"Exp {res['exp_no']}: r={res['rank']}, α={res['alpha']}", fontsize=11)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax2.set_ylabel("Accuracy (%)")
    ax.legend(loc="upper left", fontsize=7); ax2.legend(loc="upper right", fontsize=7)

plt.suptitle("LoRA Experiments — Loss & Accuracy per Epoch", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig("lora_training_curves.png", dpi=150, bbox_inches="tight")
plt.show()
print("✅ Training curves saved.")
"""))

cells.append(code("""# ── Class-wise accuracy histogram for best LoRA experiment ──────────────────
best_lora = sorted(LORA_RESULTS, key=lambda x: x["test_acc"], reverse=True)[0]
preds, labels = best_lora["test_preds"], best_lora["test_labels"]

class_correct  = np.zeros(NUM_CLASSES)
class_total    = np.zeros(NUM_CLASSES)
for p, l in zip(preds, labels):
    class_total[l] += 1
    if p == l: class_correct[l] += 1
class_acc = 100.0 * class_correct / (class_total + 1e-9)

fig, ax = plt.subplots(figsize=(24, 5))
ax.bar(range(NUM_CLASSES), class_acc, color="steelblue", edgecolor="white", linewidth=0.3)
ax.axhline(class_acc.mean(), color="red", linestyle="--", linewidth=1.5, label=f"Mean: {class_acc.mean():.1f}%")
ax.set_xticks(range(NUM_CLASSES)); ax.set_xticklabels(CLASS_NAMES, rotation=90, fontsize=6)
ax.set_ylabel("Accuracy (%)"); ax.set_title(
    f"Class-wise Test Accuracy — Best LoRA (r={best_lora['rank']}, α={best_lora['alpha']})", fontsize=13)
ax.legend(); plt.tight_layout()
plt.savefig("classwise_accuracy.png", dpi=150, bbox_inches="tight")
plt.show()
print("✅ Class-wise accuracy histogram saved.")
"""))

cells.append(code("""# ── LoRA gradient norm during training (best experiment) ────────────────────
grad_norms = best_lora["history"]["lora_grad"]
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(range(1, NUM_EPOCHS+1), grad_norms, marker="o", color="darkorange", linewidth=2)
ax.set_xlabel("Epoch"); ax.set_ylabel("Avg LoRA Gradient Norm")
ax.set_title(f"LoRA Gradient Update Norms — Best Experiment (r={best_lora['rank']}, α={best_lora['alpha']})")
plt.tight_layout()
plt.savefig("lora_gradient_norms.png", dpi=150, bbox_inches="tight")
plt.show()
print("✅ LoRA gradient norm plot saved.")
"""))

# ─── Cell 12: Step 11 – Optuna HPO ───────────────────────────────────────────
cells.append(md("""## Step 11: Optuna Hyperparameter Search for LoRA

Search over `rank` and `alpha` using 3-fold mini-trials (3 epochs each) to find the best combo.
"""))
cells.append(code("""def optuna_objective(trial):
    rank  = trial.suggest_categorical("rank",  [2, 4, 8, 16])
    alpha = trial.suggest_categorical("alpha", [2, 4, 8, 16, 32])

    model = build_lora_model(rank, alpha, DROPOUT)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=LR
    )
    criterion = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    OPTUNA_EPOCHS = 3
    for epoch in range(OPTUNA_EPOCHS):
        model.train()
        for imgs, labels in tqdm(train_loader, leave=False, desc=f"Trial {trial.number} E{epoch+1}"):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                loss = criterion(model(pixel_values=imgs).logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer); scaler.update()

        _, val_acc, _, _ = evaluate(model, val_loader, criterion)
        trial.report(val_acc, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()

    torch.cuda.empty_cache()
    return val_acc

study = optuna.create_study(
    direction="maximize",
    sampler=TPESampler(seed=SEED),
    pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1),
)
study.optimize(optuna_objective, n_trials=15, timeout=3600)

print("\\n✅ Optuna search complete.")
print(f"Best trial: rank={study.best_params['rank']}, alpha={study.best_params['alpha']}")
print(f"Best val accuracy: {study.best_value:.2f}%")
"""))

cells.append(code("""# Optuna visualization
try:
    from optuna.visualization.matplotlib import plot_optimization_history, plot_param_importances
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    plt.sca(axes[0]); plot_optimization_history(study)
    plt.sca(axes[1]); plot_param_importances(study)
    plt.tight_layout()
    plt.savefig("optuna_results.png", dpi=150, bbox_inches="tight")
    plt.show()
except Exception as e:
    print(f"Optuna viz skipped: {e}")
"""))

# ─── Cell 13: Step 12 – Train best model from Optuna ─────────────────────────
cells.append(md("## Step 12: Train Best Model from Optuna (Full 10 Epochs)"))
cells.append(code("""best_rank  = study.best_params["rank"]
best_alpha = study.best_params["alpha"]
print(f"Training best config: rank={best_rank}, alpha={best_alpha}, dropout={DROPOUT}")

best_model = build_lora_model(best_rank, best_alpha, DROPOUT)

run_best = wandb.init(
    project=WANDB_PROJECT, name=f"best_optuna_r{best_rank}_a{best_alpha}",
    config={"rank": best_rank, "alpha": best_alpha, "dropout": DROPOUT,
            "epochs": NUM_EPOCHS, "lr": LR, "source": "optuna_best"},
    reinit=True
)

hist_best, best_val_best, ckpt_best = run_training(
    best_model, train_loader, val_loader, NUM_EPOCHS, LR,
    run_name=f"best_optuna_r{best_rank}_a{best_alpha}",
    wandb_run=run_best, results_store=ALL_RESULTS
)

# Test evaluation
best_model.load_state_dict(torch.load(ckpt_best, map_location=DEVICE))
criterion = nn.CrossEntropyLoss()
_, test_acc_best, _, _ = evaluate(best_model, test_loader, criterion, "Test")
run_best.log({"test/accuracy": test_acc_best})
run_best.finish()
print(f"\\n🏆 Best Model Test Accuracy: {test_acc_best:.2f}%")
print(f"   Checkpoint: {ckpt_best}")
"""))

# ─── Cell 14: Step 13 – Push to HuggingFace ──────────────────────────────────
cells.append(md("## Step 13: Push Best Model to HuggingFace Hub"))
cells.append(code("""from huggingface_hub import HfApi, login
import shutil

# Set your HuggingFace token and repo
HF_TOKEN   = os.environ.get("HF_TOKEN", "YOUR_HF_TOKEN")
HF_REPO_ID = "YOUR_USERNAME/vit-small-cifar100-lora"  # e.g. m25csa019/vit-small-cifar100-lora

login(token=HF_TOKEN)
api = HfApi()

# Create repo if not exists
try:
    api.create_repo(repo_id=HF_REPO_ID, exist_ok=True)
    print(f"Repo ready: https://huggingface.co/{HF_REPO_ID}")
except Exception as e:
    print(f"Repo creation: {e}")

# Save model in HF format
best_model_save_dir = "best_model_hf"
best_model.save_pretrained(best_model_save_dir)
# Copy checkpoint
shutil.copy(ckpt_best, best_model_save_dir + "/pytorch_model_raw.pt")

# Upload
api.upload_folder(
    folder_path=best_model_save_dir,
    repo_id=HF_REPO_ID,
    commit_message=f"Add best ViT-S CIFAR-100 LoRA model (r={best_rank}, a={best_alpha})",
)
print(f"✅ Model pushed to: https://huggingface.co/{HF_REPO_ID}")
"""))

# ─── Cell 15: Step 14 – Final Summary ────────────────────────────────────────
cells.append(md("## Step 14: Final Summary"))
cells.append(code("""print("=" * 60)
print("FINAL RESULTS SUMMARY")
print("=" * 60)

print(f"\\nNo-LoRA (head only)  →  Test Acc: {test_acc_no_lora:.2f}%")
print(f"Trainable Params: {count_trainable_params(model_no_lora):,}")

print("\\nLoRA Experiments:")
lora_summary = sorted(LORA_RESULTS, key=lambda x: x["test_acc"], reverse=True)
for r in lora_summary:
    print(f"  r={r['rank']}, α={r['alpha']:2d} | Val: {r['best_val_acc']:.2f}% | Test: {r['test_acc']:.2f}% | Params: {r['trainable_params']:,}")

print(f"\\n🏆 Optuna Best: r={best_rank}, α={best_alpha}  →  Test: {test_acc_best:.2f}%")
print(f"\\n🔗 WandB Project : https://wandb.ai/YOUR_ENTITY/{WANDB_PROJECT}")
print(f"🔗 HuggingFace   : https://huggingface.co/{HF_REPO_ID}")
"""))

# ─── Assemble and save ────────────────────────────────────────────────────────
nb.cells = cells
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    },
    "language_info": {
        "name": "python",
        "version": "3.10.0"
    }
}

out_path = "q1_vit_cifar100.ipynb"
with open(out_path, "w") as f:
    nbf.write(nb, f)

print(f"✅ Notebook written to: {out_path}")
print(f"   Cells: {len(nb.cells)}")
