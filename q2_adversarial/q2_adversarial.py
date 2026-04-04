#!/usr/bin/env python3
"""
Q2 — Adversarial Attacks using IBM ART
=======================================
Part (i):  FGSM from scratch vs IBM ART on ResNet-18 / CIFAR-10 (50 %)
Part (ii): Adversarial Detection (PGD & BIM) using ResNet-34 / CIFAR-10 (50 %)

WandB logging throughout.
Auto-detects GPU / CPU — uses CUDA if available.
Optimized for 32-core CPU when no GPU present.
"""

import os, sys, random, time, warnings, gc
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, TensorDataset
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import classification_report
from dotenv import load_dotenv

# ── ART ──────────────────────────────────────────────────────────────────────
from art.estimators.classification import PyTorchClassifier
from art.attacks.evasion import (FastGradientMethod,
                                 ProjectedGradientDescent,
                                 BasicIterativeMethod)

# ── Env ──────────────────────────────────────────────────────────────────────
load_dotenv()
import wandb

# ── Seed ─────────────────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# ── Device ───────────────────────────────────────────────────────────────────
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    torch.cuda.manual_seed_all(SEED)
    print(f"🚀 Using GPU: {torch.cuda.get_device_name(0)}")
    IS_GPU = True
else:
    DEVICE = torch.device("cpu")
    NCPUs = os.cpu_count() or 8
    torch.set_num_threads(NCPUs)
    torch.set_num_interop_threads(max(1, NCPUs // 4))
    os.environ["OMP_NUM_THREADS"] = str(NCPUs)
    os.environ["MKL_NUM_THREADS"] = str(NCPUs)
    print(f"⚙️  Using CPU ({NCPUs} threads)")
    IS_GPU = False

# ── Hyperparams ──────────────────────────────────────────────────────────────
BATCH_SIZE      = 256 if IS_GPU else 128
RESNET18_EPOCHS = 20  if IS_GPU else 5     # 5 epochs on CPU ≈ 50 min
RESNET34_EPOCHS = 10  if IS_GPU else 5
LR              = 0.1
MOMENTUM        = 0.9
WEIGHT_DECAY    = 5e-4
NUM_CLASSES     = 10
CIFAR_MEAN      = (0.4914, 0.4822, 0.4465)
CIFAR_STD       = (0.2470, 0.2435, 0.2616)
EPS_LIST        = [0.01, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3]
DL_WORKERS      = 4 if IS_GPU else 2
# For adversarial eval on CPU, use smaller subset for speed
ADV_SUBSET      = None if IS_GPU else 1000

CLASSES = ("plane", "car", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("Q2 — Adversarial Attacks using IBM ART")
print(f"Device: {DEVICE} | BS: {BATCH_SIZE} | R18 epochs: {RESNET18_EPOCHS}")
print("=" * 70)


# ═══════════════════════════════════════════════════════════════════════════
# DATA
# ═══════════════════════════════════════════════════════════════════════════

def get_cifar10_loaders(data_root="./data", subset_frac=0.5):
    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    full_train = torchvision.datasets.CIFAR10(root=data_root, train=True,
                                              download=True, transform=train_tf)
    full_test  = torchvision.datasets.CIFAR10(root=data_root, train=False,
                                              download=True, transform=test_tf)

    n_train = int(len(full_train) * subset_frac)
    n_test  = int(len(full_test)  * subset_frac)
    train_ds = Subset(full_train, random.sample(range(len(full_train)), n_train))
    test_ds  = Subset(full_test,  random.sample(range(len(full_test)),  n_test))

    pin = IS_GPU
    train_ld = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=DL_WORKERS, pin_memory=pin,
                          persistent_workers=True)
    test_ld  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=DL_WORKERS, pin_memory=pin,
                          persistent_workers=True)
    print(f"  CIFAR-10  train={len(train_ds)} | test={len(test_ds)}")
    return train_ld, test_ld


# ═══════════════════════════════════════════════════════════════════════════
# MODEL
# ═══════════════════════════════════════════════════════════════════════════

def build_resnet(arch="resnet18", num_classes=NUM_CLASSES):
    fn = models.resnet18 if arch == "resnet18" else models.resnet34
    model = fn(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model.to(DEVICE)


# ═══════════════════════════════════════════════════════════════════════════
# TRAINING / EVAL
# ═══════════════════════════════════════════════════════════════════════════

def train_model(model, loader, epochs, lr, desc="Train", wandb_run=None):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=MOMENTUM,
                          weight_decay=WEIGHT_DECAY, nesterov=True)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, epochs=epochs,
        steps_per_epoch=len(loader), pct_start=0.3
    )

    for epoch in range(epochs):
        model.train()
        tl, tc, tt = 0.0, 0, 0
        pbar = tqdm(loader, desc=f"{desc} {epoch+1}/{epochs}", leave=False)
        for imgs, labels in pbar:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            tl += loss.item() * imgs.size(0)
            tc += (out.argmax(1) == labels).sum().item()
            tt += imgs.size(0)
            pbar.set_postfix(loss=f"{tl/tt:.4f}", acc=f"{100*tc/tt:.1f}%")
        acc = 100 * tc / tt
        print(f"  [{desc}] Ep {epoch+1:>2}/{epochs}  "
              f"Loss={tl/tt:.4f}  Acc={acc:.2f}%")
        if wandb_run:
            wandb_run.log({f"{desc}/train_acc": acc, f"{desc}/epoch": epoch+1})
    return acc


@torch.no_grad()
def evaluate_clean(model, loader):
    model.eval()
    c, t = 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        c += (model(imgs).argmax(1) == labels).sum().item()
        t += imgs.size(0)
    return 100 * c / t


def evaluate_numpy(model, x_np, y_np):
    model.eval()
    ds = TensorDataset(torch.from_numpy(x_np).float(),
                       torch.from_numpy(y_np).long())
    ld = DataLoader(ds, batch_size=BATCH_SIZE)
    c, t = 0, 0
    with torch.no_grad():
        for x, y in ld:
            x, y = x.to(DEVICE), y.to(DEVICE)
            c += (model(x).argmax(1) == y).sum().item()
            t += x.size(0)
    return 100 * c / t


def unnorm(t):
    m = torch.tensor(CIFAR_MEAN).view(3,1,1)
    s = torch.tensor(CIFAR_STD).view(3,1,1)
    return (t * s + m).clamp(0, 1)


def collect_numpy(loader, max_n=None):
    xs, ys = [], []
    cnt = 0
    for imgs, labels in loader:
        xs.append(imgs.numpy()); ys.append(labels.numpy())
        cnt += imgs.size(0)
        if max_n and cnt >= max_n:
            break
    x, y = np.concatenate(xs), np.concatenate(ys)
    if max_n and len(x) > max_n:
        x, y = x[:max_n], y[:max_n]
    return x, y


# ═══════════════════════════════════════════════════════════════════════════
# FGSM FROM SCRATCH
# ═══════════════════════════════════════════════════════════════════════════

def fgsm_scratch(model, x_np, y_np, eps):
    """FGSM implemented from scratch: adv = x + ε·sign(∇_x L)"""
    model.eval()
    x = torch.from_numpy(x_np).float().to(DEVICE).requires_grad_(True)
    y = torch.from_numpy(y_np).long().to(DEVICE)
    loss = nn.CrossEntropyLoss()(model(x), y)
    loss.backward()
    adv = x.detach() + eps * x.grad.sign()
    for c in range(3):
        lo = (0 - CIFAR_MEAN[c]) / CIFAR_STD[c]
        hi = (1 - CIFAR_MEAN[c]) / CIFAR_STD[c]
        adv[:, c] = adv[:, c].clamp(lo, hi)
    return adv.detach().cpu().numpy()


def fgsm_scratch_batched(model, x, y, eps):
    parts = []
    for i in range(0, len(x), BATCH_SIZE):
        parts.append(fgsm_scratch(model, x[i:i+BATCH_SIZE],
                                  y[i:i+BATCH_SIZE], eps))
    return np.concatenate(parts)


# ═══════════════════════════════════════════════════════════════════════════
# PART (i) — FGSM COMPARISON
# ═══════════════════════════════════════════════════════════════════════════

def part_i(wandb_run):
    print("\n" + "=" * 70)
    print("PART (i): ResNet-18 + FGSM (Scratch vs ART)")
    print("=" * 70)

    train_ld, test_ld = get_cifar10_loaders()

    # ── Train ────────────────────────────────────────────────────────────
    print("\n▸ Training ResNet-18 …")
    t0 = time.time()
    resnet18 = build_resnet("resnet18")
    train_model(resnet18, train_ld, RESNET18_EPOCHS, LR,
                desc="ResNet18", wandb_run=wandb_run)
    clean_acc = evaluate_clean(resnet18, test_ld)
    print(f"\n  ✅ Clean test acc = {clean_acc:.2f}%  "
          f"({(time.time()-t0)/60:.1f} min)")
    wandb_run.log({"r18/clean_acc": clean_acc})
    torch.save(resnet18.state_dict(), os.path.join(OUTPUT_DIR, "resnet18.pt"))

    # ── Collect test data ────────────────────────────────────────────────
    test_x, test_y = collect_numpy(test_ld, max_n=ADV_SUBSET)
    print(f"  Adversarial eval on {len(test_x)} samples")

    # ── ART wrapper (always on CPU for ART) ──────────────────────────────
    r18_cpu = build_resnet("resnet18").cpu()
    sd = resnet18.state_dict()
    if IS_GPU:
        sd = {k: v.cpu() for k, v in sd.items()}
    r18_cpu.load_state_dict(sd)
    r18_cpu.eval()

    art_clf = PyTorchClassifier(
        model=r18_cpu, loss=nn.CrossEntropyLoss(),
        optimizer=optim.SGD(r18_cpu.parameters(), lr=LR),
        input_shape=(3, 32, 32), nb_classes=NUM_CLASSES, clip_values=None,
    )

    # ── FGSM sweep ───────────────────────────────────────────────────────
    rs, ra = {}, {}
    for eps in EPS_LIST:
        print(f"\n  ▸ FGSM ε={eps:.2f}")
        adv_s = fgsm_scratch_batched(resnet18, test_x, test_y, eps)
        acc_s = evaluate_numpy(resnet18, adv_s, test_y)
        rs[eps] = acc_s; print(f"    Scratch → {acc_s:.2f}%")

        adv_a = FastGradientMethod(estimator=art_clf, eps=eps,
                                   batch_size=BATCH_SIZE).generate(x=test_x)
        acc_a = evaluate_numpy(resnet18, adv_a, test_y)
        ra[eps] = acc_a; print(f"    ART     → {acc_a:.2f}%")

        wandb_run.log({"fgsm/eps": eps, "fgsm/scratch": acc_s,
                       "fgsm/art": acc_a})
        del adv_s, adv_a; gc.collect()

    # ── Summary ──────────────────────────────────────────────────────────
    print("\n" + "─" * 62)
    print(f"{'ε':>6} {'Clean':>8} {'Scratch':>9} {'ART':>8}"
          f" {'Drop(S)':>8} {'Drop(A)':>8}")
    print("─" * 62)
    for e in EPS_LIST:
        print(f"{e:>6.2f} {clean_acc:>8.2f} {rs[e]:>9.2f} {ra[e]:>8.2f}"
              f" {clean_acc-rs[e]:>8.2f} {clean_acc-ra[e]:>8.2f}")
    print("─" * 62)

    # ── Visuals ──────────────────────────────────────────────────────────
    eps_v = 0.03
    vx, vy = test_x[:10], test_y[:10]
    asv = fgsm_scratch(resnet18, vx, vy, eps_v)
    aav = FastGradientMethod(estimator=art_clf, eps=eps_v,
                             batch_size=10).generate(x=vx)

    fig, axes = plt.subplots(3, 10, figsize=(25, 8))
    fig.suptitle(f"FGSM Visual Comparison (ε={eps_v})", fontsize=16, y=1.02)
    for r, (lbl, imgs) in enumerate(zip(
            ["Original", "FGSM Scratch", "FGSM ART"], [vx, asv, aav])):
        for c in range(10):
            img = unnorm(torch.tensor(imgs[c])).permute(1,2,0).numpy()
            axes[r,c].imshow(img); axes[r,c].axis("off")
            if c == 0:
                axes[r,c].set_ylabel(lbl, fontsize=11, rotation=0,
                                     labelpad=80, va="center")
            if r == 0:
                axes[r,c].set_title(CLASSES[vy[c]], fontsize=9)
    plt.tight_layout()
    p = os.path.join(OUTPUT_DIR, "fgsm_visual.png")
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    wandb_run.log({"fgsm/visual": wandb.Image(p)})
    print(f"\n  Saved → {p}")

    # ── Perturbation chart ───────────────────────────────────────────────
    fig2, ax = plt.subplots(figsize=(8, 5))
    ax.plot(EPS_LIST, [rs[e] for e in EPS_LIST], "o-",
            label="FGSM Scratch", lw=2, color="#e74c3c")
    ax.plot(EPS_LIST, [ra[e] for e in EPS_LIST], "s--",
            label="FGSM ART", lw=2, color="#3498db")
    ax.axhline(clean_acc, color="green", ls=":",
               label=f"Clean ({clean_acc:.1f}%)")
    ax.set_xlabel("ε"); ax.set_ylabel("Accuracy (%)")
    ax.set_title("Perturbation Strength vs Performance Drop")
    ax.legend(); ax.grid(True, alpha=.3)
    p2 = os.path.join(OUTPUT_DIR, "eps_vs_acc.png")
    fig2.savefig(p2, dpi=150, bbox_inches="tight"); plt.close(fig2)
    wandb_run.log({"fgsm/eps_vs_acc": wandb.Image(p2)})

    # ── WandB samples ────────────────────────────────────────────────────
    wb = []
    for i in range(10):
        o = unnorm(torch.tensor(vx[i])).permute(1,2,0).numpy()
        s = unnorm(torch.tensor(asv[i])).permute(1,2,0).numpy()
        a = unnorm(torch.tensor(aav[i])).permute(1,2,0).numpy()
        wb += [wandb.Image(o, caption=f"Clean — {CLASSES[vy[i]]}"),
               wandb.Image(s, caption=f"FGSM Scratch — {CLASSES[vy[i]]}"),
               wandb.Image(a, caption=f"FGSM ART — {CLASSES[vy[i]]}")]
    wandb_run.log({"fgsm/samples": wb})
    print("  ✅ Logged 10 FGSM triplets to WandB")

    return resnet18, art_clf, test_x, test_y, test_ld, clean_acc


# ═══════════════════════════════════════════════════════════════════════════
# PART (ii) — ADVERSARIAL DETECTION (PGD & BIM)
# ═══════════════════════════════════════════════════════════════════════════

def gen_adv(art_clf, x, cls, name, eps=0.03, **kw):
    print(f"\n  ▸ Generating {name} (ε={eps}) …")
    t0 = time.time()
    adv = cls(estimator=art_clf, eps=eps, batch_size=BATCH_SIZE, **kw).generate(x=x)
    print(f"    Done in {time.time()-t0:.1f}s")
    return adv


def train_detector(mx, my, epochs, desc="Det", wandb_run=None):
    n = len(mx); perm = np.random.permutation(n)
    mx, my = mx[perm], my[perm]
    nt = int(0.8 * n)

    trn = TensorDataset(torch.from_numpy(mx[:nt]).float(),
                        torch.from_numpy(my[:nt]).long())
    val = TensorDataset(torch.from_numpy(mx[nt:]).float(),
                        torch.from_numpy(my[nt:]).long())
    tl = DataLoader(trn, BATCH_SIZE, shuffle=True, num_workers=DL_WORKERS,
                    persistent_workers=True, pin_memory=IS_GPU)
    vl = DataLoader(val, BATCH_SIZE, num_workers=DL_WORKERS,
                    persistent_workers=True)

    det = build_resnet("resnet34", 2)
    crit = nn.CrossEntropyLoss()
    opt = optim.Adam(det.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best, fp, fl = 0.0, [], []
    for ep in range(epochs):
        det.train(); tc, tt = 0, 0
        for x, y in tqdm(tl, desc=f"{desc} {ep+1}/{epochs}", leave=False):
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            o = det(x); crit(o, y).backward(); opt.step()
            tc += (o.argmax(1)==y).sum().item(); tt += x.size(0)
        sch.step()

        det.eval(); vc, vt = 0, 0; ap, al = [], []
        with torch.no_grad():
            for x, y in vl:
                x, y = x.to(DEVICE), y.to(DEVICE)
                o = det(x)
                vc += (o.argmax(1)==y).sum().item(); vt += x.size(0)
                ap.extend(o.argmax(1).cpu().numpy())
                al.extend(y.cpu().numpy())
        va = 100*vc/vt; best = max(best, va); fp, fl = ap, al
        print(f"  [{desc}] Ep {ep+1}/{epochs}  "
              f"TrAcc={100*tc/tt:.1f}%  ValAcc={va:.1f}%")
        if wandb_run:
            wandb_run.log({f"{desc}/val_acc": va, f"{desc}/ep": ep+1})

    print(f"\n  {desc} Best: {best:.2f}%")
    print(classification_report(fl, fp, target_names=["Clean","Adversarial"]))
    return det, best, va


def part_ii(art_clf, test_x, test_y, wandb_run):
    print("\n" + "=" * 70)
    print("PART (ii): Adversarial Detection — PGD & BIM")
    print("=" * 70)

    res = {}; n = len(test_x)

    # (a) PGD
    pgd = gen_adv(art_clf, test_x, ProjectedGradientDescent, "PGD",
                  eps=0.03, eps_step=0.007, max_iter=10)
    mx = np.concatenate([test_x, pgd])
    my = np.concatenate([np.zeros(n, dtype=np.int64),
                         np.ones(n, dtype=np.int64)])
    _, pb, pf = train_detector(mx, my, RESNET34_EPOCHS, "PGD-Det", wandb_run)
    res["PGD"] = {"best": pb, "final": pf}
    wandb_run.log({"det/pgd_best": pb})
    del mx, my; gc.collect()

    # (b) BIM
    bim = gen_adv(art_clf, test_x, BasicIterativeMethod, "BIM",
                  eps=0.03, eps_step=0.007, max_iter=10)
    mx = np.concatenate([test_x, bim])
    my = np.concatenate([np.zeros(n, dtype=np.int64),
                         np.ones(n, dtype=np.int64)])
    _, bb, bf = train_detector(mx, my, RESNET34_EPOCHS, "BIM-Det", wandb_run)
    res["BIM"] = {"best": bb, "final": bf}
    wandb_run.log({"det/bim_best": bb})
    del mx, my; gc.collect()

    # Comparison
    print("\n" + "─" * 40)
    print(f"{'Attack':>8} {'Best':>8} {'Final':>8}")
    print("─" * 40)
    for a in ["PGD","BIM"]:
        print(f"{a:>8} {res[a]['best']:>7.2f}% {res[a]['final']:>7.2f}%")
    print("─" * 40)

    # WandB samples
    for name, adv in [("PGD", pgd), ("BIM", bim)]:
        wb = []
        for i in range(10):
            o = unnorm(torch.tensor(test_x[i])).permute(1,2,0).numpy()
            a = unnorm(torch.tensor(adv[i])).permute(1,2,0).numpy()
            wb += [wandb.Image(o, caption=f"Clean — {CLASSES[test_y[i]]}"),
                   wandb.Image(a, caption=f"{name} — {CLASSES[test_y[i]]}")]
        wandb_run.log({f"det/{name.lower()}_samples": wb})
    print("  ✅ Logged PGD + BIM samples")

    # Visual
    fig, axes = plt.subplots(3, 10, figsize=(25, 8))
    fig.suptitle("Clean vs PGD vs BIM (ε=0.03)", fontsize=16, y=1.02)
    for c in range(10):
        for r, (d, l) in enumerate(zip(
                [test_x[:10], pgd[:10], bim[:10]],
                ["Original","PGD","BIM"])):
            img = unnorm(torch.tensor(d[c])).permute(1,2,0).numpy()
            axes[r,c].imshow(img); axes[r,c].axis("off")
            if c==0: axes[r,c].set_ylabel(l, fontsize=11, rotation=0,
                                          labelpad=60, va="center")
            if r==0: axes[r,c].set_title(CLASSES[test_y[c]], fontsize=9)
    p = os.path.join(OUTPUT_DIR, "detection_visual.png")
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    wandb_run.log({"det/visual": wandb.Image(p)})
    print(f"  Saved → {p}")
    return res


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    wk = os.getenv("WANDB_API_KEY", "")
    if wk: wandb.login(key=wk)

    run = wandb.init(
        project="Q2-Adversarial-ART",
        name=f"q2-{time.strftime('%Y%m%d-%H%M%S')}",
        config={"bs": BATCH_SIZE, "r18_ep": RESNET18_EPOCHS,
                "r34_ep": RESNET34_EPOCHS, "lr": LR,
                "dataset": "CIFAR-10 (50%)", "device": str(DEVICE),
                "adv_subset": ADV_SUBSET or "full"}
    )

    t0 = time.time()
    r18, art, tx, ty, tl, ca = part_i(run)
    det = part_ii(art, tx, ty, run)
    mins = (time.time()-t0)/60
    print(f"\n{'='*70}\n✅ ALL DONE — {mins:.1f} min\n{'='*70}")
    run.log({"total_min": mins}); run.finish()

if __name__ == "__main__":
    main()
