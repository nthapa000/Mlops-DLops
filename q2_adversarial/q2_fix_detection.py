#!/usr/bin/env python3
"""
Q2 Part (ii) — Fixed adversarial detection.
Key fix: Use raw pixel images (0-1 range, unnormalized) as input to detector 
so that the ResNet-34 can see the actual perturbation patterns.
Generate adversarial samples in normalized space, then unnormalize both clean
and adversarial before feeding to detector.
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

from art.estimators.classification import PyTorchClassifier
from art.attacks.evasion import (FastGradientMethod,
                                 ProjectedGradientDescent,
                                 BasicIterativeMethod)

load_dotenv()
import wandb

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

DEVICE = torch.device("cpu")
NCPUs = os.cpu_count() or 8
torch.set_num_threads(NCPUs)
torch.set_num_interop_threads(max(1, NCPUs // 4))
os.environ["OMP_NUM_THREADS"] = str(NCPUs)
os.environ["MKL_NUM_THREADS"] = str(NCPUs)

BATCH_SIZE     = 128
DET_EPOCHS     = 10
DET_EPS        = 0.3        # Large enough to be detectable
DET_EPS_STEP   = 0.05
DET_MAX_ITER   = 10
LR             = 0.1
NUM_CLASSES    = 10
CIFAR_MEAN     = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
CIFAR_STD      = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)
DL_WORKERS     = 2
CLASSES        = ("plane","car","bird","cat","deer",
                  "dog","frog","horse","ship","truck")
OUTPUT_DIR     = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def build_resnet(arch="resnet18", nc=10):
    fn = models.resnet18 if arch == "resnet18" else models.resnet34
    m = fn(weights=None, num_classes=nc)
    m.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    return m


def unnorm_np(x):
    """Unnormalize numpy (N,3,32,32) from normalized to [0,1] pixel space."""
    m = CIFAR_MEAN.reshape(1,3,1,1)
    s = CIFAR_STD.reshape(1,3,1,1)
    return np.clip(x * s + m, 0, 1)


def unnorm_t(t):
    m = torch.tensor(CIFAR_MEAN).view(3,1,1)
    s = torch.tensor(CIFAR_STD).view(3,1,1)
    return (t*s + m).clamp(0,1)


def get_test_data(subset_frac=0.5):
    """Get test data in normalized space."""
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN.tolist(), CIFAR_STD.tolist()),
    ])
    full = torchvision.datasets.CIFAR10(root="./data", train=False,
                                        download=True, transform=tf)
    n = int(len(full) * subset_frac)
    ds = Subset(full, random.sample(range(len(full)), n))
    ld = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                    num_workers=DL_WORKERS, persistent_workers=True)
    xs, ys = [], []
    for imgs, labs in ld:
        xs.append(imgs.numpy()); ys.append(labs.numpy())
    return np.concatenate(xs), np.concatenate(ys)


def train_detector(clean_pixel, adv_pixel, epochs, desc="Det", wandb_run=None):
    """
    Train ResNet-34 binary detector.
    Inputs are in [0,1] pixel space (unnormalized).
    0 = clean, 1 = adversarial.
    """
    n = len(clean_pixel)
    mx = np.concatenate([clean_pixel, adv_pixel]).astype(np.float32)
    my = np.concatenate([np.zeros(n, dtype=np.int64),
                         np.ones(n, dtype=np.int64)])
    
    # Shuffle
    perm = np.random.permutation(len(mx))
    mx, my = mx[perm], my[perm]
    nt = int(0.8 * len(mx))

    trn = TensorDataset(torch.from_numpy(mx[:nt]),
                        torch.from_numpy(my[:nt]))
    val = TensorDataset(torch.from_numpy(mx[nt:]),
                        torch.from_numpy(my[nt:]))
    tl = DataLoader(trn, BATCH_SIZE, shuffle=True, num_workers=DL_WORKERS,
                    persistent_workers=True)
    vl = DataLoader(val, BATCH_SIZE, num_workers=DL_WORKERS,
                    persistent_workers=True)

    det = build_resnet("resnet34", 2).to(DEVICE)
    crit = nn.CrossEntropyLoss()
    opt = optim.SGD(det.parameters(), lr=0.01, momentum=0.9,
                    weight_decay=1e-4, nesterov=True)
    sch = optim.lr_scheduler.OneCycleLR(opt, max_lr=0.01, epochs=epochs,
                                        steps_per_epoch=len(tl), pct_start=0.3)

    best, fp, fl = 0.0, [], []
    for ep in range(epochs):
        det.train(); tc, tt, tloss = 0, 0, 0.0
        for x, y in tqdm(tl, desc=f"{desc} {ep+1}/{epochs}", leave=False):
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            o = det(x)
            loss = crit(o, y)
            loss.backward()
            opt.step()
            sch.step()
            tc += (o.argmax(1)==y).sum().item()
            tt += x.size(0)
            tloss += loss.item() * x.size(0)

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
              f"TrLoss={tloss/tt:.4f}  TrAcc={100*tc/tt:.1f}%  ValAcc={va:.1f}%")
        if wandb_run:
            wandb_run.log({f"{desc}/val_acc": va, f"{desc}/ep": ep+1,
                           f"{desc}/train_loss": tloss/tt})

    print(f"\n  {desc} Best: {best:.2f}%")
    print(classification_report(fl, fp, target_names=["Clean","Adversarial"]))
    return det, best, va


def main():
    wk = os.getenv("WANDB_API_KEY","")
    if wk: wandb.login(key=wk)

    run = wandb.init(
        project="Q2-Adversarial-ART",
        name=f"q2-det-v2-{time.strftime('%Y%m%d-%H%M%S')}",
        config={"det_eps": DET_EPS, "det_epochs": DET_EPOCHS,
                "approach": "unnormalized pixel space detection"}
    )

    t0 = time.time()

    # ── Load ResNet-18 ───────────────────────────────────────────────────
    print("▸ Loading saved ResNet-18 …")
    r18 = build_resnet("resnet18").cpu()
    r18.load_state_dict(torch.load(os.path.join(OUTPUT_DIR,"resnet18.pt"),
                                    map_location="cpu", weights_only=True))
    r18.eval()
    print("  ✅ Loaded")

    art_clf = PyTorchClassifier(
        model=r18, loss=nn.CrossEntropyLoss(),
        optimizer=optim.SGD(r18.parameters(), lr=0.01),
        input_shape=(3,32,32), nb_classes=NUM_CLASSES, clip_values=None,
    )

    # ── Test data (normalized) ───────────────────────────────────────────
    test_x_norm, test_y = get_test_data()
    n = len(test_x_norm)
    print(f"  Test set: {n} images")

    # Clean images in pixel space [0,1]
    clean_pixel = unnorm_np(test_x_norm)

    results = {}

    # ── (a) PGD ──────────────────────────────────────────────────────────
    print(f"\n▸ Generating PGD (ε={DET_EPS}) …")
    t1 = time.time()
    pgd_norm = ProjectedGradientDescent(
        estimator=art_clf, eps=DET_EPS, eps_step=DET_EPS_STEP,
        max_iter=DET_MAX_ITER, batch_size=BATCH_SIZE
    ).generate(x=test_x_norm)
    print(f"  Done in {time.time()-t1:.1f}s")

    # Convert to pixel space
    pgd_pixel = unnorm_np(pgd_norm)

    print(f"  Perturbation stats (pixel space):")
    diff = np.abs(pgd_pixel - clean_pixel)
    print(f"    Mean: {diff.mean():.4f}, Max: {diff.max():.4f}, "
          f"L2: {np.sqrt((diff**2).sum(axis=(1,2,3)).mean()):.4f}")

    _, pb, pf = train_detector(clean_pixel, pgd_pixel, DET_EPOCHS,
                               "PGD-Det", run)
    results["PGD"] = {"best": pb, "final": pf}
    run.log({"det/pgd_best": pb, "det/pgd_final": pf})

    # ── (b) BIM ──────────────────────────────────────────────────────────
    print(f"\n▸ Generating BIM (ε={DET_EPS}) …")
    t1 = time.time()
    bim_norm = BasicIterativeMethod(
        estimator=art_clf, eps=DET_EPS, eps_step=DET_EPS_STEP,
        max_iter=DET_MAX_ITER, batch_size=BATCH_SIZE
    ).generate(x=test_x_norm)
    print(f"  Done in {time.time()-t1:.1f}s")

    bim_pixel = unnorm_np(bim_norm)

    diff = np.abs(bim_pixel - clean_pixel)
    print(f"  Perturbation stats (pixel space):")
    print(f"    Mean: {diff.mean():.4f}, Max: {diff.max():.4f}")

    _, bb, bf = train_detector(clean_pixel, bim_pixel, DET_EPOCHS,
                               "BIM-Det", run)
    results["BIM"] = {"best": bb, "final": bf}
    run.log({"det/bim_best": bb, "det/bim_final": bf})

    # ── Comparison ───────────────────────────────────────────────────────
    print("\n" + "─"*40)
    print(f"{'Attack':>8} {'Best':>8} {'Final':>8}")
    print("─"*40)
    for a in ["PGD","BIM"]:
        print(f"{a:>8} {results[a]['best']:>7.2f}% {results[a]['final']:>7.2f}%")
    print("─"*40)

    # ── WandB ────────────────────────────────────────────────────────────
    for name, adv_px in [("PGD", pgd_pixel), ("BIM", bim_pixel)]:
        wb = []
        for i in range(10):
            o = clean_pixel[i].transpose(1,2,0)
            a = adv_px[i].transpose(1,2,0)
            wb += [wandb.Image(o, caption=f"Clean — {CLASSES[test_y[i]]}"),
                   wandb.Image(a, caption=f"{name} — {CLASSES[test_y[i]]}")]
        run.log({f"det/{name.lower()}_samples": wb})
    print("  ✅ Logged samples")

    # Visual
    fig, axes = plt.subplots(3, 10, figsize=(25, 8))
    fig.suptitle(f"Clean vs PGD vs BIM (ε={DET_EPS})", fontsize=16, y=1.02)
    for c in range(10):
        for r, (d, l) in enumerate(zip(
                [clean_pixel[:10], pgd_pixel[:10], bim_pixel[:10]],
                ["Original","PGD","BIM"])):
            axes[r,c].imshow(d[c].transpose(1,2,0))
            axes[r,c].axis("off")
            if c==0: axes[r,c].set_ylabel(l, fontsize=11, rotation=0,
                                          labelpad=60, va="center")
            if r==0: axes[r,c].set_title(CLASSES[test_y[c]], fontsize=9)
    p = os.path.join(OUTPUT_DIR, "detection_visual_v2.png")
    fig.savefig(p, dpi=150, bbox_inches="tight"); plt.close(fig)
    run.log({"det/visual": wandb.Image(p)})

    mins = (time.time()-t0)/60
    print(f"\n{'='*70}\n✅ DONE — {mins:.1f} min\n{'='*70}")
    run.log({"total_min": mins}); run.finish()

if __name__ == "__main__":
    main()
