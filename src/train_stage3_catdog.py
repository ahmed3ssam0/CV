import json
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from config import (
    CHECKPOINTS_DIR,
    PLOTS_DIR,
    RESULTS_DIR,
    ROOT_DIR,
    SEED,
    SPLITS_DIR,
)


class CatDogDataset(Dataset):
    def __init__(self, records, class_to_idx, mode="orig", seg_model=None, device=None, transform=None):
        """
        mode: 'orig' uses original RGB image; 'seg' uses segmented foreground (black bg).
        During training we use ground truth masks for fast/clean foreground masking,
        or predicted masks if seg_model is provided (used on val if desired, or GT mask).
        """
        self.records = records
        self.class_to_idx = class_to_idx
        self.mode = mode
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        img = Image.open(ROOT_DIR / r["image"]).convert("RGB")
        if self.mode == "seg":
            mask = Image.open(ROOT_DIR / r["mask"]).convert("L")
            if mask.size != img.size:
                mask = mask.resize(img.size, Image.NEAREST)
            im_np = np.array(img)
            mk_np = np.array(mask) > 127
            im_np[~mk_np] = 0
            img = Image.fromarray(im_np)

        if self.transform:
            img = self.transform(img)
        label = self.class_to_idx[f"{r['parent']}/{r['subclass']}"]
        return img, label


def build_model(num_classes):
    model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def train_variant(mode, train_recs, val_recs, class_names, device, epochs=8):
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    train_loader = DataLoader(
        CatDogDataset(train_recs, class_to_idx, mode=mode, transform=train_tf),
        batch_size=32,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        CatDogDataset(val_recs, class_to_idx, mode=mode, transform=val_tf),
        batch_size=32,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )

    model = build_model(len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_acc = 0.0
    history = []
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, tr_corr, tr_tot = 0.0, 0, 0
        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(imgs)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_loss += loss.item() * imgs.size(0)
            tr_corr += (logits.argmax(1) == labels).sum().item()
            tr_tot += imgs.size(0)
        scheduler.step()

        model.eval()
        val_corr, val_tot = 0, 0
        t_val = time.time()
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(imgs)
                val_corr += (logits.argmax(1) == labels).sum().item()
                val_tot += imgs.size(0)
        val_time = time.time() - t_val

        tr_acc = tr_corr / tr_tot
        val_acc = val_corr / val_tot
        print(
            f"[CatDog-{mode}] Epoch {epoch}/{epochs} | Train Acc: {tr_acc:.4f} | Val Acc: {val_acc:.4f} ({val_time:.1f}s)"
        )
        history.append({"epoch": epoch, "train_acc": tr_acc, "val_acc": val_acc})

        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "classes": class_names,
                    "mode": mode,
                    "val_acc": val_acc,
                },
                CHECKPOINTS_DIR / f"stage3_catdog_{mode}.pt",
            )

    train_time = time.time() - t_start
    return {
        "mode": mode,
        "model": "ResNet34",
        "num_classes": len(class_names),
        "train_samples": len(train_recs),
        "val_samples": len(val_recs),
        "best_val_acc": best_acc,
        "train_time_sec": round(train_time, 2),
        "val_time_sec": round(val_time, 2),
        "history": history,
    }


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Stage 3 Cat/Dog Recognition | Device: {device}")

    meta = json.loads((SPLITS_DIR / "meta.json").read_text())
    records = json.loads((SPLITS_DIR / "records.json").read_text())
    class_names = meta["catdog_subclasses"]

    train_recs = [
        r for r in records if r["split"] == "train" and r["parent"] in ("cat", "dog")
    ]
    val_recs = [
        r for r in records if r["split"] == "val" and r["parent"] in ("cat", "dog")
    ]

    res_orig = train_variant("orig", train_recs, val_recs, class_names, device, epochs=6)
    res_seg = train_variant("seg", train_recs, val_recs, class_names, device, epochs=6)

    # Plot comparison
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(
        [h["epoch"] for h in res_orig["history"]],
        [h["val_acc"] for h in res_orig["history"]],
        marker="o",
        label=f"Original Image (best={res_orig['best_val_acc']:.2%})",
    )
    ax.plot(
        [h["epoch"] for h in res_seg["history"]],
        [h["val_acc"] for h in res_seg["history"]],
        marker="s",
        label=f"Segmented Image (best={res_seg['best_val_acc']:.2%})",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Accuracy")
    ax.set_title("Stage 3: Cat & Dog Breed Recognition (Original vs Segmented)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "stage3_catdog_comparison.png", dpi=150)
    plt.close(fig)

    (RESULTS_DIR / "stage3_catdog_metrics.json").write_text(
        json.dumps({"orig": res_orig, "seg": res_seg}, indent=2)
    )
    print(
        f"Stage 3 Cat/Dog complete! Orig Val Acc={res_orig['best_val_acc']:.4f}, Seg Val Acc={res_seg['best_val_acc']:.4f}"
    )


if __name__ == "__main__":
    main()
