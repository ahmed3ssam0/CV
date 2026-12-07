import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from config import (
    CHECKPOINTS_DIR,
    PARENT_CLASSES,
    PLOTS_DIR,
    RESULTS_DIR,
    ROOT_DIR,
    SEED,
    SPLITS_DIR,
)


class ParentDataset(Dataset):
    def __init__(self, records, transform=None):
        self.records = records
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        img = Image.open(ROOT_DIR / r["image"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, r["parent_idx"], r["image"]


def build_model(num_classes=3):
    model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def save_val_visualizations(samples, cm, out_samples_path, out_cm_path):
    # Sample predictions grid
    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    for ax, (img_path, true_lbl, pred_lbl, conf) in zip(axes.flat, samples):
        im = Image.open(ROOT_DIR / img_path).convert("RGB")
        ax.imshow(im)
        color = "green" if true_lbl == pred_lbl else "red"
        ax.set_title(
            f"True: {true_lbl}\nPred: {pred_lbl} ({conf:.1%})",
            color=color,
            fontsize=10,
        )
        ax.axis("off")
    plt.suptitle("Stage 1: Parent Classification Validation Samples", fontsize=14)
    plt.tight_layout()
    plt.savefig(out_samples_path, dpi=150)
    plt.close(fig)

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(PARENT_CLASSES)))
    ax.set_yticks(range(len(PARENT_CLASSES)))
    ax.set_xticklabels(PARENT_CLASSES)
    ax.set_yticklabels(PARENT_CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Stage 1: Validation Confusion Matrix")
    for i in range(len(PARENT_CLASSES)):
        for j in range(len(PARENT_CLASSES)):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(out_cm_path, dpi=150)
    plt.close(fig)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Stage 1 Classifier | Device: {device}")

    records = json.loads((SPLITS_DIR / "records.json").read_text())
    train_recs = [r for r in records if r["split"] == "train"]
    val_recs = [r for r in records if r["split"] == "val"]

    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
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
        ParentDataset(train_recs, train_tf),
        batch_size=64,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    val_loader = DataLoader(
        ParentDataset(val_recs, val_tf),
        batch_size=64,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    # Class weights for imbalanced parent classes
    counts = np.bincount([r["parent_idx"] for r in train_recs], minlength=3)
    weights = torch.tensor(
        counts.sum() / (3.0 * counts), dtype=torch.float32, device=device
    )

    model = build_model(len(PARENT_CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    epochs = 5
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_acc = 0.0
    history = []
    t_train_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for imgs, labels, _ in train_loader:
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(
                device, non_blocking=True
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(imgs)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            tr_loss += loss.item() * imgs.size(0)
            tr_correct += (logits.argmax(1) == labels).sum().item()
            tr_total += imgs.size(0)
        scheduler.step()

        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        all_preds, all_labels, all_probs, all_paths = [], [], [], []
        t_val_start = time.time()
        with torch.no_grad():
            for imgs, labels, paths in val_loader:
                imgs, labels = imgs.to(device, non_blocking=True), labels.to(
                    device, non_blocking=True
                )
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(imgs)
                    loss = criterion(logits, labels)
                probs = torch.softmax(logits, dim=1)
                val_loss += loss.item() * imgs.size(0)
                val_correct += (logits.argmax(1) == labels).sum().item()
                val_total += imgs.size(0)
                all_preds.extend(logits.argmax(1).cpu().tolist())
                all_labels.extend(labels.cpu().tolist())
                all_probs.extend(probs.max(1).values.cpu().tolist())
                all_paths.extend(paths)
        val_time = time.time() - t_val_start

        tr_acc = tr_correct / tr_total
        val_acc = val_correct / val_total
        print(
            f"Epoch {epoch}/{epochs} | Train Loss: {tr_loss/tr_total:.4f} Acc: {tr_acc:.4f} | "
            f"Val Loss: {val_loss/val_total:.4f} Acc: {val_acc:.4f} ({val_time:.1f}s)"
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss / tr_total,
                "train_acc": tr_acc,
                "val_loss": val_loss / val_total,
                "val_acc": val_acc,
            }
        )

        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "classes": PARENT_CLASSES,
                    "val_acc": val_acc,
                },
                CHECKPOINTS_DIR / "stage1_classifier.pt",
            )
            best_preds = (all_paths, all_labels, all_preds, all_probs)

    train_time = time.time() - t_train_start

    # Save visualizations from best epoch
    paths, labels, preds, probs = best_preds
    cm = confusion_matrix(labels, preds)
    # Pick 4 samples per class for visualization
    samples = []
    for c_idx in range(3):
        c_indices = [i for i, l in enumerate(labels) if l == c_idx][:4]
        for i in c_indices:
            samples.append(
                (
                    paths[i],
                    PARENT_CLASSES[labels[i]],
                    PARENT_CLASSES[preds[i]],
                    probs[i],
                )
            )

    save_val_visualizations(
        samples,
        cm,
        PLOTS_DIR / "stage1_val_samples.png",
        PLOTS_DIR / "stage1_confusion_matrix.png",
    )

    report = classification_report(
        labels, preds, target_names=PARENT_CLASSES, output_dict=True
    )
    metrics = {
        "model": "ResNet34",
        "train_samples": len(train_recs),
        "val_samples": len(val_recs),
        "split_ratio": "80% train / 20% val",
        "best_val_acc": best_acc,
        "train_time_sec": round(train_time, 2),
        "val_time_sec": round(val_time, 2),
        "classification_report": report,
        "history": history,
    }
    (RESULTS_DIR / "stage1_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Stage 1 complete! Best Val Acc: {best_acc:.4f} | Total Train Time: {train_time:.1f}s")


if __name__ == "__main__":
    main()
