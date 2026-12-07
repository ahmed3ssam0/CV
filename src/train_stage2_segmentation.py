import json
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from config import (
    CHECKPOINTS_DIR,
    PLOTS_DIR,
    RESULTS_DIR,
    ROOT_DIR,
    SEED,
    SEG_CLASSES,
    SEG_COLORS,
    SPLITS_DIR,
)


class MultiClassSegDataset(Dataset):
    def __init__(self, records, img_size=256, augment=False):
        self.records = records
        self.img_size = img_size
        self.augment = augment
        self.norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        img = Image.open(ROOT_DIR / r["image"]).convert("RGB")
        mask = Image.open(ROOT_DIR / r["mask"]).convert("L")

        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)

        if self.augment and np.random.rand() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        img_t = transforms.ToTensor()(img)
        img_t = self.norm(img_t)

        mask_np = np.array(mask, dtype=np.int64)
        # Foreground (>127) gets class 1 (bird), 2 (cat), or 3 (dog)
        fg_class = r["parent_idx"] + 1
        target = np.where(mask_np > 127, fg_class, 0).astype(np.int64)
        return img_t, torch.from_numpy(target), r["image"]


def build_seg_model(num_classes=4):
    model = models.segmentation.deeplabv3_mobilenet_v3_large(
        weights=models.segmentation.DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT
    )
    model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)
    if model.aux_classifier is not None:
        model.aux_classifier[4] = nn.Conv2d(10, num_classes, kernel_size=1)
    return model


def dice_loss(logits, targets, num_classes=4, eps=1e-6):
    probs = F.softmax(logits, dim=1)
    targets_1h = F.one_hot(targets, num_classes).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = (probs * targets_1h).sum(dims)
    union = (probs + targets_1h).sum(dims)
    dice = (2.0 * inter + eps) / (union + eps)
    return 1.0 - dice.mean()


def colorize_mask(mask_np):
    h, w = mask_np.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_idx, color in SEG_COLORS.items():
        rgb[mask_np == cls_idx] = color
    return rgb


def save_seg_visualizations(samples, out_path):
    # samples: list of (img_path, gt_mask, pred_mask)
    fig, axes = plt.subplots(len(samples), 4, figsize=(14, 3.2 * len(samples)))
    if len(samples) == 1:
        axes = [axes]
    col_titles = ["Original Image", "Ground Truth Mask", "Predicted Mask", "Segmented Foreground"]
    for j, t in enumerate(col_titles):
        axes[0][j].set_title(t, fontsize=11)

    for i, (img_path, gt_m, pr_m) in enumerate(samples):
        im = Image.open(ROOT_DIR / img_path).convert("RGB").resize((256, 256))
        im_np = np.array(im)
        fg_only = im_np.copy()
        fg_only[pr_m == 0] = 0

        axes[i][0].imshow(im_np)
        axes[i][1].imshow(colorize_mask(gt_m))
        axes[i][2].imshow(colorize_mask(pr_m))
        axes[i][3].imshow(fg_only)
        for j in range(4):
            axes[i][j].axis("off")

    plt.suptitle("Stage 2: Multi-Class Segmentation Validation Samples", fontsize=14)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def compute_iou(conf_mat):
    tp = np.diag(conf_mat)
    fp = conf_mat.sum(axis=0) - tp
    fn = conf_mat.sum(axis=1) - tp
    denom = tp + fp + fn
    iou = np.where(denom > 0, tp / np.maximum(denom, 1), 0.0)
    return iou


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Stage 2 Multi-Class Segmentation | Device: {device}")

    records = json.loads((SPLITS_DIR / "records.json").read_text())
    train_recs = [r for r in records if r["split"] == "train"]
    val_recs = [r for r in records if r["split"] == "val"]

    train_loader = DataLoader(
        MultiClassSegDataset(train_recs, img_size=256, augment=True),
        batch_size=32,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        MultiClassSegDataset(val_recs, img_size=256, augment=False),
        batch_size=32,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )

    model = build_seg_model(num_classes=4).to(device)
    ce_loss = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    epochs = 5
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_miou = 0.0
    history = []
    t_train_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for imgs, masks, _ in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                out = model(imgs)["out"]
                loss = 0.5 * ce_loss(out, masks) + 0.5 * dice_loss(out, masks, 4)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_loss += loss.item() * imgs.size(0)
        scheduler.step()

        model.eval()
        conf_mat = np.zeros((4, 4), dtype=np.int64)
        val_loss = 0.0
        vis_samples = {}
        t_val_start = time.time()
        with torch.no_grad():
            for imgs, masks, paths in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    out = model(imgs)["out"]
                    loss = 0.5 * ce_loss(out, masks) + 0.5 * dice_loss(out, masks, 4)
                val_loss += loss.item() * imgs.size(0)
                preds = out.argmax(1).cpu().numpy()
                gts = masks.cpu().numpy()
                for p, g, path in zip(preds, gts, paths):
                    flat = g.ravel() * 4 + p.ravel()
                    conf_mat += np.bincount(flat, minlength=16).reshape(4, 4)
                    # Save 2 samples per foreground class (1=bird, 2=cat, 3=dog)
                    fg_cls = int(g.max())
                    if fg_cls in (1, 2, 3) and len(vis_samples.get(fg_cls, [])) < 2:
                        vis_samples.setdefault(fg_cls, []).append((path, g, p))
        val_time = time.time() - t_val_start

        ious = compute_iou(conf_mat)
        miou = float(ious.mean())
        pixel_acc = float(np.diag(conf_mat).sum() / conf_mat.sum())
        tr_loss_avg = tr_loss / (len(train_loader) * 32)
        val_loss_avg = val_loss / len(val_recs)
        print(
            f"Epoch {epoch}/{epochs} | Train Loss: {tr_loss_avg:.4f} | Val Loss: {val_loss_avg:.4f} "
            f"| PixAcc: {pixel_acc:.4f} | mIoU: {miou:.4f} "
            f"(bg={ious[0]:.3f}, bird={ious[1]:.3f}, cat={ious[2]:.3f}, dog={ious[3]:.3f}) [{val_time:.1f}s]"
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss_avg,
                "val_loss": val_loss_avg,
                "pixel_acc": pixel_acc,
                "miou": miou,
                "class_iou": {SEG_CLASSES[i]: float(ious[i]) for i in range(4)},
            }
        )

        if miou >= best_miou:
            best_miou = miou
            best_ious = ious
            best_pix_acc = pixel_acc
            best_vis = [s for k in (1, 2, 3) for s in vis_samples.get(k, [])]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "classes": SEG_CLASSES,
                    "img_size": 256,
                    "miou": miou,
                },
                CHECKPOINTS_DIR / "stage2_segmentation.pt",
            )

    train_time = time.time() - t_train_start
    save_seg_visualizations(best_vis, PLOTS_DIR / "stage2_seg_samples.png")

    metrics = {
        "model": "DeepLabV3-MobileNetV3-Large",
        "img_size": 256,
        "train_samples": len(train_recs),
        "val_samples": len(val_recs),
        "best_miou": best_miou,
        "best_pixel_acc": best_pix_acc,
        "best_class_iou": {SEG_CLASSES[i]: float(best_ious[i]) for i in range(4)},
        "train_time_sec": round(train_time, 2),
        "val_time_sec": round(val_time, 2),
        "history": history,
    }
    (RESULTS_DIR / "stage2_seg_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"Stage 2 Segmentation complete! Best mIoU: {best_miou:.4f} | Train Time: {train_time:.1f}s")


if __name__ == "__main__":
    main()
