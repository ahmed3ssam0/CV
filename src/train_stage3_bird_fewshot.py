import json
import random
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
    SPLITS_DIR,
)


class BirdFewShotDataset(Dataset):
    def __init__(self, records, class_to_idx=None, mode="detected", transform=None):
        """
        mode:
          'detected' -> crops image to bounding box (with 5% margin)
          'segmented' -> keeps bird foreground pixels, sets background to black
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
        w, h = img.size

        if self.mode == "detected":
            if r.get("pred_bbox") is not None:
                x1, y1, x2, y2 = r["pred_bbox"]
            else:
                x1, y1, x2, y2 = map(
                    float, (ROOT_DIR / r["bbox"]).read_text().strip().split()[:4]
                )
            bw, bh = x2 - x1, y2 - y1
            pad_x, pad_y = bw * 0.05, bh * 0.05
            cx1 = max(0, int(x1 - pad_x))
            cy1 = max(0, int(y1 - pad_y))
            cx2 = min(w, int(x2 + pad_x))
            cy2 = min(h, int(y2 + pad_y))
            if cx2 > cx1 + 4 and cy2 > cy1 + 4:
                img = img.crop((cx1, cy1, cx2, cy2))
        elif self.mode == "segmented":
            mask = Image.open(ROOT_DIR / r["mask"]).convert("L")
            if mask.size != img.size:
                mask = mask.resize(img.size, Image.NEAREST)
            im_np = np.array(img)
            mk_np = np.array(mask) > 127
            im_np[~mk_np] = 0
            img = Image.fromarray(im_np)

        if self.transform:
            img = self.transform(img)
        label = self.class_to_idx[r["subclass"]] if self.class_to_idx else -1
        return img, label, r["subclass"]


class FewShotEmbedder(nn.Module):
    def __init__(self, emb_dim=512):
        super().__init__()
        backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.proj = nn.Sequential(
            nn.Linear(in_features, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim),
        )

    def forward(self, x):
        feat = self.backbone(x)
        emb = self.proj(feat)
        return F.normalize(emb, p=2, dim=1)


class CosineClassifierHead(nn.Module):
    def __init__(self, emb_dim, num_classes, scale=16.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_classes, emb_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale

    def forward(self, emb):
        w_norm = F.normalize(self.weight, p=2, dim=1)
        return self.scale * F.linear(emb, w_norm)


@torch.no_grad()
def extract_embeddings(model, loader, device):
    model.eval()
    embs, labels, subclasses = [], [], []
    for imgs, lbls, subs in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            e = model(imgs)
        embs.append(e.float().cpu())
        labels.extend(lbls.tolist())
        subclasses.extend(subs)
    return torch.cat(embs, dim=0), labels, subclasses


def evaluate_episodic_fewshot(embs, subclasses, n_way=5, k_shot=1, n_query=5, episodes=300, seed=42):
    rng = random.Random(seed)
    by_cls = {}
    for i, c in enumerate(subclasses):
        by_cls.setdefault(c, []).append(i)
    valid_classes = [c for c, idxs in by_cls.items() if len(idxs) >= k_shot + n_query]
    if len(valid_classes) < n_way:
        return 0.0

    accs = []
    for _ in range(episodes):
        chosen = rng.sample(valid_classes, n_way)
        protos = []
        queries = []
        q_labels = []
        for cls_i, c in enumerate(chosen):
            idxs = rng.sample(by_cls[c], k_shot + n_query)
            sup = embs[idxs[:k_shot]]
            proto = F.normalize(sup.mean(dim=0, keepdim=True), p=2, dim=1)
            protos.append(proto)
            queries.append(embs[idxs[k_shot:]])
            q_labels.extend([cls_i] * n_query)
        proto_mat = torch.cat(protos, dim=0)  # [N, D]
        q_mat = torch.cat(queries, dim=0)     # [N*Q, D]
        sims = q_mat @ proto_mat.T
        preds = sims.argmax(dim=1).tolist()
        acc = sum(p == t for p, t in zip(preds, q_labels)) / len(q_labels)
        accs.append(acc)
    return float(np.mean(accs))


def calibrate_no_match_threshold(embs, subclasses, pairs=3000, seed=42):
    rng = random.Random(seed)
    by_cls = {}
    for i, c in enumerate(subclasses):
        by_cls.setdefault(c, []).append(i)
    classes = list(by_cls.keys())

    pos_sims, neg_sims = [], []
    for _ in range(pairs):
        c1 = rng.choice(classes)
        if len(by_cls[c1]) >= 2:
            i, j = rng.sample(by_cls[c1], 2)
            pos_sims.append(float((embs[i] * embs[j]).sum()))
        c2 = rng.choice([c for c in classes if c != c1])
        i = rng.choice(by_cls[c1])
        j = rng.choice(by_cls[c2])
        neg_sims.append(float((embs[i] * embs[j]).sum()))

    pos_sims = np.array(pos_sims)
    neg_sims = np.array(neg_sims)
    best_thr, best_f1 = 0.5, 0.0
    for thr in np.linspace(0.2, 0.85, 66):
        tp = (pos_sims >= thr).sum()
        fp = (neg_sims >= thr).sum()
        fn = (pos_sims < thr).sum()
        f1 = (2 * tp) / max(2 * tp + fp + fn, 1)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr, float(best_f1), float(pos_sims.mean()), float(neg_sims.mean())


def train_fewshot_mode(mode, train_seen, val_seen, unseen_recs, seen_classes, device, epochs=12):
    class_to_idx = {c: i for i, c in enumerate(seen_classes)}
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    train_loader = DataLoader(
        BirdFewShotDataset(train_seen, class_to_idx, mode=mode, transform=train_tf),
        batch_size=48,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )
    train_eval_loader = DataLoader(
        BirdFewShotDataset(train_seen, class_to_idx, mode=mode, transform=eval_tf),
        batch_size=64,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        BirdFewShotDataset(val_seen, class_to_idx, mode=mode, transform=eval_tf),
        batch_size=64,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )
    unseen_loader = DataLoader(
        BirdFewShotDataset(unseen_recs, None, mode=mode, transform=eval_tf),
        batch_size=64,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )

    model = FewShotEmbedder(emb_dim=512).to(device)
    head = CosineClassifierHead(512, len(seen_classes), scale=16.0).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(head.parameters()), lr=3e-4, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_acc = 0.0
    history = []
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        head.train()
        tr_corr, tr_tot = 0, 0
        for imgs, labels, _ in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                emb = model(imgs)
                logits = head(emb)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_corr += (logits.argmax(1) == labels).sum().item()
            tr_tot += imgs.size(0)
        scheduler.step()

        model.eval()
        head.eval()
        val_corr, val_tot = 0, 0
        with torch.no_grad():
            for imgs, labels, _ in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    emb = model(imgs)
                    logits = head(emb)
                val_corr += (logits.argmax(1) == labels).sum().item()
                val_tot += imgs.size(0)

        tr_acc = tr_corr / tr_tot
        val_acc = val_corr / val_tot
        print(
            f"[BirdFewShot-{mode}] Epoch {epoch}/{epochs} | Train Acc: {tr_acc:.4f} | Seen-Val Acc: {val_acc:.4f}"
        )
        history.append({"epoch": epoch, "train_acc": tr_acc, "seen_val_acc": val_acc})

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "emb_dim": 512,
                    "mode": mode,
                    "seen_classes": seen_classes,
                },
                CHECKPOINTS_DIR / f"stage3_bird_fewshot_{mode}.pt",
            )

    train_time = time.time() - t_start

    # Load best checkpoint and build prototype bank + evaluate few-shot
    ckpt = torch.load(CHECKPOINTS_DIR / f"stage3_bird_fewshot_{mode}.pt", map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    t_test = time.time()
    tr_embs, tr_lbls, _ = extract_embeddings(model, train_eval_loader, device)
    val_embs, val_lbls, _ = extract_embeddings(model, val_loader, device)

    # Build prototype bank for all seen classes
    prototypes = []
    for c_i in range(len(seen_classes)):
        cls_embs = tr_embs[[i for i, l in enumerate(tr_lbls) if l == c_i]]
        proto = F.normalize(cls_embs.mean(dim=0, keepdim=True), p=2, dim=1)
        prototypes.append(proto)
    proto_bank = torch.cat(prototypes, dim=0)  # [180, 512]
    proto_preds = (val_embs @ proto_bank.T).argmax(dim=1).tolist()
    proto_val_acc = sum(p == t for p, t in zip(proto_preds, val_lbls)) / len(val_lbls)

    torch.save(
        {"prototypes": proto_bank, "classes": seen_classes},
        CHECKPOINTS_DIR / f"stage3_bird_prototypes_{mode}.pt",
    )

    # Unseen N-way K-shot evaluation
    un_embs, _, un_subs = extract_embeddings(model, unseen_loader, device)
    acc_5w1s = evaluate_episodic_fewshot(un_embs, un_subs, n_way=5, k_shot=1, n_query=5, episodes=300)
    acc_5w5s = evaluate_episodic_fewshot(un_embs, un_subs, n_way=5, k_shot=5, n_query=5, episodes=300)
    thr, thr_f1, pos_mean, neg_mean = calibrate_no_match_threshold(un_embs, un_subs)
    test_time = time.time() - t_test

    print(
        f"[BirdFewShot-{mode}] Seen Proto Val Acc={proto_val_acc:.4f} | "
        f"Unseen 5-way 1-shot={acc_5w1s:.4f} | 5-way 5-shot={acc_5w5s:.4f} | "
        f"No-Match Thr={thr:.2f} (F1={thr_f1:.3f}, pos={pos_mean:.3f}, neg={neg_mean:.3f})"
    )

    return {
        "mode": mode,
        "backbone": "ResNet50-CosineMetric",
        "seen_classes": len(seen_classes),
        "unseen_classes": len(set(un_subs)),
        "best_seen_val_acc": best_val_acc,
        "proto_seen_val_acc": proto_val_acc,
        "unseen_5way_1shot_acc": acc_5w1s,
        "unseen_5way_5shot_acc": acc_5w5s,
        "recommended_no_match_threshold": thr,
        "threshold_f1": thr_f1,
        "pos_sim_mean": pos_mean,
        "neg_sim_mean": neg_mean,
        "train_time_sec": round(train_time, 2),
        "test_time_sec": round(test_time, 2),
        "history": history,
    }


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Stage 3 Bird Few-Shot Recognition | Device: {device}")

    meta = json.loads((SPLITS_DIR / "meta.json").read_text())
    records = json.loads((SPLITS_DIR / "records.json").read_text())
    seen_classes = meta["seen_bird_subclasses"]

    bird_recs = [r for r in records if r["parent"] == "bird"]
    train_seen = [r for r in bird_recs if not r["unseen_bird"] and r["split"] == "train"]
    val_seen = [r for r in bird_recs if not r["unseen_bird"] and r["split"] == "val"]
    unseen_recs = [r for r in bird_recs if r["unseen_bird"]]

    res_det = train_fewshot_mode(
        "detected", train_seen, val_seen, unseen_recs, seen_classes, device, epochs=8
    )
    res_seg = train_fewshot_mode(
        "segmented", train_seen, val_seen, unseen_recs, seen_classes, device, epochs=8
    )

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(
        [h["epoch"] for h in res_det["history"]],
        [h["seen_val_acc"] for h in res_det["history"]],
        marker="o",
        label=f"Detected Crop (5w5s unseen={res_det['unseen_5way_5shot_acc']:.2%})",
    )
    ax.plot(
        [h["epoch"] for h in res_seg["history"]],
        [h["seen_val_acc"] for h in res_seg["history"]],
        marker="s",
        label=f"Segmented Bird (5w5s unseen={res_seg['unseen_5way_5shot_acc']:.2%})",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Accuracy (180 Seen Species)")
    ax.set_title("Stage 3: Bird Few-Shot Recognition (Detected vs Segmented)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "stage3_bird_fewshot_comparison.png", dpi=150)
    plt.close(fig)

    (RESULTS_DIR / "stage3_bird_fewshot_metrics.json").write_text(
        json.dumps({"detected": res_det, "segmented": res_seg}, indent=2)
    )
    print("Stage 3 Bird Few-Shot complete!")


if __name__ == "__main__":
    main()
