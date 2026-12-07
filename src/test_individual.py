import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

from config import CHECKPOINTS_DIR
from train_stage2_segmentation import build_seg_model
from train_stage3_bird_fewshot import FewShotEmbedder


def segment_bird(pil_img, seg_model, tf_256, device):
    w, h = pil_img.size
    x256 = tf_256(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        seg_logits = seg_model(x256)["out"]
    seg_mask_256 = seg_logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
    seg_mask_full = np.array(
        Image.fromarray(seg_mask_256).resize((w, h), Image.NEAREST)
    )
    fg = seg_mask_full == 1  # bird class
    if fg.sum() < 50:
        fg = seg_mask_full > 0
    if fg.sum() < 50:
        return pil_img
    arr = np.array(pil_img).copy()
    arr[~fg] = 0
    return Image.fromarray(arr)


def detect_crop_bird(img_path, pil_img, yolo_model):
    res = yolo_model.predict(str(img_path), verbose=False, conf=0.20)[0]
    if len(res.boxes) > 0:
        x1, y1, x2, y2 = res.boxes[0].xyxy[0].cpu().tolist()
        w, h = pil_img.size
        bw, bh = x2 - x1, y2 - y1
        cx1 = max(0, int(x1 - 0.05 * bw))
        cy1 = max(0, int(y1 - 0.05 * bh))
        cx2 = min(w, int(x2 + 0.05 * bw))
        cy2 = min(h, int(y2 + 0.05 * bh))
        if cx2 > cx1 + 4 and cy2 > cy1 + 4:
            return pil_img.crop((cx1, cy1, cx2, cy2))
    return pil_img


@torch.no_grad()
def get_fused_embedding(img_path, det_fs, seg_fs, yolo, seg_model, tf_224, tf_256, device):
    pil_img = Image.open(img_path).convert("RGB")
    crop_img = detect_crop_bird(img_path, pil_img, yolo)
    seg_img = segment_bird(pil_img, seg_model, tf_256, device)
    emb_det = det_fs(tf_224(crop_img).unsqueeze(0).to(device)).cpu()[0]
    emb_seg = seg_fs(tf_224(seg_img).unsqueeze(0).to(device)).cpu()[0]
    return F.normalize(torch.cat([emb_det, emb_seg], dim=0), p=2, dim=0)


def main():
    default_thr = 0.18
    parser = argparse.ArgumentParser(
        description="Individual Test Script: Compare Anchor bird image with unseen candidate bird images"
    )
    parser.add_argument("--anchor", type=Path, required=True, help="Path to Anchor image")
    parser.add_argument(
        "--candidates",
        type=Path,
        required=True,
        help="Directory containing N candidate images or category subfolders",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=default_thr,
        help=f"Cosine similarity threshold for No Match (default: {default_thr:.2f})",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seg_ckpt = torch.load(CHECKPOINTS_DIR / "stage2_segmentation.pt", map_location=device)
    seg_model = build_seg_model(4).to(device)
    seg_model.load_state_dict(seg_ckpt["model_state"])
    seg_model.eval()

    yolo_model = YOLO(str(CHECKPOINTS_DIR / "stage2_bird_yolo.pt"))

    det_ckpt = torch.load(
        CHECKPOINTS_DIR / "stage3_bird_fewshot_detected.pt", map_location=device
    )
    det_fs = FewShotEmbedder(det_ckpt["emb_dim"]).to(device)
    det_fs.load_state_dict(det_ckpt["model_state"])
    det_fs.eval()

    seg_fs_ckpt = torch.load(
        CHECKPOINTS_DIR / "stage3_bird_fewshot_segmented.pt", map_location=device
    )
    seg_fs = FewShotEmbedder(seg_fs_ckpt["emb_dim"]).to(device)
    seg_fs.load_state_dict(seg_fs_ckpt["model_state"])
    seg_fs.eval()

    tf_224 = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    tf_256 = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    anchor_emb = get_fused_embedding(
        args.anchor, det_fs, seg_fs, yolo_model, seg_model, tf_224, tf_256, device
    )

    subdirs = [d for d in args.candidates.iterdir() if d.is_dir()]
    img_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    scores = []

    if subdirs:
        for cat_dir in sorted(subdirs):
            cat_imgs = [
                p for p in cat_dir.iterdir() if p.is_file() and p.suffix.lower() in img_exts
            ]
            if not cat_imgs:
                continue
            embs = torch.stack(
                [
                    get_fused_embedding(
                        p, det_fs, seg_fs, yolo_model, seg_model, tf_224, tf_256, device
                    )
                    for p in cat_imgs
                ]
            )
            proto = F.normalize(embs.mean(dim=0, keepdim=True), p=2, dim=1)[0]
            sim = float((anchor_emb * proto).sum())
            scores.append((sim, cat_dir.name, f"{len(cat_imgs)} images"))
    else:
        cand_imgs = sorted(
            [
                p
                for p in args.candidates.iterdir()
                if p.is_file() and p.suffix.lower() in img_exts
            ]
        )
        for p in cand_imgs:
            emb = get_fused_embedding(
                p, det_fs, seg_fs, yolo_model, seg_model, tf_224, tf_256, device
            )
            sim = float((anchor_emb * emb).sum())
            scores.append((sim, p.stem, p.name))

    scores.sort(reverse=True, key=lambda x: x[0])
    print(f"\nAnchor: {args.anchor.name} | Threshold: {args.threshold:.3f}")
    print("-" * 55)
    for sim, label, detail in scores:
        print(f"  {label:<32s} | sim={sim:.4f} ({detail})")

    if not scores or scores[0][0] < args.threshold:
        print("\nResult: NO MATCH (Anchor is not similar enough to any candidate)")
    else:
        print(f"\nResult: MATCH -> {scores[0][1]} (similarity={scores[0][0]:.4f})")


if __name__ == "__main__":
    main()
