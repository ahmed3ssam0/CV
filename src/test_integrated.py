import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torchvision import transforms
from ultralytics import YOLO

from config import CHECKPOINTS_DIR, PARENT_CLASSES, RESULTS_DIR, SEG_COLORS
from train_stage1_classifier import build_model as build_stage1
from train_stage2_segmentation import build_seg_model, colorize_mask
from train_stage3_bird_fewshot import FewShotEmbedder
from train_stage3_catdog import build_model as build_catdog


def load_models(device):
    # Stage 1
    s1_ckpt = torch.load(CHECKPOINTS_DIR / "stage1_classifier.pt", map_location=device)
    s1_model = build_stage1(len(PARENT_CLASSES)).to(device)
    s1_model.load_state_dict(s1_ckpt["model_state"])
    s1_model.eval()

    # Stage 2 Segmentation
    seg_ckpt = torch.load(CHECKPOINTS_DIR / "stage2_segmentation.pt", map_location=device)
    seg_model = build_seg_model(4).to(device)
    seg_model.load_state_dict(seg_ckpt["model_state"])
    seg_model.eval()

    # Stage 2 Bird Detection
    yolo_model = YOLO(str(CHECKPOINTS_DIR / "stage2_bird_yolo.pt"))

    # Stage 3 Bird Few-Shot (Detected + Segmented)
    det_fs_ckpt = torch.load(
        CHECKPOINTS_DIR / "stage3_bird_fewshot_detected.pt", map_location=device
    )
    det_fs_model = FewShotEmbedder(det_fs_ckpt["emb_dim"]).to(device)
    det_fs_model.load_state_dict(det_fs_ckpt["model_state"])
    det_fs_model.eval()
    det_proto_ckpt = torch.load(
        CHECKPOINTS_DIR / "stage3_bird_prototypes_detected.pt", map_location="cpu"
    )

    seg_fs_ckpt = torch.load(
        CHECKPOINTS_DIR / "stage3_bird_fewshot_segmented.pt", map_location=device
    )
    seg_fs_model = FewShotEmbedder(seg_fs_ckpt["emb_dim"]).to(device)
    seg_fs_model.load_state_dict(seg_fs_ckpt["model_state"])
    seg_fs_model.eval()
    seg_proto_ckpt = torch.load(
        CHECKPOINTS_DIR / "stage3_bird_prototypes_segmented.pt", map_location="cpu"
    )

    # Stage 3 Cat/Dog (Segmented)
    cd_ckpt = torch.load(CHECKPOINTS_DIR / "stage3_catdog_seg.pt", map_location=device)
    cd_model = build_catdog(len(cd_ckpt["classes"])).to(device)
    cd_model.load_state_dict(cd_ckpt["model_state"])
    cd_model.eval()

    return {
        "s1": s1_model,
        "seg": seg_model,
        "yolo": yolo_model,
        "bird_det": (det_fs_model, det_proto_ckpt["prototypes"], det_proto_ckpt["classes"]),
        "bird_seg": (seg_fs_model, seg_proto_ckpt["prototypes"], seg_proto_ckpt["classes"]),
        "catdog_seg": (cd_model, cd_ckpt["classes"]),
    }


@torch.no_grad()
def run_pipeline(input_dir: Path, output_dir: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models_dict = load_models(device)
    output_dir.mkdir(parents=True, exist_ok=True)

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

    img_paths = sorted(
        [
            p
            for p in input_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        ]
    )
    summary = []

    for img_p in img_paths:
        pil_img = Image.open(img_p).convert("RGB")
        w, h = pil_img.size

        # 1. Stage 1 Parent Classification
        x224 = tf_224(pil_img).unsqueeze(0).to(device)
        s1_logits = models_dict["s1"](x224)
        s1_probs = torch.softmax(s1_logits, dim=1)[0]
        parent_idx = int(s1_probs.argmax().item())
        parent_cls = PARENT_CLASSES[parent_idx]

        # 2. Stage 2 Multi-Class Segmentation
        x256 = tf_256(pil_img).unsqueeze(0).to(device)
        seg_logits = models_dict["seg"](x256)["out"]
        seg_mask_256 = seg_logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
        seg_mask_full = np.array(
            Image.fromarray(seg_mask_256).resize((w, h), Image.NEAREST)
        )
        seg_vis = Image.fromarray(colorize_mask(seg_mask_full))
        seg_vis_path = output_dir / f"{img_p.stem}_segmentation.png"
        seg_vis.save(seg_vis_path)

        # Foreground masked image (keep real RGB pixels for animal, black background)
        fg_mask = seg_mask_full == (parent_idx + 1)
        if fg_mask.sum() < 50:
            fg_mask = seg_mask_full > 0
        seg_fg_np = np.array(pil_img).copy()
        seg_fg_np[~fg_mask] = 0
        seg_fg_pil = Image.fromarray(seg_fg_np)

        item_info = {
            "image": img_p.name,
            "parent": parent_cls,
            "parent_conf": round(float(s1_probs[parent_idx]), 4),
            "segmentation_mask": seg_vis_path.name,
        }

        if parent_cls == "bird":
            # Stage 2 Bird Detection
            det_res = models_dict["yolo"].predict(str(img_p), verbose=False, conf=0.25)[0]
            det_vis = pil_img.copy()
            draw = ImageDraw.Draw(det_vis)
            if len(det_res.boxes) > 0:
                box = det_res.boxes[0]
                x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
                det_conf = float(box.conf[0].cpu())
                draw.rectangle([x1, y1, x2, y2], outline=(255, 50, 50), width=3)
                draw.text((x1 + 4, max(0, y1 - 14)), f"bird {det_conf:.2f}", fill=(255, 50, 50))
                crop_pil = pil_img.crop((int(x1), int(y1), int(x2), int(y2)))
            else:
                det_conf = 0.0
                crop_pil = pil_img

            det_vis_path = output_dir / f"{img_p.stem}_detection.png"
            det_vis.save(det_vis_path)

            # Stage 3 Bird Few-Shot (Detected crop)
            det_model, det_protos, det_classes = models_dict["bird_det"]
            emb_det = det_model(tf_224(crop_pil).unsqueeze(0).to(device)).cpu()
            sims_det = (emb_det @ det_protos.T)[0]
            det_idx = int(sims_det.argmax().item())
            sub_det = det_classes[det_idx]
            sim_det = float(sims_det[det_idx])

            # Stage 3 Bird Few-Shot (Segmented bird)
            seg_model_fs, seg_protos, seg_classes = models_dict["bird_seg"]
            emb_seg = seg_model_fs(tf_224(seg_fg_pil).unsqueeze(0).to(device)).cpu()
            sims_seg = (emb_seg @ seg_protos.T)[0]
            seg_idx = int(sims_seg.argmax().item())
            sub_seg = seg_classes[seg_idx]
            sim_seg = float(sims_seg[seg_idx])

            final_sub = sub_det if sim_det >= sim_seg else sub_seg
            item_info.update(
                {
                    "detection_vis": det_vis_path.name,
                    "det_conf": round(det_conf, 4),
                    "subclass_detected": sub_det,
                    "sim_detected": round(sim_det, 4),
                    "subclass_segmented": sub_seg,
                    "sim_segmented": round(sim_seg, 4),
                    "subclass": final_sub,
                }
            )
        else:
            # Cat or Dog -> Stage 3 Cat/Dog on segmented foreground
            cd_model, cd_classes = models_dict["catdog_seg"]
            cd_logits = cd_model(tf_224(seg_fg_pil).unsqueeze(0).to(device))[0]
            valid_mask = torch.tensor(
                [c.startswith(f"{parent_cls}/") for c in cd_classes],
                device=device,
            )
            masked_logits = cd_logits.masked_fill(~valid_mask, -1e9)
            cd_probs = torch.softmax(masked_logits, dim=0)
            best_idx = int(cd_probs.argmax().item())
            raw_sub = cd_classes[best_idx]
            final_sub = raw_sub.split("/", 1)[1]
            item_info.update(
                {
                    "subclass": final_sub,
                    "subclass_conf": round(float(cd_probs[best_idx]), 4),
                }
            )

        # Output required 2-line text file
        txt_path = output_dir / f"{img_p.stem}.txt"
        txt_path.write_text(f"{parent_cls}\n{final_sub}\n")
        summary.append(item_info)
        print(f"[{img_p.name}] -> {parent_cls} | {final_sub}")

    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nIntegrated pipeline finished on {len(summary)} images. Outputs in {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Integrated Test Pipeline")
    parser.add_argument("--input_dir", type=Path, required=True, help="Folder of test images")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=RESULTS_DIR / "integrated_test_outputs",
        help="Folder to save .txt and visualization images",
    )
    args = parser.parse_args()
    run_pipeline(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
