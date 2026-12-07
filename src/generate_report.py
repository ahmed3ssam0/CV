import json
from pathlib import Path

from config import PLOTS_DIR, RESULTS_DIR, ROOT_DIR, SPLITS_DIR


def load_json(path: Path):
    if path.exists():
        return json.loads(path.read_text())
    return None


def main():
    meta = load_json(SPLITS_DIR / "meta.json") or {}
    s1 = load_json(RESULTS_DIR / "stage1_metrics.json")
    s2_seg = load_json(RESULTS_DIR / "stage2_seg_metrics.json")
    s2_det = load_json(RESULTS_DIR / "stage2_det_metrics.json")
    s3_bird = load_json(RESULTS_DIR / "stage3_bird_fewshot_metrics.json")
    s3_cd = load_json(RESULTS_DIR / "stage3_catdog_metrics.json")

    lines = [
        "# Fine-Grained Animal Recognition — Project Report",
        "",
        "## 1. Data Preparation Process",
        "- **Dataset**: 17,264 images across 3 parent classes:",
        "  - **Birds**: 11,431 images across 195 subclasses (with RGB images, binary foreground masks, and `x_min y_min x_max y_max` bounding boxes).",
        "  - **Cats**: 1,714 images across 9 subclasses (with RGB images and binary foreground masks).",
        "  - **Dogs**: 4,119 images across 21 subclasses (with RGB images and binary foreground masks).",
        f"- **Train/Validation Split**: Stratified **{int((1-meta.get('val_ratio', 0.2))*100)}% Train / {int(meta.get('val_ratio', 0.2)*100)}% Validation** split per subclass (seed={meta.get('seed', 42)}).",
        f"- **Unseen Bird Categories (Few-Shot Evaluation)**: {len(meta.get('unseen_bird_subclasses', []))} bird subclasses were completely held out from Stage 3 few-shot training (`{len(meta.get('seen_bird_subclasses', []))} seen` vs `{len(meta.get('unseen_bird_subclasses', []))} unseen`).",
        "- **Preprocessing**:",
        "  - Stage 1 & Stage 3 Classification/Few-Shot: resized to `224x224`, ImageNet normalization, random resized crop/flip/color jitter during training.",
        "  - Stage 2 Segmentation: resized to `256x256`; binary masks mapped to 4 classes (`0=background`, `1=bird`, `2=cat`, `3=dog`).",
        "  - Stage 2 Detection: bounding boxes converted to normalized YOLO format (`class xc yc w h`).",
        "",
        "## 2. Stage 1 — Parent Classification (Bird / Cat / Dog)",
    ]

    if s1:
        lines += [
            f"- **Model**: {s1['model']} with class-weighted CrossEntropyLoss",
            f"- **Split**: {s1['split_ratio']} (`{s1['train_samples']}` train / `{s1['val_samples']}` val)",
            f"- **Best Validation Accuracy**: **{s1['best_val_acc']:.2%}**",
            f"- **Training Time**: `{s1['train_time_sec']}s` | **Validation Time**: `{s1['val_time_sec']}s`",
            "",
            "![Stage 1 Validation Samples](artifacts/plots/stage1_val_samples.png)",
            "![Stage 1 Confusion Matrix](artifacts/plots/stage1_confusion_matrix.png)",
            "",
        ]

    lines.append("## 3. Stage 2a — Multi-Class Semantic Segmentation (Background, Bird, Cat, Dog)")
    if s2_seg:
        ious = s2_seg["best_class_iou"]
        lines += [
            f"- **Model**: {s2_seg['model']} (`{s2_seg['img_size']}x{s2_seg['img_size']}`), CrossEntropy + Dice Loss",
            f"- **Pixel Accuracy**: **{s2_seg['best_pixel_acc']:.2%}** | **Mean IoU (mIoU)**: **{s2_seg['best_miou']:.4f}**",
            f"- **Per-Class IoU**: Background=`{ious['background']:.4f}`, Bird=`{ious['bird']:.4f}`, Cat=`{ious['cat']:.4f}`, Dog=`{ious['dog']:.4f}`",
            f"- **Training Time**: `{s2_seg['train_time_sec']}s` | **Validation Time**: `{s2_seg['val_time_sec']}s`",
            "",
            "![Stage 2 Segmentation Samples](artifacts/plots/stage2_seg_samples.png)",
            "",
        ]

    lines.append("## 4. Stage 2b — Bird Object Detection")
    if s2_det:
        lines += [
            f"- **Model**: {s2_det['model']} (`imgsz={s2_det['imgsz']}`, `{s2_det['epochs']}` epochs)",
            f"- **mAP@50**: **{s2_det['map50']:.4f}** | **mAP@50-95**: **{s2_det['map50_95']:.4f}**",
            f"- **Precision**: `{s2_det['precision']:.4f}` | **Recall**: `{s2_det['recall']:.4f}`",
            f"- **Training Time**: `{s2_det['train_time_sec']}s` | **Validation Time**: `{s2_det['val_time_sec']}s`",
            "",
            "![Stage 2 Detection Samples](artifacts/plots/stage2_det_samples.png)",
            "",
        ]

    lines.append("## 5. Stage 3a — Bird Few-Shot Recognition (Detected Crop vs Segmented Bird)")
    if s3_bird:
        det = s3_bird["detected"]
        seg = s3_bird["segmented"]
        lines += [
            f"- **Model**: {det['backbone']} (512-d L2-normalized embedding + Cosine Prototype Matching)",
            "| Input Mode | Seen Val Acc (180 classes) | Seen Proto Val Acc | Unseen 5-Way 1-Shot | Unseen 5-Way 5-Shot | Train Time | Test Time |",
            "|---|---|---|---|---|---|---|",
            f"| Cropped Detected Bird | {det['best_seen_val_acc']:.2%} | {det['proto_seen_val_acc']:.2%} | {det['unseen_5way_1shot_acc']:.2%} | {det['unseen_5way_5shot_acc']:.2%} | {det['train_time_sec']}s | {det['test_time_sec']}s |",
            f"| Segmented Bird (Black BG) | {seg['best_seen_val_acc']:.2%} | {seg['proto_seen_val_acc']:.2%} | {seg['unseen_5way_1shot_acc']:.2%} | {seg['unseen_5way_5shot_acc']:.2%} | {seg['train_time_sec']}s | {seg['test_time_sec']}s |",
            "",
            f"- **Calibrated No-Match Cosine Threshold (Segmented)**: `{seg['recommended_no_match_threshold']:.2f}` (F1=`{seg['threshold_f1']:.3f}`)",
            "",
            "![Stage 3 Bird Few-Shot Comparison](artifacts/plots/stage3_bird_fewshot_comparison.png)",
            "",
        ]

    lines.append("## 6. Stage 3b — Cat & Dog Breed Recognition (Original vs Segmented)")
    if s3_cd:
        orig = s3_cd["orig"]
        seg = s3_cd["seg"]
        lines += [
            f"- **Model**: {orig['model']} (30 subclasses: 9 Cat + 21 Dog breeds)",
            "| Input Mode | Train Samples | Val Samples | Best Val Accuracy | Train Time | Val Time |",
            "|---|---|---|---|---|---|",
            f"| Original Image | {orig['train_samples']} | {orig['val_samples']} | **{orig['best_val_acc']:.2%}** | {orig['train_time_sec']}s | {orig['val_time_sec']}s |",
            f"| Segmented Image (Black BG) | {seg['train_samples']} | {seg['val_samples']} | **{seg['best_val_acc']:.2%}** | {seg['train_time_sec']}s | {seg['val_time_sec']}s |",
            "",
            "![Stage 3 Cat/Dog Comparison](artifacts/plots/stage3_catdog_comparison.png)",
            "",
        ]

    lines += [
        "## 7. Test Scripts",
        "- **Integrated Test Pipeline** (`src/test_integrated.py`): Classifies `bird`/`cat`/`dog`, runs detection + segmentation (for birds) or segmentation (for cats/dogs), predicts subclass, and writes `<image>.txt`, `<image>_segmentation.png`, and `<image>_detection.png`.",
        "- **Individual Test Script** (`src/test_individual.py`): Compares an Anchor bird image against N unseen candidate images/categories using cosine similarity on segmented few-shot embeddings and reports the best match or `NO MATCH`.",
    ]

    report_path = ROOT_DIR / "REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to {report_path}")


if __name__ == "__main__":
    main()
