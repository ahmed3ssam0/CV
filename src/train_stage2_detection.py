import json
import shutil
import time
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from ultralytics import YOLO

from config import (
    ARTIFACTS_DIR,
    CHECKPOINTS_DIR,
    PLOTS_DIR,
    RESULTS_DIR,
    ROOT_DIR,
    SPLITS_DIR,
    YOLO_DATA_DIR,
)


def save_det_visualizations(model, val_bird_recs, out_path, num_samples=8):
    samples = val_bird_recs[:num_samples]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, r in zip(axes.flat, samples):
        img_path = ROOT_DIR / r["image"]
        im = Image.open(img_path).convert("RGB")
        draw = ImageDraw.Draw(im)

        # Ground truth box in green
        x1, y1, x2, y2 = map(
            float, (ROOT_DIR / r["bbox"]).read_text().strip().split()[:4]
        )
        draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=3)

        # Predicted box in red
        res = model.predict(str(img_path), verbose=False, conf=0.25)[0]
        if len(res.boxes) > 0:
            box = res.boxes[0]
            px1, py1, px2, py2 = box.xyxy[0].cpu().tolist()
            conf = float(box.conf[0].cpu())
            draw.rectangle([px1, py1, px2, py2], outline=(255, 50, 50), width=3)
            ax.set_title(f"{r['subclass']}\nPred conf={conf:.2f}", fontsize=9)
        else:
            ax.set_title(f"{r['subclass']}\nNo detection", fontsize=9, color="red")

        ax.imshow(im)
        ax.axis("off")

    plt.suptitle(
        "Stage 2: Bird Object Detection Validation Samples (Green=GT, Red=Pred)",
        fontsize=13,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    yaml_path = YOLO_DATA_DIR / "bird.yaml"
    runs_dir = ARTIFACTS_DIR / "yolo_runs"

    model = YOLO("yolov8n.pt")
    t_train_start = time.time()
    model.train(
        data=str(yaml_path),
        epochs=10,
        imgsz=416,
        batch=32,
        project=str(runs_dir),
        name="bird_det",
        exist_ok=True,
        workers=4,
        verbose=True,
    )
    train_time = time.time() - t_train_start

    best_weights = runs_dir / "bird_det" / "weights" / "best.pt"
    target_weights = CHECKPOINTS_DIR / "stage2_bird_yolo.pt"
    shutil.copy2(best_weights, target_weights)

    best_model = YOLO(str(target_weights))
    t_val_start = time.time()
    val_res = best_model.val(data=str(yaml_path), imgsz=416, verbose=False)
    val_time = time.time() - t_val_start

    records = json.loads((SPLITS_DIR / "records.json").read_text())
    val_bird_recs = [r for r in records if r["split"] == "val" and r["parent"] == "bird"]
    save_det_visualizations(
        best_model, val_bird_recs, PLOTS_DIR / "stage2_det_samples.png"
    )

    metrics = {
        "model": "YOLOv8n",
        "imgsz": 416,
        "epochs": 10,
        "map50": float(val_res.box.map50),
        "map50_95": float(val_res.box.map),
        "precision": float(val_res.box.mp),
        "recall": float(val_res.box.mr),
        "train_time_sec": round(train_time, 2),
        "val_time_sec": round(val_time, 2),
    }
    (RESULTS_DIR / "stage2_det_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(
        f"Stage 2 Detection complete! mAP@50={metrics['map50']:.4f}, mAP@50-95={metrics['map50_95']:.4f} | Train Time: {train_time:.1f}s"
    )


if __name__ == "__main__":
    main()
