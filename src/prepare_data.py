import json
import random
from pathlib import Path
from PIL import Image

from config import (
    DATA_DIR,
    SPLITS_DIR,
    YOLO_DATA_DIR,
    PARENT_CLASSES,
    PARENT_TO_DIR,
    SEED,
    VAL_RATIO,
    NUM_UNSEEN_BIRD_CLASSES,
)


def main():
    rng = random.Random(SEED)
    records = []

    bird_subclasses = sorted(
        [d.name for d in (DATA_DIR / "Birds" / "images").iterdir() if d.is_dir()]
    )
    rng_cls = random.Random(SEED)
    unseen_bird_subclasses = set(rng_cls.sample(bird_subclasses, NUM_UNSEEN_BIRD_CLASSES))
    seen_bird_subclasses = [c for c in bird_subclasses if c not in unseen_bird_subclasses]

    cat_subclasses = sorted(
        [d.name for d in (DATA_DIR / "Cats" / "images").iterdir() if d.is_dir()]
    )
    dog_subclasses = sorted(
        [d.name for d in (DATA_DIR / "Dogs" / "images").iterdir() if d.is_dir()]
    )

    for parent_idx, parent in enumerate(PARENT_CLASSES):
        folder = PARENT_TO_DIR[parent]
        img_root = DATA_DIR / folder / "images"
        mask_root = DATA_DIR / folder / "masks"
        bbox_root = DATA_DIR / folder / "bboxes" if parent == "bird" else None

        subclasses = sorted([d.name for d in img_root.iterdir() if d.is_dir()])
        for sub in subclasses:
            imgs = sorted(
                [
                    p
                    for p in (img_root / sub).iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
                ]
            )
            rng.shuffle(imgs)
            n_val = max(1, int(round(len(imgs) * VAL_RATIO)))
            val_set = set(imgs[:n_val])

            for img_p in imgs:
                mask_p = mask_root / sub / f"{img_p.stem}.png"
                bbox_p = (bbox_root / sub / f"{img_p.stem}.txt") if bbox_root else None
                split = "val" if img_p in val_set else "train"
                is_unseen_bird = (parent == "bird") and (sub in unseen_bird_subclasses)

                records.append(
                    {
                        "image": str(img_p.relative_to(DATA_DIR.parent).as_posix()),
                        "mask": str(mask_p.relative_to(DATA_DIR.parent).as_posix()),
                        "bbox": str(bbox_p.relative_to(DATA_DIR.parent).as_posix())
                        if bbox_p
                        else None,
                        "parent": parent,
                        "parent_idx": parent_idx,
                        "subclass": sub,
                        "split": split,
                        "unseen_bird": is_unseen_bird,
                    }
                )

    meta = {
        "seed": SEED,
        "val_ratio": VAL_RATIO,
        "parent_classes": PARENT_CLASSES,
        "seen_bird_subclasses": seen_bird_subclasses,
        "unseen_bird_subclasses": sorted(unseen_bird_subclasses),
        "cat_subclasses": cat_subclasses,
        "dog_subclasses": dog_subclasses,
        "catdog_subclasses": [f"cat/{c}" for c in cat_subclasses]
        + [f"dog/{c}" for c in dog_subclasses],
    }

    (SPLITS_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    (SPLITS_DIR / "records.json").write_text(json.dumps(records))

    # Prepare YOLO format labels for Bird detection (using symlinks or txt files)
    # Ultralytics supports reading images from a .txt file listing image paths,
    # and expects labels in a parallel 'labels' directory or we can create a clean
    # YOLO dataset directory with junction/hardlinks or train/val .txt lists.
    # Even simpler: create YOLO_DATA_DIR/images/{train,val} hardlinks and labels/{train,val} .txt
    for sp in ["train", "val"]:
        (YOLO_DATA_DIR / "images" / sp).mkdir(parents=True, exist_ok=True)
        (YOLO_DATA_DIR / "labels" / sp).mkdir(parents=True, exist_ok=True)

    root_dir = DATA_DIR.parent
    bird_records = [r for r in records if r["parent"] == "bird"]
    for idx, r in enumerate(bird_records):
        sp = r["split"]
        src_img = root_dir / r["image"]
        dst_img = YOLO_DATA_DIR / "images" / sp / f"{idx:05d}_{src_img.name}"
        if not dst_img.exists():
            try:
                dst_img.hardlink_to(src_img)
            except OSError:
                import shutil
                shutil.copy2(src_img, dst_img)

        dst_lbl = YOLO_DATA_DIR / "labels" / sp / f"{idx:05d}_{src_img.stem}.txt"
        if not dst_lbl.exists():
            with Image.open(src_img) as im:
                w, h = im.size
            x1, y1, x2, y2 = map(
                float, (root_dir / r["bbox"]).read_text().strip().split()[:4]
            )
            xc = max(0.0, min(1.0, ((x1 + x2) / 2.0) / w))
            yc = max(0.0, min(1.0, ((y1 + y2) / 2.0) / h))
            bw = max(0.0, min(1.0, (x2 - x1) / w))
            bh = max(0.0, min(1.0, (y2 - y1) / h))
            dst_lbl.write_text(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

    yaml_text = (
        f"path: {YOLO_DATA_DIR.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: bird\n"
    )
    (YOLO_DATA_DIR / "bird.yaml").write_text(yaml_text)

    train_cnt = sum(1 for r in records if r["split"] == "train")
    val_cnt = sum(1 for r in records if r["split"] == "val")
    print(f"Total records: {len(records)} (train={train_cnt}, val={val_cnt})")
    print(
        f"Birds: {len(bird_records)} (seen={len(seen_bird_subclasses)} classes, unseen={len(unseen_bird_subclasses)} classes)"
    )
    print(f"Cats: {len(cat_subclasses)} classes, Dogs: {len(dog_subclasses)} classes")
    print(f"YOLO dataset prepared at {YOLO_DATA_DIR}")


if __name__ == "__main__":
    main()
