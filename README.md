# Fine-Grained Animal Recognition — Project Report

## 1. Data Preparation Process
- **Dataset**: 17,264 images across 3 parent classes:
  - **Birds**: 11,431 images across 195 subclasses (with RGB images, binary foreground masks, and `x_min y_min x_max y_max` bounding boxes).
  - **Cats**: 1,714 images across 9 subclasses (with RGB images and binary foreground masks).
  - **Dogs**: 4,119 images across 21 subclasses (with RGB images and binary foreground masks).
- **Train/Validation Split**: Stratified **80% Train / 20% Validation** split per subclass (seed=42).
- **Unseen Bird Categories (Few-Shot Evaluation)**: 15 bird subclasses were completely held out from Stage 3 few-shot training (`180 seen` vs `15 unseen`).
- **Preprocessing**:
  - Stage 1 & Stage 3 Classification/Few-Shot: resized to `224x224`, ImageNet normalization, random resized crop/flip/color jitter during training.
  - Stage 2 Segmentation: resized to `256x256`; binary masks mapped to 4 classes (`0=background`, `1=bird`, `2=cat`, `3=dog`).
  - Stage 2 Detection: bounding boxes converted to normalized YOLO format (`class xc yc w h`).

## 2. Stage 1 — Parent Classification (Bird / Cat / Dog)
- **Model**: ResNet34 with class-weighted CrossEntropyLoss
- **Split**: 80% train / 20% val (`13798` train / `3466` val)
- **Best Validation Accuracy**: **99.51%**
- **Training Time**: `1937.85s` | **Validation Time**: `115.16s`

![Stage 1 Validation Samples](artifacts/plots/stage1_val_samples.png)
![Stage 1 Confusion Matrix](artifacts/plots/stage1_confusion_matrix.png)

## 3. Stage 2a — Multi-Class Semantic Segmentation (Background, Bird, Cat, Dog)
- **Model**: DeepLabV3-MobileNetV3-Large (`256x256`), CrossEntropy + Dice Loss
- **Pixel Accuracy**: **97.12%** | **Mean IoU (mIoU)**: **0.9039**
- **Per-Class IoU**: Background=`0.9639`, Bird=`0.8490`, Cat=`0.9009`, Dog=`0.9017`
- **Training Time**: `2468.82s` | **Validation Time**: `13.07s`

![Stage 2 Segmentation Samples](artifacts/plots/stage2_seg_samples.png)

## 4. Stage 2b — Bird Object Detection
- **Model**: YOLOv8n (`imgsz=416`, `10` epochs)
- **mAP@50**: **0.9889** | **mAP@50-95**: **0.8807**
- **Precision**: `0.9818` | **Recall**: `0.9870`
- **Training Time**: `686.07s` | **Validation Time**: `41.6s`

![Stage 2 Detection Samples](artifacts/plots/stage2_det_samples.png)

## 5. Stage 3a — Bird Few-Shot Recognition (Detected Crop vs Segmented Bird)
- **Model**: ResNet50-CosineMetric (512-d L2-normalized embedding + Cosine Prototype Matching)
| Input Mode | Seen Val Acc (180 classes) | Seen Proto Val Acc | Unseen 5-Way 1-Shot | Unseen 5-Way 5-Shot | Train Time | Test Time |
|---|---|---|---|---|---|---|
| Cropped Detected Bird | 86.16% | 86.02% | 92.72% | 98.09% | 426.61s | 89.73s |
| Segmented Bird (Black BG) | 81.31% | 81.36% | 90.03% | 97.09% | 568.4s | 102.46s |

- **Calibrated No-Match Cosine Threshold (Segmented)**: `0.20` (F1=`0.877`)

![Stage 3 Bird Few-Shot Comparison](artifacts/plots/stage3_bird_fewshot_comparison.png)

## 6. Stage 3b — Cat & Dog Breed Recognition (Original vs Segmented)
- **Model**: ResNet34 (30 subclasses: 9 Cat + 21 Dog breeds)
| Input Mode | Train Samples | Val Samples | Best Val Accuracy | Train Time | Val Time |
|---|---|---|---|---|---|
| Original Image | 4669 | 1164 | **92.96%** | 266.94s | 2.03s |
| Segmented Image (Black BG) | 4669 | 1164 | **92.27%** | 223.29s | 3.56s |

![Stage 3 Cat/Dog Comparison](artifacts/plots/stage3_catdog_comparison.png)

## 7. Test Scripts
- **Integrated Test Pipeline** (`src/test_integrated.py`): Classifies `bird`/`cat`/`dog`, runs detection + segmentation (for birds) or segmentation (for cats/dogs), predicts subclass, and writes `<image>.txt`, `<image>_segmentation.png`, and `<image>_detection.png`.
- **Individual Test Script** (`src/test_individual.py`): Compares an Anchor bird image against N unseen candidate images/categories using cosine similarity on segmented few-shot embeddings and reports the best match or `NO MATCH`.
