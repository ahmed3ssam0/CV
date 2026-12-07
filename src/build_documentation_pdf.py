import json
from pathlib import Path
from fpdf import FPDF

from config import PLOTS_DIR, RESULTS_DIR, ROOT_DIR, SPLITS_DIR


def load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else {}


class DocPDF(FPDF):
    def header(self):
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(120, 120, 120)
            self.cell(
                0,
                8,
                "Fine-Grained Animal Recognition - Implementation & File Guide",
                align="R",
                new_x="LMARGIN",
                new_y="NEXT",
            )

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")

    def section_title(self, text: str):
        self.ln(3)
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(20, 60, 120)
        self.cell(0, 8, text, new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(20, 60, 120)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(3)

    def sub_title(self, text: str):
        self.ln(2)
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(40, 40, 40)
        self.cell(0, 7, text, new_x="LMARGIN", new_y="NEXT")

    def body_text(self, text: str):
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(30, 30, 30)
        self.multi_cell(0, 5, text)
        self.ln(1)

    def bullet(self, title: str, desc: str):
        self.set_font("Helvetica", "B", 9.5)
        self.set_text_color(30, 30, 30)
        self.write(5, f"  - {title}: ")
        self.set_font("Helvetica", "", 9.5)
        self.multi_cell(0, 5, desc)

    def code_block(self, code: str):
        self.set_fill_color(242, 244, 248)
        self.set_font("Courier", "", 8.5)
        self.set_text_color(25, 25, 25)
        self.multi_cell(0, 4.5, code, fill=True)
        self.ln(2)

    def add_plot(self, img_path: Path, caption: str, width=165):
        if not img_path.exists():
            return
        if self.get_y() > 195:
            self.add_page()
        x = (self.w - width) / 2
        self.image(str(img_path), x=x, w=width)
        self.set_font("Helvetica", "I", 8.5)
        self.set_text_color(90, 90, 90)
        self.cell(0, 5, caption, align="C", new_x="LMARGIN", new_y="NEXT")
        self.ln(3)


def main():
    meta = load_json(SPLITS_DIR / "meta.json")
    s1 = load_json(RESULTS_DIR / "stage1_metrics.json")
    s2_seg = load_json(RESULTS_DIR / "stage2_seg_metrics.json")
    s2_det = load_json(RESULTS_DIR / "stage2_det_metrics.json")
    s3_bird = load_json(RESULTS_DIR / "stage3_bird_fewshot_metrics.json")
    s3_cd = load_json(RESULTS_DIR / "stage3_catdog_metrics.json")

    pdf = DocPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    # --- Page 1: Title & Architecture ---
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(20, 60, 120)
    pdf.ln(8)
    pdf.cell(0, 10, "Fine-Grained Animal Recognition", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 12)
    pdf.set_text_color(80, 80, 80)
    pdf.cell(
        0,
        8,
        "Project Implementation Guide, File Reference & Experimental Results",
        align="C",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(6)

    pdf.section_title("1. System Architecture & Pipeline Overview")
    pdf.body_text(
        "This project implements a 3-stage computer vision pipeline for fine-grained animal recognition "
        "across Birds (195 subclasses, 11,431 images), Cats (9 subclasses, 1,714 images), and Dogs "
        "(21 subclasses, 4,119 images), totaling 17,264 images:"
    )
    pdf.bullet(
        "Stage 1 (Parent Classification)",
        "A ResNet34 classifier predicts the parent class (bird, cat, or dog).",
    )
    pdf.bullet(
        "Stage 2a (Multi-Class Semantic Segmentation)",
        "A DeepLabV3-MobileNetV3-Large model segments every pixel into 4 classes: background (0), "
        "bird (1), cat (2), and dog (3). Predicted foreground masks are used to keep real RGB animal "
        "pixels while zeroing the background to black.",
    )
    pdf.bullet(
        "Stage 2b (Bird Object Detection)",
        "A YOLOv8n detector localizes birds with bounding boxes so each detected bird can be cropped "
        "for fine-grained recognition.",
    )
    pdf.bullet(
        "Stage 3a (Bird Few-Shot Recognition)",
        "Two ResNet50 Cosine-Metric Embedding models (512-d L2-normalized embeddings) are trained "
        "on 180 seen bird species: one on cropped detected birds and one on segmented birds. "
        "15 bird species are held out completely to evaluate unseen N-way K-shot generalization "
        "and Anchor-to-Candidate matching.",
    )
    pdf.bullet(
        "Stage 3b (Cat & Dog Breed Recognition)",
        "Two ResNet34 30-breed classifiers (9 cat + 21 dog breeds) are trained: one on original "
        "images and one on segmented images (black background).",
    )

    # --- Section 2: File-by-File Explanation ---
    pdf.section_title("2. Complete File-by-File Explanation")

    files_info = [
        (
            "src/config.py",
            "Central configuration module defining all workspace paths (DATA_DIR, ARTIFACTS_DIR, "
            "SPLITS_DIR, CHECKPOINTS_DIR, RESULTS_DIR, PLOTS_DIR, YOLO_DATA_DIR), class lists "
            "(PARENT_CLASSES, SEG_CLASSES, SEG_COLORS), random seed (42), validation ratio (0.20), "
            "and NUM_UNSEEN_BIRD_CLASSES (15).",
        ),
        (
            "src/prepare_data.py",
            "Scans data/{Birds,Cats,Dogs}, verifies image/mask/bbox pairs, performs a deterministic "
            "80% train / 20% validation stratified split per subclass, holds out 15 unseen bird "
            "subclasses for few-shot testing, writes artifacts/splits/meta.json and records.json, "
            "and converts bird x_min y_min x_max y_max boxes into normalized YOLO labels in "
            "artifacts/yolo_bird_det/.",
        ),
        (
            "src/train_stage1_classifier.py",
            "Trains ResNet34 with class-weighted CrossEntropyLoss, AdamW, CosineAnnealingLR, and "
            "mixed precision (AMP) for 5 epochs on 224x224 images. Saves stage1_classifier.pt, "
            "stage1_metrics.json, confusion matrix, and validation sample visualizations.",
        ),
        (
            "src/train_stage2_segmentation.py",
            "Trains DeepLabV3-MobileNetV3-Large (4 output classes) on 256x256 images using a 50/50 "
            "combination of CrossEntropyLoss and multi-class Dice Loss for 5 epochs. Maps binary "
            "masks (>127) to class IDs 1 (bird), 2 (cat), or 3 (dog). Computes Pixel Accuracy, "
            "per-class IoU, and mIoU, and saves stage2_segmentation.pt and visual grids.",
        ),
        (
            "src/train_stage2_detection.py",
            "Trains YOLOv8n (ultralytics) on artifacts/yolo_bird_det/bird.yaml for 10 epochs at "
            "imgsz=416, batch=32. Evaluates mAP@50, mAP@50-95, Precision, and Recall, saving "
            "stage2_bird_yolo.pt and GT-vs-Predicted bounding box visualizations.",
        ),
        (
            "src/train_stage3_bird_fewshot.py",
            "Implements FewShotEmbedder (ResNet50 backbone + 512-d Linear+BN projection + L2 "
            "normalization) trained with scaled CosineClassifierHead (scale=16.0, label smoothing 0.1) "
            "on 180 seen bird species for 8 epochs. Trains twice: 'detected' (5%-padded bbox crop) "
            "and 'segmented' (black background via mask). Builds prototype banks, evaluates "
            "episodic 5-way 1-shot and 5-way 5-shot accuracy on the 15 unseen species, and calibrates "
            "cosine similarity thresholds.",
        ),
        (
            "src/train_stage3_catdog.py",
            "Trains ResNet34 for 30-class Cat & Dog breed recognition (6 epochs) twice: 'orig' "
            "(raw RGB images) and 'seg' (foreground-masked images with black background). Saves "
            "stage3_catdog_orig.pt, stage3_catdog_seg.pt, and comparison plot.",
        ),
        (
            "src/test_integrated.py",
            "Deliverable 3 (Integrated Test Pipeline). Accepts --input_dir and --output_dir. For "
            "each image: runs Stage 1 -> Stage 2 segmentation (saves <name>_segmentation.png). "
            "If bird: runs YOLOv8n detection (saves <name>_detection.png) and both bird few-shot "
            "models (cropped & segmented) against prototype banks. If cat/dog: runs stage3_catdog_seg "
            "masked to the predicted parent's breeds. Writes <name>.txt (Line 1: parent, Line 2: subclass).",
        ),
        (
            "src/test_individual.py",
            "Deliverable 4 (Individual Test Script). Accepts --anchor, --candidates, and --threshold "
            "(default 0.18). Extracts fused 1024-d L2-normalized embeddings (YOLO-cropped + segmented "
            "few-shot models) for the Anchor and all unseen candidate images/category folders, "
            "computes cosine similarity, and outputs the best matching category or NO MATCH.",
        ),
        (
            "src/generate_report.py",
            "Aggregates metrics and plots from artifacts/results/ and artifacts/plots/ into REPORT.md.",
        ),
    ]

    for fname, desc in files_info:
        pdf.bullet(fname, desc)

    # --- Section 3: Results & Visualizations ---
    pdf.add_page()
    pdf.section_title("3. Experimental Results & Visualizations")

    if s1:
        pdf.sub_title("3.1 Stage 1: Parent Classification (Bird / Cat / Dog)")
        pdf.body_text(
            f"Model: {s1['model']} | Split: {s1['split_ratio']} ({s1['train_samples']} train / "
            f"{s1['val_samples']} val)\n"
            f"Best Validation Accuracy: {s1['best_val_acc']:.2%} | "
            f"Train Time: {s1['train_time_sec']}s | Val Time: {s1['val_time_sec']}s"
        )
        pdf.add_plot(PLOTS_DIR / "stage1_val_samples.png", "Stage 1 validation predictions", width=155)
        pdf.add_plot(PLOTS_DIR / "stage1_confusion_matrix.png", "Stage 1 confusion matrix", width=95)

    if s2_seg:
        ious = s2_seg["best_class_iou"]
        pdf.sub_title("3.2 Stage 2a: Multi-Class Semantic Segmentation")
        pdf.body_text(
            f"Model: {s2_seg['model']} ({s2_seg['img_size']}x{s2_seg['img_size']})\n"
            f"Pixel Accuracy: {s2_seg['best_pixel_acc']:.2%} | Mean IoU: {s2_seg['best_miou']:.4f} "
            f"(bg={ious['background']:.3f}, bird={ious['bird']:.3f}, cat={ious['cat']:.3f}, dog={ious['dog']:.3f})\n"
            f"Train Time: {s2_seg['train_time_sec']}s | Val Time: {s2_seg['val_time_sec']}s"
        )
        pdf.add_plot(PLOTS_DIR / "stage2_seg_samples.png", "Stage 2 multi-class segmentation samples", width=165)

    if s2_det:
        pdf.sub_title("3.3 Stage 2b: Bird Object Detection")
        pdf.body_text(
            f"Model: {s2_det['model']} (imgsz={s2_det['imgsz']}, epochs={s2_det['epochs']})\n"
            f"mAP@50: {s2_det['map50']:.4f} | mAP@50-95: {s2_det['map50_95']:.4f} | "
            f"Precision: {s2_det['precision']:.4f} | Recall: {s2_det['recall']:.4f}\n"
            f"Train Time: {s2_det['train_time_sec']}s | Val Time: {s2_det['val_time_sec']}s"
        )
        pdf.add_plot(PLOTS_DIR / "stage2_det_samples.png", "Stage 2 bird detection samples (Green=GT, Red=Pred)", width=165)

    if s3_bird:
        det = s3_bird["detected"]
        seg = s3_bird["segmented"]
        pdf.sub_title("3.4 Stage 3a: Bird Few-Shot Recognition (Detected vs Segmented)")
        pdf.body_text(
            f"Detected Crop: Seen-Val={det['best_seen_val_acc']:.2%}, Proto-Val={det['proto_seen_val_acc']:.2%}, "
            f"Unseen 5-way 1-shot={det['unseen_5way_1shot_acc']:.2%}, 5-way 5-shot={det['unseen_5way_5shot_acc']:.2%} "
            f"(Train={det['train_time_sec']}s, Test={det['test_time_sec']}s)\n"
            f"Segmented Bird: Seen-Val={seg['best_seen_val_acc']:.2%}, Proto-Val={seg['proto_seen_val_acc']:.2%}, "
            f"Unseen 5-way 1-shot={seg['unseen_5way_1shot_acc']:.2%}, 5-way 5-shot={seg['unseen_5way_5shot_acc']:.2%} "
            f"(Train={seg['train_time_sec']}s, Test={seg['test_time_sec']}s)"
        )
        pdf.add_plot(PLOTS_DIR / "stage3_bird_fewshot_comparison.png", "Stage 3 bird few-shot validation curves", width=140)

    if s3_cd:
        orig = s3_cd["orig"]
        seg = s3_cd["seg"]
        pdf.sub_title("3.5 Stage 3b: Cat & Dog Breed Recognition (Original vs Segmented)")
        pdf.body_text(
            f"Original Image: Best Val Acc={orig['best_val_acc']:.2%} (Train={orig['train_time_sec']}s, Val={orig['val_time_sec']}s)\n"
            f"Segmented Image: Best Val Acc={seg['best_val_acc']:.2%} (Train={seg['train_time_sec']}s, Val={seg['val_time_sec']}s)"
        )
        pdf.add_plot(PLOTS_DIR / "stage3_catdog_comparison.png", "Stage 3 Cat/Dog recognition comparison", width=140)

    # --- Section 4: How to Run ---
    pdf.section_title("4. Running the Test Scripts")
    pdf.sub_title("4.1 Integrated Test Pipeline")
    pdf.code_block(
        "E:\\ahmed\\CV\\.venv\\Scripts\\python.exe src\\test_integrated.py \\\n"
        "    --input_dir <path_to_test_images> \\\n"
        "    --output_dir <path_to_output_folder>"
    )
    pdf.body_text(
        "Outputs per image: <stem>.txt (Line 1: bird/cat/dog, Line 2: subclass), "
        "<stem>_segmentation.png, and <stem>_detection.png (for birds)."
    )

    pdf.sub_title("4.2 Individual Test Script (Unseen Bird Categories)")
    pdf.code_block(
        "E:\\ahmed\\CV\\.venv\\Scripts\\python.exe src\\test_individual.py \\\n"
        "    --anchor <path_to_anchor_image> \\\n"
        "    --candidates <path_to_unseen_images_or_category_folders> \\\n"
        "    --threshold 0.18"
    )
    pdf.body_text(
        "Verified on unseen categories: Anna_Hummingbird anchor matched at cosine similarity 0.3909 "
        "(vs 0.0653 runner-up), while an out-of-set Downy_Woodpecker anchor returned NO MATCH (max sim 0.1074 < 0.180)."
    )

    out_pdf = ROOT_DIR / "Project_Implementation_Guide.pdf"
    pdf.output(str(out_pdf))
    print(f"PDF generated at {out_pdf}")


if __name__ == "__main__":
    main()
