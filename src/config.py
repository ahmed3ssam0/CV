from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
SPLITS_DIR = ARTIFACTS_DIR / "splits"
CHECKPOINTS_DIR = ARTIFACTS_DIR / "checkpoints"
RESULTS_DIR = ARTIFACTS_DIR / "results"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
YOLO_DATA_DIR = ARTIFACTS_DIR / "yolo_bird_det"

PARENT_CLASSES = ["bird", "cat", "dog"]
PARENT_TO_DIR = {"bird": "Birds", "cat": "Cats", "dog": "Dogs"}

# 4-class semantic segmentation mapping
SEG_CLASSES = ["background", "bird", "cat", "dog"]
SEG_COLORS = {
    0: (0, 0, 0),        # background: black
    1: (0, 200, 255),    # bird: cyan/yellow-blue
    2: (255, 100, 100),  # cat: red-ish
    3: (100, 255, 100),  # dog: green
}

SEED = 42
VAL_RATIO = 0.2
NUM_UNSEEN_BIRD_CLASSES = 15  # Held out from Stage 3 few-shot training for unseen testing

for d in [ARTIFACTS_DIR, SPLITS_DIR, CHECKPOINTS_DIR, RESULTS_DIR, PLOTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)
