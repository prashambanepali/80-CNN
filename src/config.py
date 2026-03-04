from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR      = PROJECT_ROOT / "raw"

FEATURES_DIR = PROJECT_ROOT / "features"
ELA_DIR      = FEATURES_DIR / "ela_q70_80_90"   # 3ch ELA (70/80/90)
SRM_DIR      = FEATURES_DIR / "srm30_1ch"       # 1ch SRM residual map

OUT_DIR      = PROJECT_ROOT / "outputs1"
MODELS_DIR   = OUT_DIR / "models1"
LOGS_DIR     = OUT_DIR / "logs1"
EVAL_DIR     = OUT_DIR / "eval1"

CLASS_NAMES = [
    "authentic",
    "copy_move",
    "enhancement",
    "removal_inpainting",
    "splicing",
]

IMG_SIZE = 224
SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
