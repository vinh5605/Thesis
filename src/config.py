"""
config.py
---------
Centralized configuration for all hyperparameters and file paths.
Edit this file instead of modifying individual scripts.
"""

from pathlib import Path

# ── Project paths ─────────────────────────────────────────────────────────────
ROOT_DIR   = Path(__file__).parent.parent   # project root
DATA_DIR   = ROOT_DIR / "data"
RAW_DIR    = DATA_DIR / "raw"
PROC_DIR   = DATA_DIR / "processed"
IMG_DIR    = DATA_DIR / "images"
OUTPUT_DIR = ROOT_DIR / "outputs"
FIG_DIR    = OUTPUT_DIR / "figures"
MODEL_DIR  = ROOT_DIR / "models"

# Create directories if they don't exist
for d in [RAW_DIR, PROC_DIR, IMG_DIR, OUTPUT_DIR, FIG_DIR, MODEL_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Raw data file ─────────────────────────────────────────────────────────────
RAW_CSV = RAW_DIR / "dataset.csv"

# ── Column names ──────────────────────────────────────────────────────────────
COL_TITLE   = "title"
COL_CONTENT = "content"
COL_IMAGE   = "image_path"
COL_SOURCE  = "source"
COL_DATE    = "date"
COL_LABEL   = "label"

# ── Label mapping ─────────────────────────────────────────────────────────────
LABEL2ID = {"real": 0, "fake": 1}
ID2LABEL = {0: "real", 1: "fake"}

# ── Text model ────────────────────────────────────────────────────────────────
TEXT_MODEL_NAME  = "vinai/phobert-base-v2"
MAX_SEQ_LEN      = 256
TEXT_EMBED_DIM   = 768

# ── Image model ───────────────────────────────────────────────────────────────
CLIP_MODEL_NAME  = "ViT-B-32"
CLIP_PRETRAINED  = "openai"
IMAGE_SIZE       = 224
IMAGE_EMBED_DIM  = 512

# ── Fusion & Classifier ───────────────────────────────────────────────────────
FUSION_DIM       = TEXT_EMBED_DIM + IMAGE_EMBED_DIM   # 1280
HIDDEN_DIM       = 512
NUM_CLASSES      = 2
DROPOUT_RATE     = 0.3

# ── Training ──────────────────────────────────────────────────────────────────
BATCH_SIZE       = 16
NUM_EPOCHS       = 20
LEARNING_RATE    = 2e-5
WEIGHT_DECAY     = 0.01
WARMUP_RATIO     = 0.1
EARLY_STOP_PAT   = 5

# ── Split ratio ───────────────────────────────────────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
RANDOM_SEED = 42

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_STEPS    = 50
SAVE_BEST    = MODEL_DIR / "best_model.pt"
