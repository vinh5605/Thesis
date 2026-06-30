"""
config.py
---------
Tất cả hyperparameter và đường dẫn đặt tập trung ở đây.
Chỉnh sửa file này thay vì sửa rải rác trong các file khác.
"""

from pathlib import Path

# ── Đường dẫn gốc project ────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).parent.parent        # thư mục chứa config.py
DATA_DIR   = ROOT_DIR / "data"
RAW_DIR    = DATA_DIR / "raw"
PROC_DIR   = DATA_DIR / "processed"
IMG_DIR    = DATA_DIR / "images"            # ảnh gốc của bạn để ở đây
OUTPUT_DIR = ROOT_DIR / "outputs"
FIG_DIR    = OUTPUT_DIR / "figures"
MODEL_DIR  = ROOT_DIR / "models"

# Tạo thư mục nếu chưa có
for d in [RAW_DIR, PROC_DIR, IMG_DIR, OUTPUT_DIR, FIG_DIR, MODEL_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── File CSV gốc ─────────────────────────────────────────────────────────────
# Đặt file CSV của bạn vào data/raw/ rồi điền tên vào đây
RAW_CSV = RAW_DIR / "dataset.csv"           # ← ĐỔI TÊN FILE NẾU CẦN

# ── Tên cột trong CSV ────────────────────────────────────────────────────────
# Đổi lại cho đúng với tên cột thực tế của bạn
COL_TITLE   = "title"
COL_CONTENT = "content"
COL_IMAGE   = "image_path"   # đường dẫn tới file ảnh (relative hoặc absolute)
COL_SOURCE  = "source"
COL_DATE    = "date"
COL_LABEL   = "label"        # giá trị: 0 = real, 1 = fake  (hoặc "real"/"fake")

# ── Label mapping ─────────────────────────────────────────────────────────────
LABEL2ID = {"real": 0, "fake": 1}
ID2LABEL = {0: "real", 1: "fake"}

# ── Text model ───────────────────────────────────────────────────────────────
TEXT_MODEL_NAME  = "vinai/phobert-base-v2"
MAX_SEQ_LEN      = 256          # số token tối đa (PhoBERT max = 256)
TEXT_EMBED_DIM   = 768

# ── Image model ──────────────────────────────────────────────────────────────
CLIP_MODEL_NAME  = "ViT-B-32"
CLIP_PRETRAINED  = "openai"
IMAGE_SIZE       = 224
IMAGE_EMBED_DIM  = 512

# ── Fusion & Classifier ───────────────────────────────────────────────────────
FUSION_DIM       = TEXT_EMBED_DIM + IMAGE_EMBED_DIM   # 1280
HIDDEN_DIM       = 512
NUM_CLASSES      = 2
DROPOUT_RATE     = 0.3

# ── Training ─────────────────────────────────────────────────────────────────
BATCH_SIZE       = 16
NUM_EPOCHS       = 20
LEARNING_RATE    = 2e-5
WEIGHT_DECAY     = 0.01
WARMUP_RATIO     = 0.1          # 10% steps đầu để warm up LR
EARLY_STOP_PAT   = 5            # patience cho early stopping

# ── Split ratio ──────────────────────────────────────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
RANDOM_SEED = 42

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_STEPS    = 50               # log mỗi N bước
SAVE_BEST    = MODEL_DIR / "best_model.pt"
