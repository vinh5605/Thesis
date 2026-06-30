"""
step02_preprocessing.py
-----------------------
Phase 2 — Text & image preprocessing, train/val/test split

Run: python src/step02_preprocessing.py
Output saved to: data/processed/
  ├── train.csv
  ├── val.csv
  └── test.csv
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import re, html, unicodedata
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")

from src.config import (
    RAW_CSV, PROC_DIR,
    COL_TITLE, COL_CONTENT, COL_IMAGE, COL_LABEL, COL_SOURCE, COL_DATE,
    LABEL2ID, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, RANDOM_SEED
)

try:
    from underthesea import word_tokenize
    USE_WORD_SEGMENT = True
    print("✓ underthesea ready — Vietnamese word segmentation enabled")
except ImportError:
    USE_WORD_SEGMENT = False
    print("⚠️  underthesea not installed -> word segmentation skipped")
    print("   Install with: pip install underthesea")

VIET_CHARS = (
    "aăâáắấàằầảẳẩãẵẫạặậeêéếèềẻểẽễẹệiíìỉĩị"
    "oôơóốớòồờỏổởõỗỡọộợuưúứùừủửũữụựuydýỳỷỹỵ"
    "AĂÂÁẮẤÀẰẦẢẲẨÃẴẪẠẶẬEÊÉẾÈỀẺỂẼỄẸỆIÍÌỈĨỊ"
    "OÔƠÓỐỚÒỒỜỎỔỞÕỖỠỌỘỢUƯÚỨÙỪỦỬŨỮỤỰUYDÝỲỶỸỴĐĐ"
)

def clean_text(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"\S+@\S+\.\S+", "", text)
    text = re.sub(rf"[^\w\s.,!?;:(){VIET_CHARS}]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def word_segment_vietnamese(text: str) -> str:
    if not text or not USE_WORD_SEGMENT:
        return text
    try:
        return word_tokenize(text, format="text")
    except Exception:
        return text


def combine_text(title: str, content: str) -> str:
    title   = str(title).strip()   if pd.notna(title)   else ""
    content = str(content).strip() if pd.notna(content) else ""
    if title and content:
        return f"{title} [SEP] {content}"
    return title or content


def normalize_label(label) -> int:
    if isinstance(label, (int, np.integer)):
        return int(label)
    label_str = str(label).strip().lower()
    if label_str in LABEL2ID:
        return LABEL2ID[label_str]
    fake_words = {"fake", "false", "sai", "tin-gia", "tin_gia", "tingia", "1"}
    real_words = {"real", "true", "that", "tin-that", "tin_that", "tinthat", "0"}
    if label_str in fake_words:
        return 1
    if label_str in real_words:
        return 0
    raise ValueError(
        f"Unrecognized label: '{label}'\n"
        f"Please update LABEL2ID in config.py"
    )


def resolve_image_path(img_path) -> str:
    if not isinstance(img_path, str) or not img_path.strip():
        return ""
    p = Path(img_path.strip())
    if p.exists():
        return str(p.resolve())
    from src.config import IMG_DIR
    p2 = IMG_DIR / p.name
    if p2.exists():
        return str(p2.resolve())
    return ""


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    print("\n[1/4] Cleaning text...")
    df = df.copy()

    df["title_clean"]   = df[COL_TITLE].apply(clean_text)
    df["content_clean"] = df[COL_CONTENT].apply(clean_text)
    print("      ✓ Removed HTML, URLs, special characters")

    if USE_WORD_SEGMENT:
        print("      Running Vietnamese word segmentation (this may take a few minutes)...")
        df["title_seg"]   = df["title_clean"].apply(word_segment_vietnamese)
        df["content_seg"] = df["content_clean"].apply(word_segment_vietnamese)
        print("      ✓ Word segmentation complete")
    else:
        df["title_seg"]   = df["title_clean"]
        df["content_seg"] = df["content_clean"]

    df["text_input"] = df.apply(
        lambda r: combine_text(r["title_seg"], r["content_seg"]), axis=1
    )
    print("      ✓ Combined title + content -> 'text_input' column")

    print("\n[2/4] Normalizing labels...")
    df["label"] = df[COL_LABEL].apply(normalize_label)
    label_counts = df["label"].value_counts()
    print(f"      Real (0): {label_counts.get(0, 0):,}")
    print(f"      Fake (1): {label_counts.get(1, 0):,}")

    print("\n[3/4] Resolving image paths...")
    df["image_resolved"] = df[COL_IMAGE].apply(resolve_image_path)
    n_found   = (df["image_resolved"] != "").sum()
    n_missing = (df["image_resolved"] == "").sum()
    print(f"      Images found   : {n_found:,}")
    print(f"      Images missing : {n_missing:,}  {'(blank image will be used)' if n_missing else ''}")

    print("\n[4/4] Removing invalid samples...")
    before = len(df)
    df = df[df["text_input"].str.len() >= 5]
    df = df.drop_duplicates(subset=["text_input"])
    df = df.reset_index(drop=True)
    after = len(df)
    print(f"      Removed {before - after:,} samples (empty or duplicate)")
    print(f"      Remaining: {after:,} samples")

    return df


def split_dataset(df: pd.DataFrame):
    print(f"\n{'='*60}")
    print(f"  DATASET SPLIT  ({TRAIN_RATIO*100:.0f}/{VAL_RATIO*100:.0f}/{TEST_RATIO*100:.0f})")
    print(f"{'='*60}")

    test_size = TEST_RATIO
    val_size_adjusted = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)

    df_trainval, df_test = train_test_split(
        df, test_size=test_size, stratify=df["label"], random_state=RANDOM_SEED
    )
    df_train, df_val = train_test_split(
        df_trainval, test_size=val_size_adjusted,
        stratify=df_trainval["label"], random_state=RANDOM_SEED
    )

    for name, split in [("Train", df_train), ("Val", df_val), ("Test", df_test)]:
        n = len(split)
        n_real = (split["label"] == 0).sum()
        n_fake = (split["label"] == 1).sum()
        print(f"  {name:5}: {n:>6,} samples  "
              f"(Real: {n_real:,} = {n_real/n*100:.1f}%  |  "
              f"Fake: {n_fake:,} = {n_fake/n*100:.1f}%)")

    return df_train, df_val, df_test


SAVE_COLS = ["text_input", "image_resolved", "label", "title_clean", "content_clean"]
for _c in [COL_SOURCE, COL_DATE]:
    if _c not in SAVE_COLS:
        SAVE_COLS.append(_c)


def save_splits(df_train, df_val, df_test):
    for name, split in [("train", df_train), ("val", df_val), ("test", df_test)]:
        cols = [c for c in SAVE_COLS if c in split.columns]
        path = PROC_DIR / f"{name}.csv"
        split[cols].to_csv(path, index=False, encoding="utf-8-sig")
        print(f"  ✓ Saved: {path}  ({len(split):,} rows)")


def run_preprocessing():
    print("\n" + "=" * 60)
    print("   STEP 2 — DATA PREPROCESSING")
    print("=" * 60)

    if not RAW_CSV.exists():
        print(f"\n❌ File not found: {RAW_CSV}")
        print(f"   Run EDA first: python src/step01_eda.py\n")
        return

    print(f"\nLoading: {RAW_CSV}")
    df = pd.read_csv(RAW_CSV)
    print(f"-> {len(df):,} samples loaded")

    df_clean = preprocess_dataframe(df)
    df_train, df_val, df_test = split_dataset(df_clean)

    print("\nSaving files:")
    save_splits(df_train, df_val, df_test)

    print(f"\n{'='*60}")
    print("✅ Preprocessing complete!")
    print(f"   Files saved at: {PROC_DIR}/")
    print(f"   CSV structure:")
    print(f"     • text_input     -> input for PhoBERT tokenizer")
    print(f"     • image_resolved -> input for CLIP processor")
    print(f"     • label          -> 0=real, 1=fake")
    print(f"\n   Next step: python src/step03_dataset.py")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    run_preprocessing()
