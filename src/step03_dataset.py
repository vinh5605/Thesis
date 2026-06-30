"""
step03_dataset.py
-----------------
Phase 3A — PyTorch Dataset and DataLoader

Run to test: python src/step03_dataset.py
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

from pathlib import Path
from transformers import AutoTokenizer
import open_clip
import warnings
warnings.filterwarnings("ignore")

from src.config import (
    PROC_DIR, TEXT_MODEL_NAME, MAX_SEQ_LEN,
    CLIP_MODEL_NAME, CLIP_PRETRAINED, IMAGE_SIZE,
    BATCH_SIZE, RANDOM_SEED
)


def get_blank_image(size: int = IMAGE_SIZE) -> Image.Image:
    """Return a neutral gray image used when no image is available."""
    return Image.new("RGB", (size, size), color=(128, 128, 128))


class FakeNewsDataset(Dataset):
    """
    PyTorch Dataset for Multimodal Vietnamese Fake News Detection.

    Each sample returns:
    {
        "input_ids"      : LongTensor [MAX_SEQ_LEN]
        "attention_mask" : LongTensor [MAX_SEQ_LEN]
        "pixel_values"   : FloatTensor [3, 224, 224]
        "label"          : LongTensor []
    }
    """

    def __init__(self, csv_path, tokenizer, clip_preprocess,
                 max_len=MAX_SEQ_LEN, augment=False):
        self.df              = pd.read_csv(csv_path)
        self.tokenizer       = tokenizer
        self.clip_preprocess = clip_preprocess
        self.max_len         = max_len
        self.augment         = augment

        if augment:
            from torchvision import transforms
            self.aug_transform = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            ])
        else:
            self.aug_transform = None

        print(f"  Dataset: {csv_path.name}  ->  {len(self.df):,} samples")

    def __len__(self):
        return len(self.df)

    def _load_image(self, img_path: str) -> Image.Image:
        if not img_path or not Path(str(img_path)).exists():
            return get_blank_image()
        try:
            return Image.open(str(img_path)).convert("RGB")
        except Exception:
            return get_blank_image()

    def __getitem__(self, idx):
        row  = self.df.iloc[idx]
        text = str(row["text_input"]) if pd.notna(row["text_input"]) else ""

        encoding = self.tokenizer(
            text, max_length=self.max_len,
            padding="max_length", truncation=True, return_tensors="pt",
        )
        input_ids      = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        img_path     = row.get("image_resolved", "")
        image        = self._load_image(img_path)
        if self.aug_transform is not None:
            image = self.aug_transform(image)
        pixel_values = self.clip_preprocess(image)

        label = torch.tensor(int(row["label"]), dtype=torch.long)

        return {"input_ids": input_ids, "attention_mask": attention_mask,
                "pixel_values": pixel_values, "label": label}


def build_dataloaders(tokenizer, clip_preprocess,
                      batch_size=BATCH_SIZE, num_workers=0):
    print("\nInitializing Datasets:")
    datasets = {}
    for split in ["train", "val", "test"]:
        csv_path = PROC_DIR / f"{split}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"File not found: {csv_path}\n"
                f"Run: python src/step02_preprocessing.py"
            )
        datasets[split] = FakeNewsDataset(
            csv_path=csv_path, tokenizer=tokenizer,
            clip_preprocess=clip_preprocess,
            max_len=MAX_SEQ_LEN, augment=(split == "train"),
        )

    def seed_worker(worker_id):
        np.random.seed(RANDOM_SEED + worker_id)

    g = torch.Generator()
    g.manual_seed(RANDOM_SEED)

    loaders = {}
    for split, ds in datasets.items():
        loaders[split] = DataLoader(
            ds, batch_size=batch_size, shuffle=(split == "train"),
            num_workers=num_workers, pin_memory=torch.cuda.is_available(),
            worker_init_fn=seed_worker, generator=g,
            drop_last=(split == "train"),
        )
    return loaders["train"], loaders["val"], loaders["test"]


def test_dataset():
    print("\n" + "=" * 60)
    print("   STEP 3 — DATASET & DATALOADER CHECK")
    print("=" * 60)

    print(f"\n[1/3] Loading PhoBERT tokenizer: {TEXT_MODEL_NAME}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_NAME)
        print(f"      ✓ Vocab size: {tokenizer.vocab_size:,}")
    except Exception as e:
        print(f"      ❌ Error: {e}")
        return

    print(f"\n[2/3] Loading CLIP preprocess: {CLIP_MODEL_NAME} ({CLIP_PRETRAINED})")
    try:
        _, _, clip_preprocess = open_clip.create_model_and_transforms(
            CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED
        )
        print(f"      ✓ Image transform: resize -> {IMAGE_SIZE}x{IMAGE_SIZE} -> normalize")
    except Exception as e:
        print(f"      ❌ Error: {e}")
        return

    print(f"\n[3/3] Building DataLoaders (batch_size={BATCH_SIZE})")
    try:
        train_loader, val_loader, test_loader = build_dataloaders(
            tokenizer, clip_preprocess, batch_size=BATCH_SIZE
        )
    except FileNotFoundError as e:
        print(f"      ❌ {e}")
        return

    print("\n── Checking 1 train batch ───────────────────────────────")
    batch = next(iter(train_loader))
    for key, val in batch.items():
        print(f"  {key:20}: shape={tuple(val.shape)}  dtype={val.dtype}")

    labels = batch["label"]
    print(f"\n  Labels in batch: {labels.tolist()}")
    print(f"  Real (0): {(labels==0).sum().item()}  |  Fake (1): {(labels==1).sum().item()}")

    sample_text = tokenizer.decode(batch["input_ids"][0], skip_special_tokens=True)
    print(f"\n  Sample text (first 100 chars):")
    print(f"  '{sample_text[:100]}...'")

    print(f"\n{'='*60}")
    print("✅ Dataset & DataLoader working correctly!")
    print(f"   Train batches : {len(train_loader):,}")
    print(f"   Val batches   : {len(val_loader):,}")
    print(f"   Test batches  : {len(test_loader):,}")
    print(f"\n   Next step: python src/step04_model.py")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    test_dataset()
