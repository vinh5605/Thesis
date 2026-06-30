"""
step04_model.py
---------------
Phase 3B + 4 — Multimodal model architecture

Architecture:
  [Text]  PhoBERT -> 768-d ─┐
                             ├-> Concat 1280-d -> Projection -> Classifier -> Softmax
  [Image] CLIP    -> 512-d ─┘

Run to check summary: python src/step04_model.py
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel
import open_clip

from src.config import (
    TEXT_MODEL_NAME, TEXT_EMBED_DIM,
    CLIP_MODEL_NAME, CLIP_PRETRAINED, IMAGE_EMBED_DIM,
    FUSION_DIM, HIDDEN_DIM, NUM_CLASSES, DROPOUT_RATE
)


class TextEncoder(nn.Module):
    """PhoBERT text encoder — outputs 768-d [CLS] embedding."""

    def __init__(self, model_name=TEXT_MODEL_NAME, freeze=False):
        super().__init__()
        self.phobert = AutoModel.from_pretrained(model_name)
        if freeze:
            for param in self.phobert.parameters():
                param.requires_grad = False
            print("  ℹ️  PhoBERT: FROZEN")
        else:
            print(f"  ✓ PhoBERT: fine-tuning all layers ({TEXT_EMBED_DIM}-d output)")

    def forward(self, input_ids, attention_mask):
        outputs = self.phobert(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state[:, 0, :]   # [B, 768]


class ImageEncoder(nn.Module):
    """CLIP ViT-B/32 image encoder — outputs 512-d embedding."""

    def __init__(self, model_name=CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED, freeze=True):
        super().__init__()
        clip_model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.visual = clip_model.visual
        if freeze:
            for param in self.visual.parameters():
                param.requires_grad = False
            print(f"  ✓ CLIP visual: FROZEN  ({IMAGE_EMBED_DIM}-d output)")
        else:
            print(f"  ✓ CLIP visual: fine-tuning  ({IMAGE_EMBED_DIM}-d output)")

    def forward(self, pixel_values):
        return self.visual(pixel_values)   # [B, 512]


class FusionClassifier(nn.Module):
    """
    Concatenates text (768) and image (512) embeddings -> 1280-d,
    then classifies into Real / Fake.

    Architecture:
      [1280] -> Linear(1280->512) -> LayerNorm -> ReLU -> Dropout -> Linear(512->2)
    """

    def __init__(self, fusion_dim=FUSION_DIM, hidden_dim=HIDDEN_DIM,
                 num_classes=NUM_CLASSES, dropout=DROPOUT_RATE):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, text_emb, image_emb):
        fused  = torch.cat([text_emb, image_emb], dim=-1)   # [B, 1280]
        return self.classifier(fused)                         # [B, 2]


class MultimodalFakeNewsDetector(nn.Module):
    """Full multimodal model: Text (PhoBERT) + Image (CLIP) -> Fusion -> Classifier."""

    def __init__(self, freeze_text=False, freeze_image=True):
        super().__init__()
        print("\nInitializing MultimodalFakeNewsDetector:")
        self.text_encoder  = TextEncoder(freeze=freeze_text)
        self.image_encoder = ImageEncoder(freeze=freeze_image)
        self.classifier    = FusionClassifier()
        print(f"  ✓ FusionClassifier: {FUSION_DIM}->{HIDDEN_DIM}->{NUM_CLASSES}")

    def forward(self, input_ids, attention_mask, pixel_values):
        text_emb  = self.text_encoder(input_ids, attention_mask)   # [B, 768]
        image_emb = self.image_encoder(pixel_values)               # [B, 512]
        return self.classifier(text_emb, image_emb)                # [B, 2]

    def predict(self, input_ids, attention_mask, pixel_values):
        self.eval()
        with torch.no_grad():
            logits = self.forward(input_ids, attention_mask, pixel_values)
            probs  = F.softmax(logits, dim=-1)
            preds  = torch.argmax(probs, dim=-1)
        return preds, probs

    def count_parameters(self):
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


def test_model():
    print("\n" + "=" * 60)
    print("   STEP 4 — MODEL ARCHITECTURE CHECK")
    print("=" * 60)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n  Device: {device.upper()}")

    model = MultimodalFakeNewsDetector(freeze_text=False, freeze_image=True).to(device)

    total, trainable = model.count_parameters()
    print(f"\n  Total parameters    : {total:>15,}")
    print(f"  Trainable parameters: {trainable:>13,}")
    print(f"  Frozen parameters   : {total-trainable:>15,}")

    print("\n  Running dummy forward pass (batch=4)...")
    from src.config import MAX_SEQ_LEN
    B = 4
    dummy = {
        "input_ids":      torch.randint(0, 64000, (B, MAX_SEQ_LEN)).to(device),
        "attention_mask": torch.ones(B, MAX_SEQ_LEN, dtype=torch.long).to(device),
        "pixel_values":   torch.randn(B, 3, 224, 224).to(device),
    }

    model.eval()
    with torch.no_grad():
        logits = model(**dummy)

    probs = F.softmax(logits, dim=-1)
    print(f"  Logits shape : {tuple(logits.shape)}   <- [batch, 2]")
    print(f"  Probs shape  : {tuple(probs.shape)}")
    print(f"\n  Sample output (sample 0):")
    print(f"    P(Real) = {probs[0, 0].item():.4f}")
    print(f"    P(Fake) = {probs[0, 1].item():.4f}")
    print(f"    Pred    = {'FAKE' if probs[0,1] > 0.5 else 'REAL'}")

    print(f"\n{'='*60}")
    print("✅ Model architecture OK!")
    print(f"   Next step: python src/step05_train.py")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    test_model()
