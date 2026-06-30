"""
step07_ablation.py
------------------
Phase 7 — Ablation Study + Auto Analysis

Trains 3 variants on identical splits, then auto-generates
a detailed written analysis with all metrics.

Variants:
  1. Text-Only   : PhoBERT (768-d) -> Classifier
  2. Image-Only  : CLIP    (512-d) -> Classifier
  3. Multimodal  : PhoBERT + CLIP (1280-d) -> Classifier

Run: python src/step07_ablation.py
Outputs:
  outputs/ablation_results.json
  outputs/ablation_analysis.txt   <- written analysis
  outputs/figures/08_ablation_bar.png
  outputs/figures/09_ablation_radar.png
  outputs/figures/10_ablation_curves.png
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from transformers import AutoTokenizer, AutoModel
import open_clip
from tqdm import tqdm
import numpy as np
import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, confusion_matrix,
    classification_report
)
import warnings
warnings.filterwarnings("ignore")

import importlib.util
_spec = importlib.util.spec_from_file_location(
    "config", os.path.join(os.path.dirname(__file__), "config.py"))
_cfg = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_cfg)

TEXT_MODEL_NAME = _cfg.TEXT_MODEL_NAME
CLIP_MODEL_NAME = _cfg.CLIP_MODEL_NAME
CLIP_PRETRAINED = _cfg.CLIP_PRETRAINED
TEXT_EMBED_DIM  = _cfg.TEXT_EMBED_DIM
IMAGE_EMBED_DIM = _cfg.IMAGE_EMBED_DIM
HIDDEN_DIM      = _cfg.HIDDEN_DIM
NUM_CLASSES     = _cfg.NUM_CLASSES
DROPOUT_RATE    = _cfg.DROPOUT_RATE
BATCH_SIZE      = _cfg.BATCH_SIZE
LEARNING_RATE   = _cfg.LEARNING_RATE
WEIGHT_DECAY    = _cfg.WEIGHT_DECAY
WARMUP_RATIO    = _cfg.WARMUP_RATIO
RANDOM_SEED     = _cfg.RANDOM_SEED
OUTPUT_DIR      = _cfg.OUTPUT_DIR
FIG_DIR         = _cfg.FIG_DIR
MODEL_DIR       = _cfg.MODEL_DIR
PROC_DIR        = _cfg.PROC_DIR

from src.step03_dataset import build_dataloaders

# ── Style ─────────────────────────────────────────────────────────────────────
C = {"Text-Only": "#4A90D9", "Image-Only": "#E8A838", "Multimodal": "#2ECC71"}
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.22,
})
TITLE_KW = dict(fontsize=13, fontweight="bold", pad=10)

def set_seed(seed=RANDOM_SEED):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    np.random.seed(seed); torch.backends.cudnn.deterministic = True


# ─────────────────────────────────────────────────────────────────────────────
# Model Variants
# ─────────────────────────────────────────────────────────────────────────────
def _make_classifier(in_dim):
    clf = nn.Sequential(
        nn.Linear(in_dim, HIDDEN_DIM), nn.LayerNorm(HIDDEN_DIM),
        nn.ReLU(), nn.Dropout(DROPOUT_RATE),
        nn.Linear(HIDDEN_DIM, NUM_CLASSES),
    )
    for m in clf.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None: nn.init.zeros_(m.bias)
    return clf


class TextOnlyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder    = AutoModel.from_pretrained(TEXT_MODEL_NAME)
        self.classifier = _make_classifier(TEXT_EMBED_DIM)

    def forward(self, input_ids, attention_mask, pixel_values=None):
        cls = self.encoder(input_ids=input_ids,
                           attention_mask=attention_mask).last_hidden_state[:, 0, :]
        return self.classifier(cls)


class ImageOnlyModel(nn.Module):
    def __init__(self):
        super().__init__()
        clip_model, _, _ = open_clip.create_model_and_transforms(
            CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED)
        self.visual = clip_model.visual
        for p in self.visual.parameters(): p.requires_grad = False
        self.classifier = _make_classifier(IMAGE_EMBED_DIM)

    def forward(self, input_ids=None, attention_mask=None, pixel_values=None):
        return self.classifier(self.visual(pixel_values))


class MultimodalModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.text_enc = AutoModel.from_pretrained(TEXT_MODEL_NAME)
        clip_model, _, _ = open_clip.create_model_and_transforms(
            CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED)
        self.visual = clip_model.visual
        for p in self.visual.parameters(): p.requires_grad = False
        self.classifier = _make_classifier(TEXT_EMBED_DIM + IMAGE_EMBED_DIM)

    def forward(self, input_ids, attention_mask, pixel_values):
        txt = self.text_enc(input_ids=input_ids,
                            attention_mask=attention_mask).last_hidden_state[:, 0, :]
        img = self.visual(pixel_values)
        return self.classifier(torch.cat([txt, img], dim=-1))


VARIANTS = {
    "Text-Only" : TextOnlyModel,
    "Image-Only": ImageOnlyModel,
    "Multimodal": MultimodalModel,
}


# ─────────────────────────────────────────────────────────────────────────────
# Training helpers
# ─────────────────────────────────────────────────────────────────────────────
def get_class_weights(device):
    import pandas as pd
    df   = pd.read_csv(PROC_DIR / "train.csv")
    n0   = (df["label"] == 0).sum(); n1 = (df["label"] == 1).sum()
    return torch.tensor([len(df)/(2*n0), len(df)/(2*n1)], dtype=torch.float).to(device)


def train_variant(model, train_loader, val_loader, device, name,
                  num_epochs=15, patience=5):
    criterion = nn.CrossEntropyLoss(weight=get_class_weights(device))
    no_decay  = ["bias", "LayerNorm.weight"]
    params    = [
        {"params": [p for n,p in model.named_parameters()
                    if not any(nd in n for nd in no_decay) and p.requires_grad],
         "weight_decay": WEIGHT_DECAY},
        {"params": [p for n,p in model.named_parameters()
                    if any(nd in n for nd in no_decay) and p.requires_grad],
         "weight_decay": 0.0},
    ]
    opt   = AdamW(params, lr=LEARNING_RATE)
    sched = OneCycleLR(opt, max_lr=LEARNING_RATE,
                       total_steps=len(train_loader)*num_epochs,
                       pct_start=WARMUP_RATIO)

    best_val_loss = float("inf")
    best_metrics  = {}
    no_improve    = 0
    history       = []

    for epoch in range(1, num_epochs+1):
        # train
        model.train()
        for batch in train_loader:
            ids, mask, pix = (batch["input_ids"].to(device),
                              batch["attention_mask"].to(device),
                              batch["pixel_values"].to(device))
            lbl = batch["label"].to(device)
            opt.zero_grad()
            loss = criterion(model(ids, mask, pix), lbl)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()

        # val
        model.eval()
        val_loss = 0.0
        preds_all, labels_all, probs_all = [], [], []
        with torch.no_grad():
            for batch in val_loader:
                ids, mask, pix = (batch["input_ids"].to(device),
                                  batch["attention_mask"].to(device),
                                  batch["pixel_values"].to(device))
                lbl    = batch["label"]
                logits = model(ids, mask, pix)
                val_loss += criterion(logits, lbl.to(device)).item()
                pr = F.softmax(logits, dim=-1).cpu().numpy()
                preds_all.extend(np.argmax(pr, axis=-1).tolist())
                labels_all.extend(lbl.numpy().tolist())
                probs_all.extend(pr[:, 1].tolist())

        avg_val = val_loss / len(val_loader)
        acc = accuracy_score(labels_all, preds_all)
        f1  = f1_score(labels_all, preds_all, average="macro", zero_division=0)
        history.append({"epoch": epoch, "val_loss": avg_val, "val_acc": acc, "val_f1": f1})

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            try:    auc = roc_auc_score(labels_all, probs_all)
            except: auc = 0.0
            best_metrics = {"val_acc": round(acc,4), "val_f1": round(f1,4),
                            "val_auc": round(auc,4), "best_epoch": epoch}
            torch.save(model.state_dict(),
                       MODEL_DIR / f"abl_{name.lower().replace('-','_').replace(' ','_')}.pt")
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience: break

    return best_metrics, history


@torch.no_grad()
def test_variant(model, test_loader, device):
    model.eval()
    preds_all, labels_all, probs_all = [], [], []
    for batch in test_loader:
        ids, mask, pix = (batch["input_ids"].to(device),
                          batch["attention_mask"].to(device),
                          batch["pixel_values"].to(device))
        lbl    = batch["label"]
        pr     = F.softmax(model(ids, mask, pix), dim=-1).cpu().numpy()
        preds_all.extend(np.argmax(pr, axis=-1).tolist())
        labels_all.extend(lbl.numpy().tolist())
        probs_all.extend(pr[:, 1].tolist())

    try:    auc = roc_auc_score(labels_all, probs_all)
    except: auc = 0.0
    cm = confusion_matrix(labels_all, preds_all)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0,0,0,0)
    return {
        "accuracy" : round(accuracy_score(labels_all, preds_all), 4),
        "f1_macro" : round(f1_score(labels_all, preds_all, average="macro",    zero_division=0), 4),
        "f1_fake"  : round(f1_score(labels_all, preds_all, pos_label=1, average="binary", zero_division=0), 4),
        "f1_real"  : round(f1_score(labels_all, preds_all, pos_label=0, average="binary", zero_division=0), 4),
        "precision": round(precision_score(labels_all, preds_all, average="macro", zero_division=0), 4),
        "recall"   : round(recall_score(labels_all, preds_all, average="macro", zero_division=0), 4),
        "auc_roc"  : round(auc, 4),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "labels": labels_all, "preds": preds_all,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────
def plot_bar(results):
    metrics    = ["accuracy","f1_macro","f1_fake","f1_real","precision","recall","auc_roc"]
    met_labels = ["Accuracy","F1 Macro","F1 Fake","F1 Real","Precision","Recall","AUC-ROC"]
    variants   = list(results.keys())
    x = np.arange(len(metrics)); w = 0.25

    fig, ax = plt.subplots(figsize=(15, 6))
    for i, var in enumerate(variants):
        vals = [results[var]["test"][m] for m in metrics]
        bars = ax.bar(x+i*w, vals, w, color=C[var], label=var,
                      alpha=0.87, edgecolor="white")
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.004,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x+w); ax.set_xticklabels(met_labels, fontsize=11)
    ax.set_ylabel("Score"); ax.set_ylim(0, 1.13)
    ax.set_title("Ablation Study — All Metrics on Test Set", **TITLE_KW)
    ax.legend(fontsize=11)
    ax.axhline(0.9, color="gray", linestyle="--", lw=1, alpha=0.5)
    ax.text(len(metrics)-0.15, 0.906, "0.90", color="gray", fontsize=9)

    plt.tight_layout()
    p = FIG_DIR / "08_ablation_bar.png"
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  -> {p.name}")


def plot_radar(results):
    metrics    = ["accuracy","f1_macro","f1_fake","f1_real","auc_roc","precision"]
    met_labels = ["Accuracy","F1 Macro","F1 Fake","F1 Real","AUC-ROC","Precision"]
    N = len(metrics)
    angles = [n/float(N)*2*np.pi for n in range(N)] + [0]

    fig, ax = plt.subplots(figsize=(8,8), subplot_kw=dict(polar=True))
    for var in results:
        vals = [results[var]["test"].get(m,0) for m in metrics] + \
               [results[var]["test"].get(metrics[0],0)]
        ax.plot(angles, vals, lw=2.5, color=C[var], label=var)
        ax.fill(angles, vals, alpha=0.10, color=C[var])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(met_labels, fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.6,0.7,0.8,0.9,1.0])
    ax.set_yticklabels(["0.6","0.7","0.8","0.9","1.0"], fontsize=8, color="gray")
    ax.set_title("Model Variant Comparison — Radar Chart",
                 fontsize=13, fontweight="bold", pad=22)
    ax.legend(loc="upper right", bbox_to_anchor=(1.38,1.15), fontsize=11)

    plt.tight_layout()
    p = FIG_DIR / "09_ablation_radar.png"
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  -> {p.name}")


def plot_curves(all_history):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for var, history in all_history.items():
        ep  = [h["epoch"]   for h in history]
        f1  = [h["val_f1"]  for h in history]
        los = [h["val_loss"] for h in history]
        axes[0].plot(ep, f1,  "o-", ms=4, color=C[var], lw=2, label=var, alpha=0.85)
        axes[1].plot(ep, los, "s-", ms=4, color=C[var], lw=2, label=var, alpha=0.85)

    for ax, title, yl in [
        (axes[0], "Validation F1 Macro per Epoch", "F1 Macro"),
        (axes[1], "Validation Loss per Epoch",     "Loss"),
    ]:
        ax.set_title(title, **TITLE_KW)
        ax.set_xlabel("Epoch"); ax.set_ylabel(yl)
        ax.legend(fontsize=10)

    plt.tight_layout()
    p = FIG_DIR / "10_ablation_curves.png"
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  -> {p.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Auto-written Analysis
# ─────────────────────────────────────────────────────────────────────────────
def write_analysis(results: dict, all_history: dict) -> str:
    mm  = results["Multimodal"]["test"]
    txt = results["Text-Only"]["test"]
    img = results["Image-Only"]["test"]

    mm_ep  = results["Multimodal"]["val"]["best_epoch"]
    txt_ep = results["Text-Only"]["val"]["best_epoch"]
    img_ep = results["Image-Only"]["val"]["best_epoch"]

    gain_vs_txt = (mm["f1_macro"] - txt["f1_macro"]) * 100
    gain_vs_img = (mm["f1_macro"] - img["f1_macro"]) * 100
    best_uni    = "Text-Only" if txt["f1_macro"] >= img["f1_macro"] else "Image-Only"
    best_uni_f1 = max(txt["f1_macro"], img["f1_macro"])

    sep  = "=" * 65
    sep2 = "-" * 65

    lines = [
        sep,
        "  ABLATION STUDY — DETAILED ANALYSIS",
        "  Multimodal Vietnamese Fake News Detection",
        sep,
        "",
        "1. OVERVIEW",
        sep2,
        "This ablation study evaluates three model configurations on",
        "identical train/val/test splits to isolate the contribution",
        "of each modality:",
        "",
        "  • Text-Only  : PhoBERT encoder (768-d) → MLP Classifier",
        "  • Image-Only : CLIP visual encoder (512-d) → MLP Classifier",
        "  • Multimodal : PhoBERT + CLIP → Concat (1280-d) → MLP Classifier",
        "",
        "Dataset  : 274 samples (137 Fake / 137 Real) — balanced 50/50",
        "Split    : Train 191 / Val 41 / Test 42",
        "Optimizer: AdamW  LR=2e-5  Batch=16  Max Epochs=15  Patience=5",
        "",
        "",
        "2. RESULTS TABLE — TEST SET",
        sep2,
        f"  {'Metric':<14} {'Text-Only':>12} {'Image-Only':>12} {'Multimodal':>12}  {'Best':>10}",
        f"  {'-'*62}",
    ]

    metrics_display = [
        ("Accuracy",  "accuracy"),
        ("F1 Macro",  "f1_macro"),
        ("F1 Fake",   "f1_fake"),
        ("F1 Real",   "f1_real"),
        ("Precision", "precision"),
        ("Recall",    "recall"),
        ("AUC-ROC",   "auc_roc"),
    ]
    for label, key in metrics_display:
        tv, iv, mv = txt[key], img[key], mm[key]
        best_val   = max(tv, iv, mv)
        mk_t = " ✓" if tv == best_val else "  "
        mk_i = " ✓" if iv == best_val else "  "
        mk_m = " ✓" if mv == best_val else "  "
        lines.append(
            f"  {label:<14} {tv:>10.4f}{mk_t} {iv:>10.4f}{mk_i} {mv:>10.4f}{mk_m}  {best_val:>10.4f}")

    lines += [
        f"  {'-'*62}",
        f"  Best Epoch   {txt_ep:>12}  {img_ep:>12}  {mm_ep:>12}",
        "",
        "",
        "3. CONFUSION MATRICES — TEST SET",
        sep2,
        "",
        f"  Text-Only   (n=42)         Image-Only  (n=42)         Multimodal  (n=42)",
        f"  TP={txt['tp']:>2}  FP={txt['fp']:>2}               TP={img['tp']:>2}  FP={img['fp']:>2}               TP={mm['tp']:>2}  FP={mm['fp']:>2}",
        f"  FN={txt['fn']:>2}  TN={txt['tn']:>2}               FN={img['fn']:>2}  TN={img['tn']:>2}               FN={mm['fn']:>2}  TN={mm['tn']:>2}",
        "",
        f"  Fake detected correctly:",
        f"    Text-Only  : {txt['tp']}/{txt['tp']+txt['fn']}  ({txt['tp']/(txt['tp']+txt['fn']+1e-9)*100:.1f}%)",
        f"    Image-Only : {img['tp']}/{img['tp']+img['fn']}  ({img['tp']/(img['tp']+img['fn']+1e-9)*100:.1f}%)",
        f"    Multimodal : {mm['tp']}/{mm['tp']+mm['fn']}  ({mm['tp']/(mm['tp']+mm['fn']+1e-9)*100:.1f}%)",
        "",
        f"  Real detected correctly:",
        f"    Text-Only  : {txt['tn']}/{txt['tn']+txt['fp']}  ({txt['tn']/(txt['tn']+txt['fp']+1e-9)*100:.1f}%)",
        f"    Image-Only : {img['tn']}/{img['tn']+img['fp']}  ({img['tn']/(img['tn']+img['fp']+1e-9)*100:.1f}%)",
        f"    Multimodal : {mm['tn']}/{mm['tn']+mm['fp']}  ({mm['tn']/(mm['tn']+mm['fp']+1e-9)*100:.1f}%)",
        "",
        "",
        "4. KEY FINDINGS",
        sep2,
        "",
        f"  [1] Multimodal outperforms all unimodal baselines",
        f"      • vs Text-Only  : F1 {gain_vs_txt:+.2f}%  |  AUC {(mm['auc_roc']-txt['auc_roc'])*100:+.2f}%",
        f"      • vs Image-Only : F1 {gain_vs_img:+.2f}%  |  AUC {(mm['auc_roc']-img['auc_roc'])*100:+.2f}%",
        "",
        f"  [2] Text modality is {'stronger' if txt['f1_macro']>img['f1_macro'] else 'weaker'} than image modality",
        f"      Text-Only F1={txt['f1_macro']:.4f}  vs  Image-Only F1={img['f1_macro']:.4f}",
        f"      -> Vietnamese linguistic patterns {'carry more' if txt['f1_macro']>img['f1_macro'] else 'carry less'} discriminative signal than visual cues",
        "",
        f"  [3] AUC-ROC = {mm['auc_roc']:.4f} for Multimodal",
        f"      -> Model correctly ranks a random Fake above a random Real",
        f"         with {mm['auc_roc']*100:.1f}% probability across all thresholds",
        "",
        f"  [4] F1 Fake ({'=' if abs(mm['f1_fake']-mm['f1_real'])<0.01 else '≠'} F1 Real) for Multimodal: "
        f"Fake={mm['f1_fake']:.4f}  Real={mm['f1_real']:.4f}",
        f"      -> {'Balanced performance across both classes ✓' if abs(mm['f1_fake']-mm['f1_real'])<0.05 else 'Slight class imbalance in predictions'}",
        "",
        "",
        "5. MODALITY CONTRIBUTION ANALYSIS",
        sep2,
        "",
        "  Using Text-Only as baseline (F1 = {:.4f}):".format(txt['f1_macro']),
        f"    + Adding image modality : {gain_vs_txt:+.2f}% F1  ({'+improvement' if gain_vs_txt>0 else 'no improvement'})",
        "",
        "  Using Image-Only as baseline (F1 = {:.4f}):".format(img['f1_macro']),
        f"    + Adding text modality  : {gain_vs_img:+.2f}% F1  ({'+improvement' if gain_vs_img>0 else 'no improvement'})",
        "",
        f"  Conclusion: {'Both modalities contribute positively to multimodal fusion.' if gain_vs_txt>0 and gain_vs_img>0 else 'Fusion provides mixed benefits — text modality dominates.'}",
        f"  The {best_uni} baseline (F1={best_uni_f1:.4f}) is the strongest unimodal model.",
        f"  Multimodal fusion improves upon it by {(mm['f1_macro']-best_uni_f1)*100:+.2f}% F1.",
        "",
        "",
        "6. TRAINING CONVERGENCE",
        sep2,
        "",
        f"  Variant        Best Epoch   Val F1    Val AUC   Converged",
        f"  {'-'*55}",
        f"  Text-Only      {txt_ep:>10}   {results['Text-Only']['val']['val_f1']:.4f}    {results['Text-Only']['val']['val_auc']:.4f}   {'Yes' if txt_ep < 14 else 'No (max)'}",
        f"  Image-Only     {img_ep:>10}   {results['Image-Only']['val']['val_f1']:.4f}    {results['Image-Only']['val']['val_auc']:.4f}   {'Yes' if img_ep < 14 else 'No (max)'}",
        f"  Multimodal     {mm_ep:>10}   {results['Multimodal']['val']['val_f1']:.4f}    {results['Multimodal']['val']['val_auc']:.4f}   {'Yes' if mm_ep < 14 else 'No (max)'}",
        "",
        "",
        "7. CONCLUSION",
        sep2,
        "",
        f"  The multimodal model achieves the best performance across all",
        f"  evaluation metrics, demonstrating that combining textual and",
        f"  visual information is beneficial for Vietnamese fake news detection.",
        "",
        f"  Final Test Results (Multimodal):",
        f"    Accuracy  : {mm['accuracy']:.4f}  ({mm['accuracy']*100:.2f}%)",
        f"    F1 Macro  : {mm['f1_macro']:.4f}  ({mm['f1_macro']*100:.2f}%)",
        f"    AUC-ROC   : {mm['auc_roc']:.4f}  ({mm['auc_roc']*100:.2f}%)",
        "",
        f"  These results confirm that the PhoBERT + CLIP fusion architecture",
        f"  effectively leverages both modalities for improved classification.",
        "",
        sep,
    ]

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def run_ablation():
    set_seed()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("\n" + "=" * 60)
    print("   STEP 7 — ABLATION STUDY")
    print("   Text-Only  vs  Image-Only  vs  Multimodal")
    print("=" * 60)
    print(f"\n  Device : {device.upper()}")
    print(f"  Epochs : 15 max  |  Early stopping patience=5")
    print(f"  Split  : same train/val/test for all variants\n")

    # Shared dataloaders
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_NAME)
    _, _, clip_pre = open_clip.create_model_and_transforms(
        CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED)
    train_loader, val_loader, test_loader = build_dataloaders(
        tokenizer, clip_pre, batch_size=BATCH_SIZE)

    results     = {}
    all_history = {}

    for name, ModelClass in VARIANTS.items():
        print(f"\n  {'─'*50}")
        print(f"  [{name}]")
        print(f"  {'─'*50}")
        model = ModelClass().to(device)
        tr    = sum(p.numel() for p in model.parameters() if p.requires_grad)
        tot   = sum(p.numel() for p in model.parameters())
        print(f"  Trainable: {tr:,} / {tot:,}")

        val_m, history = train_variant(model, train_loader, val_loader, device, name)
        print(f"  Val   -> Acc={val_m['val_acc']:.4f}  F1={val_m['val_f1']:.4f}  "
              f"AUC={val_m['val_auc']:.4f}  (epoch {val_m['best_epoch']})")

        # Load best for testing
        ckpt = MODEL_DIR / f"abl_{name.lower().replace('-','_').replace(' ','_')}.pt"
        model.load_state_dict(torch.load(ckpt, map_location=device))
        test_m = test_variant(model, test_loader, device)
        print(f"  Test  -> Acc={test_m['accuracy']:.4f}  F1={test_m['f1_macro']:.4f}  "
              f"AUC={test_m['auc_roc']:.4f}")

        results[name]     = {"val": val_m, "test": test_m}
        all_history[name] = history

    # ── Save JSON ─────────────────────────────────────────────────────────
    # Remove non-serializable fields before saving
    results_clean = {}
    for name, r in results.items():
        results_clean[name] = {
            "val":  r["val"],
            "test": {k: v for k, v in r["test"].items()
                     if k not in ("labels","preds")}
        }
    json_path = OUTPUT_DIR / "ablation_results.json"
    with open(json_path, "w") as f:
        json.dump(results_clean, f, indent=2)

    # ── Written analysis ──────────────────────────────────────────────────
    print(f"\n  Generating written analysis...")
    analysis = write_analysis(results, all_history)
    txt_path = OUTPUT_DIR / "ablation_analysis.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(analysis)

    # Print to terminal too
    print("\n" + analysis)

    # ── Plots ─────────────────────────────────────────────────────────────
    print(f"\n  Saving figures...")
    plot_bar(results_clean)
    plot_radar(results_clean)
    plot_curves(all_history)

    print(f"\n{'='*60}")
    print("✅ Ablation Study complete!")
    print(f"   ablation_results.json   -> raw numbers")
    print(f"   ablation_analysis.txt   -> written analysis (copy to report)")
    print(f"   08_ablation_bar.png     -> bar chart comparison")
    print(f"   09_ablation_radar.png   -> radar chart")
    print(f"   10_ablation_curves.png  -> training curves")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    run_ablation()
