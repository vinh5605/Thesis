"""
step06_evaluate.py
------------------
Phase 6 — Model evaluation on test set

Output:
  ✓ Accuracy, F1, Precision, Recall, AUC-ROC
  ✓ Confusion Matrix
  ✓ Training curves (loss + F1)
  ✓ ROC Curve
  ✓ Detailed classification report

Run: python src/step06_evaluate.py
"""

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import torch
import torch.nn.functional as F
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix, classification_report
)
from transformers import AutoTokenizer
import open_clip
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

from src.config import (
    TEXT_MODEL_NAME, CLIP_MODEL_NAME, CLIP_PRETRAINED,
    BATCH_SIZE, SAVE_BEST, OUTPUT_DIR, FIG_DIR
)
from src.step03_dataset import build_dataloaders
from src.step04_model import MultimodalFakeNewsDetector


def load_best_model(device):
    print(f"\n[1/4] Loading best model from: {SAVE_BEST}")
    if not SAVE_BEST.exists():
        raise FileNotFoundError(
            f"Model not found: {SAVE_BEST}\n"
            f"Run training first: python src/step05_train.py"
        )
    checkpoint = torch.load(SAVE_BEST, map_location=device)
    model = MultimodalFakeNewsDetector(freeze_text=False, freeze_image=True).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    print(f"  ✓ Loaded from epoch {checkpoint['epoch']}")
    print(f"  ✓ Best val_loss: {checkpoint['val_loss']:.4f}")
    print(f"  ✓ Best val_acc : {checkpoint['val_acc']:.4f}")
    return model


@torch.no_grad()
def run_inference(model, loader, device):
    print(f"\n[2/4] Running inference on test set...")
    all_labels, all_preds, all_probs = [], [], []

    for batch in tqdm(loader, desc="  Inference", ncols=80):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        pixel_values   = batch["pixel_values"].to(device)
        labels         = batch["label"]

        logits = model(input_ids, attention_mask, pixel_values)
        probs  = F.softmax(logits, dim=-1).cpu().numpy()
        preds  = np.argmax(probs, axis=-1)

        all_labels.extend(labels.numpy().tolist())
        all_preds.extend(preds.tolist())
        all_probs.extend(probs[:, 1].tolist())

    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


def compute_all_metrics(labels, preds, probs):
    print(f"\n[3/4] Computing metrics...")
    metrics = {
        "accuracy":  accuracy_score(labels, preds),
        "f1_macro":  f1_score(labels, preds, average="macro"),
        "f1_fake":   f1_score(labels, preds, pos_label=1, average="binary"),
        "f1_real":   f1_score(labels, preds, pos_label=0, average="binary"),
        "precision": precision_score(labels, preds, average="macro"),
        "recall":    recall_score(labels, preds, average="macro"),
        "auc_roc":   roc_auc_score(labels, probs),
    }

    print(f"\n  {'─'*42}")
    print(f"  {'Metric':<20} {'Value':>10}")
    print(f"  {'─'*42}")
    for k, v in metrics.items():
        bar = "█" * int(v * 20)
        print(f"  {k:<20} {v:>10.4f}  {bar}")
    print(f"  {'─'*42}")

    print(f"\n  Classification Report:")
    print(classification_report(labels, preds, target_names=["Real", "Fake"], digits=4))

    out_path = OUTPUT_DIR / "test_metrics.json"
    with open(out_path, "w") as f:
        json.dump({k: round(float(v), 6) for k, v in metrics.items()}, f, indent=2)
    print(f"  ✓ Metrics saved: {out_path}")
    return metrics


def plot_confusion_matrix(labels, preds):
    cm     = confusion_matrix(labels, preds)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, data, fmt, title in [
        (axes[0], cm,     "d",   "Confusion Matrix (count)"),
        (axes[1], cm_pct, ".1f", "Confusion Matrix (%)")
    ]:
        sns.heatmap(data, annot=True, fmt=fmt, ax=ax, cmap="Blues",
                    xticklabels=["Real", "Fake"], yticklabels=["Real", "Fake"],
                    linewidths=0.5, linecolor="white")
        ax.set_title(title, fontsize=13, pad=12)
        ax.set_xlabel("Predicted", fontsize=11)
        ax.set_ylabel("Actual",    fontsize=11)

    plt.suptitle("Classification Results on Test Set", fontsize=14, y=1.02)
    plt.tight_layout()
    path = FIG_DIR / "05_confusion_matrix.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Confusion matrix: {path}")

    tn, fp, fn, tp = cm.ravel()
    print(f"\n  TP={tp}  FP={fp}  FN={fn}  TN={tn}")
    print(f"  Fake correctly detected: {tp}/{tp+fn}  ({tp/(tp+fn)*100:.1f}%)")
    print(f"  Real correctly detected: {tn}/{tn+fp}  ({tn/(tn+fp)*100:.1f}%)")


def plot_training_curves():
    hist_path = OUTPUT_DIR / "training_history.json"
    if not hist_path.exists():
        print(f"  ⚠️  History not found: {hist_path}")
        return

    with open(hist_path) as f:
        history = json.load(f)

    epochs     = [h["epoch"]      for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss   = [h["val_loss"]   for h in history]
    train_f1   = [h["train_f1"]  for h in history]
    val_f1     = [h["val_f1"]    for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(epochs, train_loss, "o-", label="Train", color="#4A90D9", linewidth=2)
    axes[0].plot(epochs, val_loss,   "s-", label="Val",   color="#E05252", linewidth=2)
    best_ep = epochs[np.argmin(val_loss)]
    axes[0].axvline(best_ep, color="gray", linestyle="--", alpha=0.6, label=f"Best epoch={best_ep}")
    axes[0].set_title("Loss per Epoch", fontsize=13)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("CrossEntropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, train_f1, "o-", label="Train", color="#4A90D9", linewidth=2)
    axes[1].plot(epochs, val_f1,   "s-", label="Val",   color="#E05252", linewidth=2)
    axes[1].axvline(best_ep, color="gray", linestyle="--", alpha=0.6)
    axes[1].set_title("F1 Macro per Epoch", fontsize=13)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("F1 Macro")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = FIG_DIR / "06_training_curves.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ Training curves: {path}")


def plot_roc_curve(labels, probs):
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(labels, probs)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="#4A90D9", lw=2, label=f"ROC Curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle="--", label="Random Classifier")
    ax.fill_between(fpr, tpr, alpha=0.08, color="#4A90D9")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate",  fontsize=12)
    ax.set_title("ROC Curve — Fake News Detector", fontsize=13)
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    path = FIG_DIR / "07_roc_curve.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ ROC curve: {path}")


def evaluate():
    print(f"\n{'='*60}")
    print(f"   STEP 6 — MODEL EVALUATION ON TEST SET")
    print(f"{'='*60}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device: {device.upper()}")

    model     = load_best_model(device)
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_NAME)
    _, _, clip_preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED
    )
    _, _, test_loader = build_dataloaders(tokenizer, clip_preprocess, BATCH_SIZE)

    labels, preds, probs = run_inference(model, test_loader, device)
    metrics = compute_all_metrics(labels, preds, probs)

    print(f"\n[4/4] Generating evaluation plots...")
    plot_confusion_matrix(labels, preds)
    plot_training_curves()
    plot_roc_curve(labels, probs)

    print(f"\n{'='*60}")
    print(f"✅ Evaluation complete!")
    print(f"   Results saved at: {FIG_DIR}/")
    print(f"\n   Summary:")
    print(f"     Accuracy : {metrics['accuracy']:.4f}")
    print(f"     F1 Macro : {metrics['f1_macro']:.4f}")
    print(f"     AUC-ROC  : {metrics['auc_roc']:.4f}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    evaluate()
