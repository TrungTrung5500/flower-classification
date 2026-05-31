"""
evaluate.py
-----------
Đánh giá mô hình đã huấn luyện:
  - Accuracy, Loss
  - Precision, Recall, F1-Score (per class + weighted)
  - Confusion Matrix
  - Training curves (Loss & Accuracy theo epoch)
  - Lưu kết quả ra file JSON và PNG
"""

import os
import sys
import json
import numpy  as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')   # non-interactive backend
import matplotlib.pyplot as plt
import seaborn           as sns
import torch
import torch.nn          as nn
from tqdm  import tqdm
from sklearn.metrics import (
    accuracy_score, f1_score,
    precision_score, recall_score,
    classification_report, confusion_matrix,
)

sys.path.insert(0, os.path.dirname(__file__))


# ─────────────────────────────────────────────────────────────
# THU THẬP DỰ ĐOÁN
# ─────────────────────────────────────────────────────────────
@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    all_preds  = []
    all_labels = []
    total_loss = 0.0
    criterion  = nn.CrossEntropyLoss()

    for images, labels in tqdm(loader, desc="  Evaluating", ncols=80):
        images = images.to(device, non_blocking=True)
        labels_d = labels.to(device, non_blocking=True)

        outputs  = model(images)
        loss     = criterion(outputs, labels_d)
        total_loss += loss.item()

        _, preds = outputs.max(1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

    avg_loss = total_loss / len(loader)
    return np.array(all_labels), np.array(all_preds), avg_loss


# ─────────────────────────────────────────────────────────────
# IN BÁO CÁO VÀ LƯU METRICS
# ─────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred, classes, save_dir='models'):
    os.makedirs(save_dir, exist_ok=True)

    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted',
                           zero_division=0)
    rec  = recall_score(y_true, y_pred,    average='weighted',
                        zero_division=0)
    f1   = f1_score(y_true, y_pred,        average='weighted',
                    zero_division=0)

    print("\n" + "=" * 60)
    print("📊  KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH")
    print("=" * 60)
    print(f"  Accuracy  : {acc  * 100:.2f}%")
    print(f"  Precision : {prec * 100:.2f}%  (weighted avg)")
    print(f"  Recall    : {rec  * 100:.2f}%  (weighted avg)")
    print(f"  F1-Score  : {f1   * 100:.2f}%  (weighted avg)")
    print("=" * 60)

    # Chi tiết từng class
    report_str = classification_report(
        y_true, y_pred,
        target_names=classes,
        digits=4,
        zero_division=0,
    )
    print("\n📋  Per-class Report:\n")
    print(report_str)

    # Lưu report dạng dict
    report_dict = classification_report(
        y_true, y_pred,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    metrics_summary = {
        'accuracy':          round(acc,  4),
        'precision_weighted': round(prec, 4),
        'recall_weighted':    round(rec,  4),
        'f1_weighted':        round(f1,   4),
        'per_class':          report_dict,
    }
    out_path = os.path.join(save_dir, 'eval_metrics.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(metrics_summary, f, indent=2, ensure_ascii=False)
    print(f"\n  💾 Metrics saved → {out_path}")

    return metrics_summary


# ─────────────────────────────────────────────────────────────
# VẼ CONFUSION MATRIX
# ─────────────────────────────────────────────────────────────
def plot_confusion_matrix(y_true, y_pred, classes,
                          save_dir='models', max_display=40):
    os.makedirs(save_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)

    # Nếu quá nhiều class, chỉ hiển thị label số thứ tự
    n = len(classes)
    if n > max_display:
        xticklabels = [str(i) for i in range(n)]
        yticklabels = [str(i) for i in range(n)]
        annot = False
        note  = f"(label = index, {n} classes)"
    else:
        xticklabels = classes
        yticklabels = classes
        annot = True
        note  = ""

    fig_size = max(12, n // 3)
    fig, ax  = plt.subplots(figsize=(fig_size, fig_size * 0.85))

    sns.heatmap(
        cm, annot=annot, fmt='d',
        cmap='Blues',
        xticklabels=xticklabels,
        yticklabels=yticklabels,
        linewidths=0.3 if n <= max_display else 0,
        ax=ax,
    )
    ax.set_title(f'Confusion Matrix {note}', fontsize=14, pad=12)
    ax.set_xlabel('Predicted Label', fontsize=11)
    ax.set_ylabel('True Label',      fontsize=11)
    plt.xticks(rotation=45, ha='right', fontsize=max(5, 9 - n // 10))
    plt.yticks(rotation=0,             fontsize=max(5, 9 - n // 10))
    plt.tight_layout()

    out_path = os.path.join(save_dir, 'confusion_matrix.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  💾 Confusion matrix saved → {out_path}")
    return out_path


# ─────────────────────────────────────────────────────────────
# VẼ TRAINING CURVES
# ─────────────────────────────────────────────────────────────
def plot_training_curves(history_path='models/history.json',
                         save_dir='models'):
    os.makedirs(save_dir, exist_ok=True)

    if not os.path.exists(history_path):
        print(f"  ⚠️  Không tìm thấy {history_path}")
        return None

    with open(history_path) as f:
        h = json.load(f)

    epochs = range(1, len(h['train_loss']) + 1)
    warmup = next(
        (i for i, lr in enumerate(h.get('lr', []))
         if i > 0 and h['lr'][i] < h['lr'][i - 1] * 0.5),
        None
    )

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # ── Loss ────────────────────────────────────────────────
    axes[0].plot(epochs, h['train_loss'], 'b-o', ms=4, label='Train')
    axes[0].plot(epochs, h['val_loss'],   'r-o', ms=4, label='Validation')
    if warmup:
        axes[0].axvline(warmup, color='gray', linestyle='--',
                        alpha=0.6, label='Unfreeze')
    axes[0].set_title('Loss theo Epoch',     fontsize=12)
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
    axes[0].legend(); axes[0].grid(alpha=0.3)

    # ── Accuracy ─────────────────────────────────────────────
    axes[1].plot(epochs, h['train_acc'], 'b-o', ms=4, label='Train')
    axes[1].plot(epochs, h['val_acc'],   'r-o', ms=4, label='Validation')
    if warmup:
        axes[1].axvline(warmup, color='gray', linestyle='--',
                        alpha=0.6, label='Unfreeze')
    axes[1].set_title('Accuracy (%) theo Epoch', fontsize=12)
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Accuracy (%)')
    axes[1].legend(); axes[1].grid(alpha=0.3)

    # ── Learning Rate ─────────────────────────────────────────
    if h.get('lr'):
        axes[2].plot(epochs, h['lr'], 'g-o', ms=4)
        axes[2].set_title('Learning Rate theo Epoch', fontsize=12)
        axes[2].set_xlabel('Epoch'); axes[2].set_ylabel('LR')
        axes[2].set_yscale('log'); axes[2].grid(alpha=0.3)
    else:
        axes[2].axis('off')

    plt.suptitle('Training History', fontsize=14, y=1.02)
    plt.tight_layout()
    out_path = os.path.join(save_dir, 'training_curves.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  💾 Training curves saved → {out_path}")
    return out_path


# ─────────────────────────────────────────────────────────────
# HÀM ĐÁNH GIÁ TỔNG HỢP
# ─────────────────────────────────────────────────────────────
def evaluate_model(model, loader, classes, device,
                   save_dir='models',
                   history_path='models/history.json'):
    print("\n" + "=" * 60)
    print("🔍  BẮT ĐẦU ĐÁNH GIÁ MÔ HÌNH")
    print("=" * 60)

    y_true, y_pred, avg_loss = collect_predictions(model, loader, device)
    print(f"\n  Val Loss (avg): {avg_loss:.4f}")

    metrics  = compute_metrics(y_true, y_pred, classes, save_dir)
    cm_path  = plot_confusion_matrix(y_true, y_pred, classes, save_dir)
    cur_path = plot_training_curves(history_path, save_dir)

    return metrics, cm_path, cur_path


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from dataset import get_dataloaders
    from model   import build_model
    from predict import load_model

    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    _, test_loader, classes = get_dataloaders(
        train_dir="data/train",
        test_dir="data/test",
        batch_size=32,
    )

    model = load_model(
        checkpoint_path='models/best_model.pth',
        num_classes=len(classes),
        device=DEVICE,
    )

    evaluate_model(
        model, test_loader, classes, DEVICE,
        save_dir='models',
        history_path='models/history.json',
    )
