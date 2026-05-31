"""
compare_models.py
-----------------
Huấn luyện nhanh và so sánh hiệu quả các kiến trúc:
    1. DenseNet-121
    2. EfficientNet-B0
    3. EfficientNet-B4
    4. ResNet50 (đơn)
    5. Swin-Tiny (đơn)
    6. SwinResNetHybrid (mô hình của đề tài)

Kết quả lưu vào:
    models/comparison_results.json
    models/comparison_chart.png
"""

import os
import sys
import json
import copy

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from dataset import get_dataloaders
from model   import build_model, build_baseline


# ─────────────────────────────────────────────────────────────
# TRAIN NHANH (dùng cho so sánh — ít epoch hơn)
# ─────────────────────────────────────────────────────────────
def quick_train(model, train_loader, val_loader,
                device, epochs=15, lr=3e-4, model_name="model"):
    """
    Huấn luyện nhanh (không có progressive fine-tuning).
    Dùng cho các baseline để so sánh công bằng.
    """
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_val_acc  = 0.0
    history_acc   = []

    for epoch in range(1, epochs + 1):
        # ── Train ─────────────────────────────────────────────
        model.train()
        correct, total = 0, 0
        for images, labels in tqdm(
            train_loader,
            desc=f"  [{model_name}] Train {epoch}/{epochs}",
            leave=False, ncols=80
        ):
            images  = images.to(device, non_blocking=True)
            labels  = labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss    = criterion(model(images), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            _, pred = model(images).detach().max(1)
            correct += pred.eq(labels).sum().item()
            total   += labels.size(0)
        scheduler.step()

        # ── Validate ──────────────────────────────────────────
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                _, pred = model(images).max(1)
                val_correct += pred.eq(labels).sum().item()
                val_total   += labels.size(0)

        val_acc = 100. * val_correct / val_total
        history_acc.append(val_acc)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
        print(f"  [{model_name}] Epoch {epoch:>2}/{epochs} | "
              f"Val Acc={val_acc:.2f}%")

    return best_val_acc, history_acc


# ─────────────────────────────────────────────────────────────
# HÀM CHÍNH — CHẠY SO SÁNH
# ─────────────────────────────────────────────────────────────
def run_comparison(train_dir='data/train',
                   test_dir='data/test',
                   batch_size=32,
                   epochs=15,
                   save_dir='models'):
    os.makedirs(save_dir, exist_ok=True)
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {DEVICE.upper()}")

    train_loader, val_loader, classes = get_dataloaders(
        train_dir, test_dir, batch_size=batch_size
    )
    NUM_CLASSES = len(classes)

    # ── Danh sách mô hình so sánh ─────────────────────────────
    # Mỗi entry: (tên hiển thị, timm_model_name hoặc None)
    # None = dùng SwinResNetHybrid của đề tài
    model_configs = [
        ("DenseNet-121",          "densenet121"),
        ("EfficientNet-B0",       "efficientnet_b0"),
        ("EfficientNet-B4",       "efficientnet_b4"),
        ("ResNet50 (only)",       "resnet50"),
        ("Swin-Tiny (only)",      "swin_tiny_patch4_window7_224"),
        ("Swin+ResNet50 (Ours)",  None),   # ← mô hình của đề tài
    ]

    results   = {}
    all_hists = {}

    for display_name, timm_name in model_configs:
        print(f"\n{'='*60}")
        print(f"🔵  Training: {display_name}")
        print(f"{'='*60}")

        if timm_name is None:
            # Dùng mô hình hybrid của đề tài
            model = build_model(
                num_classes=NUM_CLASSES,
                pretrained=True,
                device=DEVICE,
            )
        else:
            model = build_baseline(
                model_name=timm_name,
                num_classes=NUM_CLASSES,
                pretrained=True,
                device=DEVICE,
            )

        best_acc, hist = quick_train(
            model, train_loader, val_loader,
            device=DEVICE,
            epochs=epochs,
            lr=3e-4,
            model_name=display_name,
        )

        results[display_name]   = {
            'best_val_acc':   round(best_acc, 2),
            'final_val_acc':  round(hist[-1], 2),
        }
        all_hists[display_name] = hist
        print(f"  ✅  {display_name} — Best: {best_acc:.2f}%")

        # Giải phóng VRAM
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ── Lưu kết quả JSON ──────────────────────────────────────
    json_path = os.path.join(save_dir, 'comparison_results.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n💾 Saved comparison results → {json_path}")

    # ── Vẽ biểu đồ so sánh ────────────────────────────────────
    _plot_comparison(results, all_hists, epochs, save_dir)

    # ── In bảng tổng kết ──────────────────────────────────────
    print("\n" + "=" * 55)
    print(f"{'Mô hình':<30} {'Best Val Acc':>12} {'Final Val Acc':>13}")
    print("=" * 55)
    sorted_res = sorted(results.items(),
                        key=lambda x: -x[1]['best_val_acc'])
    for name, r in sorted_res:
        marker = " ← OUR MODEL" if "Ours" in name else ""
        print(f"  {name:<28} {r['best_val_acc']:>10.2f}%"
              f" {r['final_val_acc']:>12.2f}%{marker}")
    print("=" * 55)

    return results


# ─────────────────────────────────────────────────────────────
# VẼ BIỂU ĐỒ SO SÁNH
# ─────────────────────────────────────────────────────────────
def _plot_comparison(results, all_hists, epochs, save_dir):
    names    = list(results.keys())
    best_acc = [results[n]['best_val_acc'] for n in names]
    colors   = ['#FF6B9D' if 'Ours' in n else '#7B9CFF' for n in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # ── Bar chart — Best Val Accuracy ─────────────────────────
    bars = ax1.barh(names, best_acc, color=colors, edgecolor='white',
                    linewidth=0.8)
    ax1.set_xlabel('Best Val Accuracy (%)', fontsize=11)
    ax1.set_title('So sánh Best Validation Accuracy', fontsize=13)
    ax1.set_xlim(0, max(best_acc) + 10)
    for bar, acc in zip(bars, best_acc):
        ax1.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                 f'{acc:.2f}%', va='center', fontsize=9)
    ax1.grid(axis='x', alpha=0.3)

    # ── Line chart — Val Accuracy theo epoch ──────────────────
    ep = range(1, epochs + 1)
    for name, hist in all_hists.items():
        lw    = 2.5 if 'Ours' in name else 1.2
        ls    = '-'  if 'Ours' in name else '--'
        color = '#FF6B9D' if 'Ours' in name else None
        ax2.plot(ep, hist[:epochs], label=name,
                 linewidth=lw, linestyle=ls, color=color)
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('Val Accuracy (%)', fontsize=11)
    ax2.set_title('Validation Accuracy theo Epoch', fontsize=13)
    ax2.legend(fontsize=8, loc='lower right')
    ax2.grid(alpha=0.3)

    plt.suptitle('Kết quả so sánh các kiến trúc mô hình',
                 fontsize=14, y=1.01)
    plt.tight_layout()
    out_path = os.path.join(save_dir, 'comparison_chart.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"💾 Comparison chart saved → {out_path}")


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_comparison(
        train_dir='data/train',
        test_dir='data/test',
        batch_size=32,
        epochs=15,
        save_dir='models',
    )
