"""
train.py
--------
Huấn luyện mô hình ResNet152 (timm) với:
  - Giai đoạn 1 (epoch 1-5)  : Freeze backbone, chỉ train head
  - Giai đoạn 2 (epoch 6-end): Unfreeze toàn bộ, fine-tune với lr phân tầng
  - AdamW optimizer
  - CosineAnnealingLR scheduler
  - Label Smoothing CrossEntropy
  - Gradient clipping
  - Lưu best model theo val_acc
"""

import os
import json
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────
# TRAIN 1 EPOCH
# ─────────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    total_loss = 0.0
    correct    = 0
    total      = 0

    loop = tqdm(loader, desc=f"  [Train] Epoch {epoch}", leave=False,
                ncols=90)
    for images, labels in loop:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()

        # Gradient clipping — tránh exploding gradient
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total   += labels.size(0)

        loop.set_postfix(
            loss=f"{loss.item():.4f}",
            acc=f"{100. * correct / total:.1f}%"
        )

    avg_loss = total_loss / len(loader)
    avg_acc  = 100. * correct / total
    return avg_loss, avg_acc


# ─────────────────────────────────────────────────────────────
# VALIDATE
# ─────────────────────────────────────────────────────────────
@torch.no_grad()
def validate(model, loader, criterion, device, epoch):
    model.eval()
    total_loss = 0.0
    correct    = 0
    total      = 0

    loop = tqdm(loader, desc=f"  [Val]   Epoch {epoch}", leave=False,
                ncols=90)
    for images, labels in loop:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss    = criterion(outputs, labels)

        total_loss += loss.item()
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total   += labels.size(0)

    avg_loss = total_loss / len(loader)
    avg_acc  = 100. * correct / total
    return avg_loss, avg_acc


# ─────────────────────────────────────────────────────────────
# HELPER — FREEZE / UNFREEZE
# ─────────────────────────────────────────────────────────────
def freeze_backbones(model):
    """Đóng băng toàn bộ mạng, chỉ mở khóa Classifier Head."""
    for param in model.parameters():
        param.requires_grad = False
        
    # Mở khóa phần head (lớp tuyến tính cuối cùng)
    for param in model.get_classifier().parameters():
        param.requires_grad = True
        
    trainable = sum(p.numel() for p in model.parameters()
                    if p.requires_grad)
    print(f"  🔒 Backbone frozen — trainable params: "
          f"{trainable/1e6:.2f}M")


def unfreeze_all(model):
    """Mở toàn bộ tham số để fine-tune."""
    for param in model.parameters():
        param.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters()
                    if p.requires_grad)
    print(f"  🔓 All unfrozen — trainable params: "
          f"{trainable/1e6:.2f}M")


# ─────────────────────────────────────────────────────────────
# HELPER — IN THÔNG TIN EPOCH
# ─────────────────────────────────────────────────────────────
def _print_epoch(epoch, total_epochs, tr_loss, tr_acc,
                 vl_loss, vl_acc, lr, is_best):
    tag = " ★ BEST" if is_best else ""
    print(f"  Epoch [{epoch:>3}/{total_epochs}] "
          f"LR={lr:.2e} | "
          f"Train Loss={tr_loss:.4f} Acc={tr_acc:.2f}% | "
          f"Val Loss={vl_loss:.4f} Acc={vl_acc:.2f}%"
          f"{tag}")


# ─────────────────────────────────────────────────────────────
# HÀM TRAIN CHÍNH — CÓ PROGRESSIVE FINE-TUNING
# ─────────────────────────────────────────────────────────────
def train(model, train_loader, val_loader, config: dict) -> dict:
    """
    config keys:
        device      : 'cuda' | 'cpu'
        epochs      : int  (tổng số epoch)
        warmup_epochs: int (số epoch freeze backbone, mặc định 5)
        lr_head     : float (lr cho head khi giai đoạn 1, mặc định 1e-3)
        lr_backbone : float (lr cho backbone khi giai đoạn 2, mặc định 1e-5)
        lr_head2    : float (lr cho head khi giai đoạn 2, mặc định 3e-4)
        save_path   : str   (đường dẫn lưu best model)
        save_history: str   (đường dẫn lưu history json)
        num_classes : int   (số lượng lớp)
    """
    device        = config['device']
    total_epochs  = config['epochs']
    warmup_epochs = config.get('warmup_epochs', 5)
    save_path     = config['save_path']
    save_history  = config.get('save_history', 'models/history.json')
    num_classes   = config['num_classes']

    os.makedirs(os.path.dirname(save_path),    exist_ok=True)
    os.makedirs(os.path.dirname(save_history), exist_ok=True)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    history  = {
        'train_loss': [], 'train_acc': [],
        'val_loss':   [], 'val_acc':   [],
        'lr': [],
    }
    best_acc = 0.0

    # ══════════════════════════════════════════════════════════
    # GIAI ĐOẠN 1: Freeze backbone — chỉ train head
    # ══════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print(f"GIAI ĐOẠN 1: Freeze backbone "
          f"(epoch 1 → {warmup_epochs})")
    print(f"{'='*60}")
    freeze_backbones(model)

    optimizer_1 = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.get('lr_head', 1e-3),
        weight_decay=1e-4,
    )
    scheduler_1 = CosineAnnealingLR(
        optimizer_1, T_max=warmup_epochs, eta_min=1e-5
    )

    for epoch in range(1, warmup_epochs + 1):
        current_lr = scheduler_1.get_last_lr()[0]

        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer_1, device, epoch)
        vl_loss, vl_acc = validate(
            model, val_loader, criterion, device, epoch)
        scheduler_1.step()

        is_best = vl_acc > best_acc
        if is_best:
            best_acc = vl_acc
            _save_checkpoint(model, optimizer_1, epoch, vl_acc, num_classes, save_path)

        _print_epoch(epoch, total_epochs, tr_loss, tr_acc,
                     vl_loss, vl_acc, current_lr, is_best)

        history['train_loss'].append(tr_loss)
        history['train_acc'].append(tr_acc)
        history['val_loss'].append(vl_loss)
        history['val_acc'].append(vl_acc)
        history['lr'].append(current_lr)

    # ══════════════════════════════════════════════════════════
    # GIAI ĐOẠN 2: Unfreeze toàn bộ — Fine-tune với lr phân tầng
    # ══════════════════════════════════════════════════════════
    remaining = total_epochs - warmup_epochs
    print(f"\n{'='*60}")
    print(f"GIAI ĐOẠN 2: Unfreeze toàn bộ — Fine-tune "
          f"(epoch {warmup_epochs+1} → {total_epochs})")
    print(f"{'='*60}")
    unfreeze_all(model)

    lr_backbone = config.get('lr_backbone', 1e-5)
    lr_head2    = config.get('lr_head2',    3e-4)

    # Lr phân tầng: Lấy riêng tham số của head và backbone
    head_params = list(model.get_classifier().parameters())
    head_ids = [id(p) for p in head_params]
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]

    optimizer_2 = AdamW([
        {'params': backbone_params, 'lr': lr_backbone},
        {'params': head_params,     'lr': lr_head2},
    ], weight_decay=1e-4)

    scheduler_2 = CosineAnnealingLR(
        optimizer_2, T_max=remaining, eta_min=1e-6
    )

    for epoch in range(warmup_epochs + 1, total_epochs + 1):
        current_lr = scheduler_2.get_last_lr()[0]

        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer_2, device, epoch)
        vl_loss, vl_acc = validate(
            model, val_loader, criterion, device, epoch)
        scheduler_2.step()

        is_best = vl_acc > best_acc
        if is_best:
            best_acc = vl_acc
            _save_checkpoint(model, optimizer_2, epoch, vl_acc, num_classes, save_path)

        _print_epoch(epoch, total_epochs, tr_loss, tr_acc,
                     vl_loss, vl_acc, current_lr, is_best)

        history['train_loss'].append(tr_loss)
        history['train_acc'].append(tr_acc)
        history['val_loss'].append(vl_loss)
        history['val_acc'].append(vl_acc)
        history['lr'].append(current_lr)

    # ── Lưu history ──────────────────────────────────────────
    with open(save_history, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"\n✅ History saved → {save_history}")
    print(f"🏆 Best Val Accuracy: {best_acc:.2f}%")
    return history


# ─────────────────────────────────────────────────────────────
# HELPER — LƯU CHECKPOINT
# ─────────────────────────────────────────────────────────────
def _save_checkpoint(model, optimizer, epoch, val_acc, num_classes, path):
    torch.save({
        'epoch':                epoch,
        'model_state_dict':     model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_acc':              val_acc,
        'num_classes':          num_classes,
    }, path)
    # Không in thêm dòng save ở đây để tránh nhiễu thanh tqdm, hàm _print_epoch đã có đánh dấu ★ BEST


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from dataset import get_dataloaders
    from model   import build_model

    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {DEVICE.upper()}")

    train_loader, val_loader, classes = get_dataloaders(
        train_dir="data/train",
        test_dir="data/test",
        batch_size=32,
    )
    
    # Lưu classes.json dùng cho việc load trên Web
    os.makedirs('models', exist_ok=True)
    with open('models/classes.json', 'w', encoding='utf-8') as f:
        json.dump(classes, f, ensure_ascii=False, indent=2)

    model = build_model(
        num_classes=len(classes),
        pretrained=True,
        device=DEVICE,
    )

    config = {
        'device':        DEVICE,
        'epochs':        30,
        'warmup_epochs': 5,
        'lr_head':       1e-3,
        'lr_backbone':   1e-5,
        'lr_head2':      3e-4,
        'save_path':     'models/best_model.pth',
        'save_history':  'models/history.json',
        'num_classes':   len(classes),
    }

    train(model, train_loader, val_loader, config)