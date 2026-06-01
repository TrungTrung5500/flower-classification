"""
model.py
--------
Kiến trúc mô hình:
    Mô hình chính: ResNet152
    Mô hình so sánh (Baseline): MobileNetV2, ViT-Base

Sử dụng thư viện `timm` (PyTorch Image Models) để khởi tạo nhanh 
và load pre-trained weights một cách đồng nhất.
"""

import torch
import torch.nn as nn
import timm

# ─────────────────────────────────────────────────────────────
# BASELINE MODELS (dùng để so sánh)
# ─────────────────────────────────────────────────────────────
def build_baseline(model_name: str,
                   num_classes: int,
                   pretrained: bool = True,
                   device: str = 'cpu') -> nn.Module:
    """
    Xây dựng các mô hình baseline để so sánh thông qua thư viện timm.
    Hỗ trợ: mobilenetv2_100, vit_base_patch16_224, v.v.
    """
    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes,
    )
    return model.to(device)


# ─────────────────────────────────────────────────────────────
# FACTORY FUNCTION - MÔ HÌNH CHÍNH (OURS)
# ─────────────────────────────────────────────────────────────
def build_model(num_classes: int,
                pretrained: bool = True,
                device: str = 'cpu') -> nn.Module:
    """
    Tạo mô hình chính của đề tài (ResNet152) và in thông tin tham số.
    """
    # Khởi tạo trực tiếp ResNet152 từ timm
    model = timm.create_model(
        'resnet152', 
        pretrained=pretrained, 
        num_classes=num_classes
    )
    model = model.to(device)

    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] ResNet152 | "
          f"Total params: {total/1e6:.2f}M | "
          f"Trainable: {trainable/1e6:.2f}M | "
          f"Device: {device}")
    return model


# ─────────────────────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Test khởi tạo mô hình chính
    model  = build_model(num_classes=10, pretrained=False, device=device)

    dummy  = torch.randn(2, 3, 224, 224).to(device)
    out    = model(dummy)
    print(f"Input  shape: {dummy.shape}")
    print(f"Output shape: {out.shape}")   # Mong đợi: (2, 10)