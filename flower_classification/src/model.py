"""
model.py
--------
Kiến trúc mô hình lai (Hybrid):
    Nhánh 1 : ResNet50        — đặc trưng CỤC BỘ  (CNN)
    Nhánh 2 : Swin Transformer — đặc trưng TOÀN CỤC
    Fusion  : Attention-based weighted fusion
    Head    : Fully-connected classifier

Tham khảo:
    Swin  → https://arxiv.org/pdf/2103.14030
    ResNet→ https://arxiv.org/pdf/1512.03385
    Hybrid→ https://arxiv.org/pdf/2604.09468
"""

import torch
import torch.nn as nn
import timm


# ─────────────────────────────────────────────────────────────
# MÔ HÌNH LAI CHÍNH
# ─────────────────────────────────────────────────────────────
class SwinResNetHybrid(nn.Module):
    """
    Hybrid model kết hợp ResNet50 và Swin Transformer.

    Luồng dữ liệu:
        Input (B,3,224,224)
            │
            ├──► ResNet50 backbone ──► (B, 2048) ──► resnet_proj ──► (B, 512)
            │                                                             │
            └──► Swin Transformer  ──► (B,  768) ──► swin_proj   ──► (B, 512)
                                                                          │
                                                          Attention Fusion (B, 512)
                                                                          │
                                                              Classifier ──► (B, num_classes)
    """

    def __init__(self, num_classes: int, pretrained: bool = True):
        super().__init__()
        self.num_classes = num_classes

        # ── Nhánh 1: ResNet50 ───────────────────────────────────────
        resnet = timm.create_model('resnet50', pretrained=pretrained)
        # Bỏ lớp FC cuối, giữ phần feature extraction
        self.resnet_backbone = nn.Sequential(*list(resnet.children())[:-1])
        resnet_out_dim = 2048

        # ── Nhánh 2: Swin Transformer Tiny ──────────────────────────
        self.swin_backbone = timm.create_model(
            'swin_tiny_patch4_window7_224',
            pretrained=pretrained,
            num_classes=0,   # Bỏ classification head, chỉ lấy features
        )
        swin_out_dim = self.swin_backbone.num_features  # 768

        # ── Projection layers — đưa 2 nhánh về cùng chiều 512 ──────
        fusion_dim = 512

        self.resnet_proj = nn.Sequential(
            nn.Linear(resnet_out_dim, fusion_dim),
            nn.BatchNorm1d(fusion_dim),
            nn.GELU(),
            nn.Dropout(p=0.3),
        )
        self.swin_proj = nn.Sequential(
            nn.Linear(swin_out_dim, fusion_dim),
            nn.BatchNorm1d(fusion_dim),
            nn.GELU(),
            nn.Dropout(p=0.3),
        )

        # ── Attention-based Fusion ───────────────────────────────────
        # Học trọng số động cho từng nhánh dựa trên nội dung ảnh
        self.attention_gate = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.Tanh(),
            nn.Linear(fusion_dim, 2),
            nn.Softmax(dim=1),           # w_resnet + w_swin = 1
        )

        # ── Classifier head ──────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(p=0.4),
            nn.Linear(256, num_classes),
        )

        # Lưu fusion_dim để dùng bên ngoài
        self.fusion_dim = fusion_dim

    # ── Forward pass ────────────────────────────────────────────────
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Nhánh ResNet50 — đặc trưng cục bộ
        r = self.resnet_backbone(x)          # (B, 2048, 1, 1)
        r = r.flatten(1)                     # (B, 2048)
        r = self.resnet_proj(r)              # (B, 512)

        # Nhánh Swin — đặc trưng toàn cục
        s = self.swin_backbone(x)            # (B, 768)
        s = self.swin_proj(s)               # (B, 512)

        # Attention Fusion — tính trọng số động
        concat   = torch.cat([r, s], dim=1) # (B, 1024)
        weights  = self.attention_gate(concat)  # (B, 2)
        w_r = weights[:, 0:1]               # trọng số nhánh ResNet
        w_s = weights[:, 1:2]               # trọng số nhánh Swin
        fused = w_r * r + w_s * s           # (B, 512)

        # Phân loại
        out = self.classifier(fused)        # (B, num_classes)
        return out

    def get_attention_weights(self, x: torch.Tensor):
        """Trả về trọng số attention để phân tích/visualize."""
        with torch.no_grad():
            r = self.resnet_backbone(x).flatten(1)
            r = self.resnet_proj(r)
            s = self.swin_backbone(x)
            s = self.swin_proj(s)
            concat  = torch.cat([r, s], dim=1)
            weights = self.attention_gate(concat)
        return weights.cpu().numpy()   # shape (B, 2): [w_resnet, w_swin]


# ─────────────────────────────────────────────────────────────
# BASELINE MODELS (dùng để so sánh)
# ─────────────────────────────────────────────────────────────
def build_baseline(model_name: str,
                   num_classes: int,
                   pretrained: bool = True,
                   device: str = 'cpu') -> nn.Module:
    """
    Xây dựng các mô hình baseline để so sánh:
        densenet121, efficientnet_b0, efficientnet_b4,
        resnet50, swin_tiny_patch4_window7_224
    """
    model = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes,
    )
    return model.to(device)


# ─────────────────────────────────────────────────────────────
# FACTORY FUNCTION
# ─────────────────────────────────────────────────────────────
def build_model(num_classes: int,
                pretrained: bool = True,
                device: str = 'cpu') -> SwinResNetHybrid:
    """Tạo mô hình hybrid và in thông tin tham số."""
    model = SwinResNetHybrid(num_classes=num_classes, pretrained=pretrained)
    model = model.to(device)

    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] SwinResNetHybrid | "
          f"Total params: {total/1e6:.2f}M | "
          f"Trainable: {trainable/1e6:.2f}M | "
          f"Device: {device}")
    return model


# ─────────────────────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model  = build_model(num_classes=10, pretrained=False, device=device)

    dummy  = torch.randn(2, 3, 224, 224).to(device)
    out    = model(dummy)
    print(f"Input  shape: {dummy.shape}")
    print(f"Output shape: {out.shape}")   # (2, 10)

    weights = model.get_attention_weights(dummy)
    print(f"Attention weights (ResNet / Swin): {weights}")
