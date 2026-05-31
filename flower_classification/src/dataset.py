"""
dataset.py
----------
Xử lý dữ liệu, Data Augmentation và DataLoader
cho bài toán phân loại hoa.
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

# ─────────────────────────────────────────────────────────────
# CẤU HÌNH MẶC ĐỊNH
# ─────────────────────────────────────────────────────────────
IMG_SIZE    = 224
BATCH_SIZE  = 32
NUM_WORKERS = 4  # Giảm xuống 0 nếu chạy trên Windows


# ─────────────────────────────────────────────────────────────
# AUGMENTATION — TRAIN
# Áp dụng đầy đủ theo yêu cầu đề tài:
#   resize, chuẩn hóa, xoay, lật, chỉnh sáng,
#   blur, chỉnh màu sắc, noise (RandomErasing)
# ─────────────────────────────────────────────────────────────
train_transforms = transforms.Compose([
    # 1. Resize lớn hơn rồi crop ngẫu nhiên (tránh border artifact)
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomCrop(IMG_SIZE),

    # 2. Lật ngang & dọc
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.2),

    # 3. Xoay ngẫu nhiên
    transforms.RandomRotation(degrees=30),

    # 4. Chỉnh sáng, tương phản, độ bão hòa, màu sắc (hue)
    transforms.ColorJitter(
        brightness=0.3,
        contrast=0.3,
        saturation=0.3,
        hue=0.1
    ),

    # 5. Random grayscale (tăng robustness)
    transforms.RandomGrayscale(p=0.05),

    # 6. Blur (mô phỏng ảnh chụp bị mờ)
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),

    # 7. Chuyển sang Tensor
    transforms.ToTensor(),

    # 8. Chuẩn hóa pixel theo chuẩn ImageNet
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),

    # 9. RandomErasing — mô phỏng noise / vật che khuất
    transforms.RandomErasing(p=0.15, scale=(0.02, 0.15)),
])

# ─────────────────────────────────────────────────────────────
# AUGMENTATION — VALIDATION / TEST
# Chỉ resize + chuẩn hóa, không augment ngẫu nhiên
# ─────────────────────────────────────────────────────────────
val_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
])


# ─────────────────────────────────────────────────────────────
# CUSTOM DATASET
# ─────────────────────────────────────────────────────────────
class FlowerDataset(Dataset):
    """
    Dataset đọc ảnh từ thư mục theo cấu trúc:
        root_dir/
            class_1/  img1.jpg  img2.jpg ...
            class_2/  ...
    """

    def __init__(self, root_dir: str, transform=None):
        self.root_dir  = root_dir
        self.transform = transform

        # Lấy danh sách class (sắp xếp để index nhất quán)
        self.classes = sorted([
            d for d in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, d))
        ])
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

        # Thu thập tất cả (đường_dẫn_ảnh, nhãn)
        self.samples = []
        for cls in self.classes:
            cls_path = os.path.join(root_dir, cls)
            for img_name in os.listdir(cls_path):
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    self.samples.append((
                        os.path.join(cls_path, img_name),
                        self.class_to_idx[cls]
                    ))

        print(f"[Dataset] '{root_dir}' — "
              f"{len(self.samples)} ảnh | {len(self.classes)} lớp")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label


# ─────────────────────────────────────────────────────────────
# HÀM TIỆN ÍCH — TẠO DATALOADERS
# ─────────────────────────────────────────────────────────────
def get_dataloaders(train_dir: str,
                    test_dir: str,
                    batch_size: int = BATCH_SIZE,
                    num_workers: int = NUM_WORKERS):
    """
    Trả về (train_loader, test_loader, danh_sách_class)
    """
    train_dataset = FlowerDataset(train_dir, transform=train_transforms)
    test_dataset  = FlowerDataset(test_dir,  transform=val_transforms)

    # Đảm bảo 2 tập dùng cùng bộ class
    assert train_dataset.classes == test_dataset.classes, \
        "⚠️  Tập train và test có class khác nhau!"

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, test_loader, train_dataset.classes


# ─────────────────────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    train_dir = sys.argv[1] if len(sys.argv) > 1 else "data/train"
    test_dir  = sys.argv[2] if len(sys.argv) > 2 else "data/test"

    train_loader, test_loader, classes = get_dataloaders(train_dir, test_dir)
    images, labels = next(iter(train_loader))
    print(f"Batch shape : {images.shape}")   # (32, 3, 224, 224)
    print(f"Label shape : {labels.shape}")   # (32,)
    print(f"Classes     : {classes[:5]} ...")
