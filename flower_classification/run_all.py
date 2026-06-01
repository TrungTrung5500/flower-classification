"""
run_all.py
----------
Chạy sau khi huấn luyện xong để lưu danh sách classes
vào models/classes.json (Web App cần file này để hiển thị nhãn).

Sử dụng:
    python run_all.py
    python run_all.py data/train data/test   (nếu thư mục khác mặc định)
"""

import os
import sys
import json
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from dataset import get_dataloaders

# ─────────────────────────────────────────────────────────────
# Đọc đường dẫn từ tham số dòng lệnh (tùy chọn)
# ─────────────────────────────────────────────────────────────
train_dir = sys.argv[1] if len(sys.argv) > 1 else "data/train"
test_dir  = sys.argv[2] if len(sys.argv) > 2 else "data/test"

print(f"Train dir : {train_dir}")
print(f"Test  dir : {test_dir}")

# ─────────────────────────────────────────────────────────────
# Lấy danh sách class
# ─────────────────────────────────────────────────────────────
_, _, classes = get_dataloaders(
    train_dir=train_dir,
    test_dir=test_dir,
    batch_size=1,
    num_workers=0,
)

# ─────────────────────────────────────────────────────────────
# Lưu classes.json
# ─────────────────────────────────────────────────────────────
os.makedirs("models", exist_ok=True)
out_path = "models/classes.json"

with open(out_path, "w", encoding="utf-8") as f:
    json.dump(classes, f, indent=2, ensure_ascii=False)

print(f"\n✅ Đã lưu {len(classes)} classes → {out_path}")
print(f"   Ví dụ: {classes[:5]} ...")

# ─────────────────────────────────────────────────────────────
# Xác nhận checkpoint tồn tại
# ─────────────────────────────────────────────────────────────
ckpt = "models/best_model.pth"
if os.path.exists(ckpt):
    ckpt_data = torch.load(ckpt, map_location='cpu')
    print(f"\n✅ Checkpoint found: {ckpt}")
    print(f"   Epoch    : {ckpt_data.get('epoch', '?')}")
    print(f"   Val Acc  : {ckpt_data.get('val_acc', 0):.2f}%")
    print(f"   Classes  : {ckpt_data.get('num_classes', len(classes))}")
else:
    print(f"\n⚠️  Chưa tìm thấy {ckpt}")
    print("   Hãy chạy: python src/train.py")

print("\n🚀 Sẵn sàng chạy web app:")
print("   streamlit run app.py")
