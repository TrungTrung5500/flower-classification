# 🌸 Flower Recognition AI
> Ứng dụng mô hình học sâu trong nhận diện hoa  
> Kiến trúc lõi **ResNet152** + Web App Streamlit

---
## 🏆 Kết quả đánh giá & So sánh
- **ResNet152:** 94.90% 🥇
- **MobileNetV2:** 93.97% 🥈
- **ViT-Base:** 93.63% 🥉

---

## 📁 Cấu trúc dự án

```
flower_classification/
│
├── data/                   ← Dữ liệu huấn luyện và kiểm tra
├── demo/                   ← Ảnh mẫu để demo
├── models/                 ← Tệp trọng số và kết quả đánh giá
│
├── src/                    ← Nhóm mã nguồn huấn luyện AI
│   ├── compare_models.py
│   ├── dataset.py
│   ├── evaluate.py
│   ├── model.py
│   ├── predict.py
│   └── train.py
│
├── static/                 ← Nhóm tài nguyên Web (UI/UX)
│   ├── header.html
│   ├── modal_auth.html
│   ├── style.css
│   └── upload_zone.html
│
├── views/                  ← Nhóm các trang (tabs) của Web App
│   ├── sidebar_info.py
│   ├── tab_hieu_nang.py
│   ├── tab_kien_truc.py
│   ├── tab_nhan_dien.py
│   └── tab_so_sanh.py
│
├── app.py                  ← File khởi chạy chính của Web App (Streamlit)
├── config.py               ← Cấu hình các hằng số hệ thống
├── run_all.py              ← Script hỗ trợ (lưu classes)
├── requirements.txt        ← Danh sách thư viện cần thiết
└── README.md
```

---

## 🚀 Hướng dẫn chạy từ đầu đến cuối

### Bước 1 — Cài đặt môi trường
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

pip install -r requirements.txt
```

### Bước 2 — Tải dữ liệu từ Kaggle
```bash
pip install kaggle
# Đặt file ~/.kaggle/kaggle.json (lấy từ Kaggle → Account → API)
kaggle datasets download -d marquis03/flower-classification
unzip flower-classification.zip -d data/
```

### Bước 3 — Huấn luyện mô hình
```bash
python src/train.py
```
Quá trình gồm **2 giai đoạn**:
- **Giai đoạn 1 (epoch 1–5):** Freeze backbone, train projection + classifier với lr=1e-3
- **Giai đoạn 2 (epoch 6–30):** Unfreeze toàn bộ, fine-tune với lr phân tầng

### Bước 4 — Lưu classes và kiểm tra checkpoint
```bash
python run_all.py
```

### Bước 5 — Đánh giá mô hình (Accuracy / Precision / Recall / F1 / CM)
```bash
python src/evaluate.py
```

### Bước 6 — So sánh với các kiến trúc khác (tùy chọn, cần GPU)
```bash
python src/compare_models.py
```
So sánh: ResNet152, MobileNetV2, ViT-Base.

### Bước 7 — Khởi động Web App
```bash
streamlit run app.py
```
Mở trình duyệt tại: **http://localhost:8501**

---

## 🏗️ Kiến trúc mô hình chính

```
Input (224×224×3)
    │
    ├─► Data Augmentation (RandomResizedCrop, Flip, ColorJitter)
    │
    ├─► ResNet152 Backbone (Đóng băng GĐ1, Mở khóa GĐ2)
    │
    ├─► Global Average Pooling
    │
    └─► Classifier Head (Linear layer → Logits)
```

---

## 📊 Các chỉ số đánh giá

| Chỉ số | Mô tả |
|---|---|
| **Accuracy** | Tỷ lệ dự đoán đúng tổng thể |
| **Precision** | Trong các dự đoán là lớp X, bao nhiêu % đúng |
| **Recall** | Trong các mẫu thật là lớp X, bao nhiêu % được tìm thấy |
| **F1-Score** | Trung bình điều hòa của Precision và Recall |
| **Confusion Matrix** | Ma trận nhầm lẫn giữa các lớp |

---

## 🔧 Cấu hình mặc định

| Tham số | Giá trị |
|---|---|
| Image size | 224×224 |
| Batch size | 32 |
| Epochs | 30 (5 warm-up + 25 fine-tune) |
| Optimizer | AdamW |
| Scheduler | CosineAnnealingLR |
| Loss | CrossEntropy + Label Smoothing 0.1 |
| LR backbone (phase 2) | 1e-5 |
| LR head (phase 2) | 3e-4 |

---

## 📚 Tài liệu tham khảo

- **Dataset:** https://www.kaggle.com/datasets/marquis03/flower-classification
- **ResNet152:** https://arxiv.org/pdf/1512.03385
- **MobileNetV2:** https://arxiv.org/abs/1801.04381
- **Vision Transformer (ViT):** https://arxiv.org/abs/2010.11929
