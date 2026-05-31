# 🌸 Flower Recognition AI
> Ứng dụng mô hình học sâu trong nhận diện hoa  
> Kiến trúc lai **Swin Transformer + ResNet50** + Web App Streamlit

---

## 📁 Cấu trúc dự án

```
flower_classification/
│
├── data/
│   ├── train/          ← Dữ liệu huấn luyện (tải từ Kaggle)
│   └── test/           ← Dữ liệu kiểm tra
│
├── demo/               ← Ảnh mẫu để demo trên Web
│
├── models/             ← Model, history, metrics (tự sinh sau khi train)
│   ├── best_model.pth
│   ├── classes.json
│   ├── history.json
│   ├── eval_metrics.json
│   ├── confusion_matrix.png
│   ├── training_curves.png
│   ├── comparison_results.json
│   └── comparison_chart.png
│
├── src/
│   ├── dataset.py          ← Dataset + Augmentation + DataLoader
│   ├── model.py            ← Kiến trúc SwinResNetHybrid
│   ├── train.py            ← Huấn luyện (Progressive Fine-tuning)
│   ├── evaluate.py         ← Đánh giá (Acc/Prec/Recall/F1/CM)
│   ├── predict.py          ← Hàm dự đoán ảnh mới
│   └── compare_models.py   ← So sánh với DenseNet-121, EfficientNet
│
├── app.py              ← Web App Streamlit
├── run_all.py          ← Lưu classes.json sau khi train
├── requirements.txt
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
So sánh: DenseNet-121, EfficientNet-B0, EfficientNet-B4, ResNet50 đơn, Swin-Tiny đơn, Hybrid của đề tài.

### Bước 7 — Khởi động Web App
```bash
streamlit run app.py
```
Mở trình duyệt tại: **http://localhost:8501**

---

## 🏗️ Kiến trúc mô hình lai

```
Input (224×224×3)
    │
    ├─► ResNet50 backbone ──► Flatten (2048) ──► Proj (512)
    │                                                 │
    └─► Swin-Tiny backbone ──────────── (768) ──► Proj (512)
                                                       │
                              Attention Gate ◄─────────┘
                           (học w_resnet, w_swin động)
                                    │
                           w_r·r + w_s·s  →  (512)
                                    │
                          FC(512→256) → BN → GELU → Dropout
                                    │
                          FC(256→num_classes)  →  Logits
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
- **Swin Transformer:** https://arxiv.org/pdf/2103.14030
- **ResNet50:** https://arxiv.org/pdf/1512.03385
- **Hybrid Model:** https://arxiv.org/pdf/2604.09468
