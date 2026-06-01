# config.py

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Lato", color="#666666", size=12),
    margin=dict(l=8, r=8, t=40, b=8),
    hoverlabel=dict(bgcolor="#fff", font_color="#333", bordercolor="#e0e0d8"),
)

GREEN_DARK  = "#1a531f"
GREEN_MID   = "#3a7d44"
GREEN_LIGHT = "#5aaa3b"
GREEN_PALE  = "#e8f2e8"

STATUS_META = {
    "ok":           ("alert-ok",    "✔",  "Nhận diện tốt"),
    "uncertain":    ("alert-warn",  "⚠",  "Không chắc chắn"),
    "ood_flower":   ("alert-warn",  "🌺", "Hoa ngoài dataset"),
    "non_flower":   ("alert-error", "✕",  "Không phải hoa"),
    "mixed":        ("alert-info",  "💐", "Nhiều loại hoa"),
    "poor_quality": ("alert-error", "✕",  "Ảnh chất lượng thấp"),
}

WARN_CLS = {"error": "alert-error", "warning": "alert-warn", "info": "alert-info"}

INSTRUCTION_STEPS = [
    ("1", "Cài đặt môi trường", "<code>pip install -r requirements.txt</code>"),
    ("2", "Tải dataset Kaggle", "<code>kaggle datasets download -d marquis03/flower-classification</code>"),
    ("3", "Huấn luyện mô hình (2 giai đoạn tự động)", "<code>python src/train.py</code>"),
    ("4", "Lưu danh sách classes", "<code>python run_all.py</code>"),
    ("5", "Đánh giá: Accuracy / Precision / Recall / F1 / CM", "<code>python src/evaluate.py</code>"),
    ("6", "So sánh DenseNet-121, EfficientNet, ResNet đơn…", "<code>python src/compare_models.py</code>"),
    ("7", "Khởi động Web App", "<code>streamlit run app.py</code> → <b>localhost:8501</b>"),
]

EDGE_CASES = [
    ("🚫", "Non-flower", "Entropy cao + top-1 &lt; 25% → cảnh báo không phải hoa"),
    ("🌺", "OOD Flower (Phượng, Mai…)", "Top-1 25–55% + entropy &gt; 55% → thông báo hoa ngoài dataset"),
    ("💐", "Mixed basket", "|top1−top2| &lt; 12% + top3 &gt; 10% → phát hiện giỏ hoa"),
    ("🌫️", "Blur / Dark / Overexposed", "Laplacian variance &amp; brightness analysis trước dự đoán"),
    ("🎨", "Anime / Drawn", "Color diversity thấp + saturation cao + edge variance"),
]

ARCH_BLOCKS = [
    ("Input", ["Ảnh RGB 224×224", "→", "Normalize (ImageNet mean/std)"]),
    ("Nhánh CNN — ResNet50", ["ResNet50 backbone (pretrained)", "→", "Flatten (2048)", "→", "Linear→BN→GELU (512)"]),
    ("Nhánh Transformer — Swin-Tiny", ["Swin-Tiny patch4 window7", "→", "Global avg (768)", "→", "Linear→BN→GELU (512)"]),
    ("Attention Fusion", ["Concat (1024)", "→", "Gate→Softmax (w_r, w_s)", "→", "w_r·r + w_s·s (512)"]),
    ("Classifier Head", ["FC 512→256", "→", "BN→GELU→Dropout(0.4)", "→", "FC 256→N classes"]),
]

AUGMENTATIONS = [
    ("Resize + RandomCrop",    "256→224 px"),
    ("Horizontal/Vertical Flip","p=0.5 / p=0.2"),
    ("Random Rotation",        "±30°"),
    ("ColorJitter",            "brightness · contrast · saturation · hue"),
    ("Gaussian Blur",          "σ ∈ [0.1, 2.0]"),
    ("Random Erasing",         "p=0.15  — noise / occlusion"),
    ("Normalize",              "ImageNet mean & std"),
]