import streamlit as st

def render_tab_kien_truc():
    c_left, c_right = st.columns([1, 1], gap="large")

    with c_left:
        st.markdown('<div class="sec-head">🚀 Hướng dẫn chạy dự án</div>', unsafe_allow_html=True)
        steps = [
            ("1","Cài đặt môi trường","<code>pip install -r requirements.txt</code>"),
            ("2","Tải dataset Kaggle","<code>kaggle datasets download -d marquis03/flower-classification</code>"),
            ("3","Huấn luyện mô hình (2 giai đoạn tự động)","<code>python src/train.py</code>"),
            ("4","Lưu danh sách classes","<code>python run_all.py</code>"),
            ("5","Đánh giá: Accuracy / Precision / Recall / F1 / CM","<code>python src/evaluate.py</code>"),
            ("6","So sánh DenseNet-121, EfficientNet, ResNet đơn…","<code>python src/compare_models.py</code>"),
            ("7","Khởi động Web App","<code>streamlit run app.py</code> → <b>localhost:8501</b>"),
        ]
        for num, title, desc in steps:
            st.markdown(f"""
            <div class="step-card">
              <div class="step-num">{num}</div>
              <div class="step-body">
                <h4>{title}</h4><p>{desc}</p>
              </div>
            </div>""", unsafe_allow_html=True)

        st.markdown('<div class="sec-head">🛡 Edge Cases được xử lý</div>', unsafe_allow_html=True)
        cases = [
            ("🚫","Non-flower","Entropy cao + top-1 &lt; 25% → cảnh báo không phải hoa"),
            ("🌺","OOD Flower (Phượng, Mai…)","Top-1 25–55% + entropy &gt; 55% → thông báo hoa ngoài dataset"),
            ("💐","Mixed basket","|top1−top2| &lt; 12% + top3 &gt; 10% → phát hiện giỏ hoa"),
            ("🌫️","Blur / Dark / Overexposed","Laplacian variance &amp; brightness analysis trước dự đoán"),
            ("🎨","Anime / Drawn","Color diversity thấp + saturation cao + edge variance"),
        ]
        for icon, title, desc in cases:
            st.markdown(f"""
            <div class="step-card">
              <div class="step-num" style="font-size:1.1rem;background:transparent;
                border:1px solid #c3d9b8;color:#1a531f">{icon}</div>
              <div class="step-body"><h4>{title}</h4><p>{desc}</p></div>
            </div>""", unsafe_allow_html=True)

    with c_right:
        st.markdown('<div class="sec-head">🏗 Kiến trúc mô hình</div>', unsafe_allow_html=True)
        arch_blocks = [
            ("Input", ["Ảnh RGB 224×224", "→", "Normalize (ImageNet mean/std)"]),
            ("Nhánh CNN — ResNet50", ["ResNet50 backbone (pretrained)", "→", "Flatten (2048)", "→", "Linear→BN→GELU (512)"]),
            ("Nhánh Transformer — Swin-Tiny", ["Swin-Tiny patch4 window7", "→", "Global avg (768)", "→", "Linear→BN→GELU (512)"]),
            ("Attention Fusion", ["Concat (1024)", "→", "Gate→Softmax (w_r, w_s)", "→", "w_r·r + w_s·s (512)"]),
            ("Classifier Head", ["FC 512→256", "→", "BN→GELU→Dropout(0.4)", "→", "FC 256→N classes"]),
        ]
        for label, chips in arch_blocks:
            chips_html = "".join(
                f'<span class="arch-arrow">{c}</span>' if c == "→" else f'<span class="arch-chip">{c}</span>'
                for c in chips
            )
            st.markdown(f"""
            <div class="arch-box">
              <div class="arch-label">{label}</div>
              <div class="arch-chips">{chips_html}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown('<div class="sec-head">⚙ Progressive Fine-tuning</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="arch-box">
          <div class="arch-label">Giai đoạn 1 — Warm-up (epoch 1–5)</div>
          <div class="arch-chips">
            <span class="arch-chip">❄️ Backbone frozen</span>
            <span class="arch-arrow">·</span>
            <span class="arch-chip">LR = 1e-3</span>
            <span class="arch-arrow">·</span>
            <span class="arch-chip">Chỉ train head + projection</span>
          </div>
        </div>
        <div class="arch-box">
          <div class="arch-label">Giai đoạn 2 — Fine-tune (epoch 6–30)</div>
          <div class="arch-chips">
            <span class="arch-chip">🔓 Toàn bộ unfrozen</span>
            <span class="arch-arrow">·</span>
            <span class="arch-chip">Backbone LR = 1e-5</span>
            <span class="arch-arrow">·</span>
            <span class="arch-chip">Head LR = 3e-4</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="sec-head">🎨 Augmentation Pipeline</div>', unsafe_allow_html=True)
        augs = [
            ("Resize + RandomCrop",    "256→224 px"),
            ("Horizontal/Vertical Flip","p=0.5 / p=0.2"),
            ("Random Rotation",        "±30°"),
            ("ColorJitter",            "brightness · contrast · saturation · hue"),
            ("Gaussian Blur",          "σ ∈ [0.1, 2.0]"),
            ("Random Erasing",         "p=0.15  — noise / occlusion"),
            ("Normalize",              "ImageNet mean & std"),
        ]
        rows_aug = "".join(f"""
        <div style="display:flex;justify-content:space-between;
          padding:.42rem 0;border-bottom:1px solid #f0f0ea;font-size:.82rem">
          <span style="color:#333">{a}</span>
          <span style="color:#aaa">{p}</span>
        </div>""" for a, p in augs)
        st.markdown(f'<div class="arch-box">{rows_aug}</div>', unsafe_allow_html=True)