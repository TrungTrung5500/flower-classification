import streamlit as st

def render_sidebar_info(history, classes, model):
    st.markdown('<h1 class="page-title">Nhận Diện</h1>', unsafe_allow_html=True)

    # ── FLORA card ────────────────────────────────────────────
    best_acc = f"{max(history['val_acc']):.1f}%" if history else "—"
    n_classes = len(classes) if classes else "—"

    st.markdown(f"""
    <div class="info-card">
      <div class="info-card-header">
        <div class="info-card-icon">🌍</div>
        <span class="info-card-title">FLORA</span>
        <span class="info-card-badge">● LIVE</span>
      </div>
      <div class="info-card-flora">
        <div class="flora-thumb">🗺️</div>
        <div class="info-card-body">
          Bộ dữ liệu <strong>Flower Classification</strong> (Kaggle)
          gồm <strong>{n_classes} loài hoa</strong>. Mô hình chính
          <strong>ResNet152</strong> đạt
          <strong>{best_acc}</strong> val&nbsp;accuracy.
        </div>
      </div>
      <hr class="info-card-divider">
      <div style="font-size:.78rem;color:#888;margin-bottom:.6rem">
        Chọn khu vực để cải thiện kết quả nhận diện.
      </div>
      <button class="settings-btn">⚙ Cài đặt</button>
    </div>
    """, unsafe_allow_html=True)

    # ── Model status ──────────────────────────────────────────
    if model is None:
        st.markdown("""
        <div class="alert alert-warn">
          <span class="alert-icon">⚠</span>
          <div>
            <strong>Model chưa được load.</strong><br>
            Chạy <code>python src/train.py</code> rồi
            <code>python run_all.py</code> để huấn luyện và lưu checkpoint.
          </div>
        </div>
        """, unsafe_allow_html=True)

    # ── TRICK card ────────────────────────────────────────────
    st.markdown("""
    <div class="info-card">
      <div class="info-card-header">
        <div class="info-card-icon" style="background:#e07820">🔔</div>
        <span class="info-card-title">TRICK</span>
      </div>
      <div class="info-card-body">
        Nếu hoa <strong>không có trong dataset</strong>, hệ thống sẽ cảnh báo
        "<em>Hoa ngoài dataset</em>" và trả về loài gần nhất mà mô hình biết.<br><br>
        Ảnh <strong>mờ</strong>, <strong>tối</strong> hoặc <strong>anime/vẽ tay</strong> 
        cũng được phát hiện tự động.
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Quick settings ────────────────────────────────────────
    st.markdown("<div style='height:.5rem'></div>", unsafe_allow_html=True)
    st.markdown("**Cài đặt nhanh**")
    
    # Ép màu chữ cho các nút toggle hiển thị rõ ràng
    st.markdown("""
    <style>
    div[data-testid="stCheckbox"] p, 
    div[data-testid="stWidgetLabel"] p {
        color: #333333 !important; 
        font-weight: 500 !important;
    }
    </style>
    """, unsafe_allow_html=True)

    top_k        = st.slider("Top K kết quả", 3, 10, 5, label_visibility="collapsed")
    st.caption(f"Hiển thị top {top_k} kết quả")
    show_strip   = st.toggle("Ảnh minh hoạ loài", value=True)
    show_quality = st.toggle("Cảnh báo chất lượng ảnh", value=True)
    show_chart   = st.toggle("Biểu đồ xác suất", value=True)

    # Trả về các giá trị cài đặt để Tab 1 sử dụng
    return top_k, show_strip, show_quality, show_chart