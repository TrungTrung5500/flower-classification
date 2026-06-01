import streamlit as st
import streamlit.components.v1 as st_comp
from PIL import Image
import plotly.graph_objects as go
from config import STATUS_META, WARN_CLS, GREEN_DARK, GREEN_MID, GREEN_PALE, PLOTLY_LAYOUT
from predict import predict_image, analyze_image_quality

def render_tab_nhan_dien(model, classes, device, top_k, show_strip, show_quality, show_chart, load_html_func):
    
    # ── CSS ẢO THUẬT VÀ LÀM ĐẸP NÚT BẤM ──
    st.markdown("""
        <style>
        /* 1. Tàng hình khung Upload */
        div[data-testid="stFileUploader"] {
            position: relative !important; 
            z-index: 9999 !important;      
            margin-top: -330px !important; 
            height: 310px !important;
            opacity: 0 !important;         
        }
        section[data-testid="stFileUploadDropzone"] {
            height: 310px !important;
            width: 100% !important;
            padding: 0 !important;
            border: none !important;
            cursor: pointer !important;
        }
        /* 2. Làm đẹp nút "Chọn ảnh khác" cho đồng đều với UI */
        button[kind="secondary"] {
            border-radius: 8px !important; /* Bo góc giống nút Fullscreen */
            border: 1px solid #c8d6e5 !important;
            background-color: #f8fafc !important;
            color: #2e7d32 !important;
            font-weight: 600 !important;
            padding: 0.6rem !important;
            transition: all 0.2s ease-in-out !important;
            box-shadow: 0 1px 2px rgba(0,0,0,0.05) !important;
        }
        button[kind="secondary"]:hover {
            border-color: #2e7d32 !important;
            background-color: #e8f5e9 !important;
            transform: translateY(-2px) !important; /* Hiệu ứng nảy lên */
            box-shadow: 0 4px 6px rgba(0,0,0,0.1) !important;
        }
        </style>
    """, unsafe_allow_html=True)

    if "uploaded_img" not in st.session_state:
        st.session_state.uploaded_img = None

    # ========================================================
    # TRẠNG THÁI 1: CHƯA CÓ ẢNH -> HIỆN KHUNG KÉO THẢ TÀNG HÌNH
    # ========================================================
    if st.session_state.uploaded_img is None:
        
        UPLOAD_ZONE_HTML = load_html_func("static/upload_zone.html")
        if UPLOAD_ZONE_HTML:
            st_comp.html(UPLOAD_ZONE_HTML, height=310, scrolling=False)

        uploaded = st.file_uploader(
            "hidden_uploader", 
            type=["jpg", "jpeg", "png"],
            key="file_upload_fallback",
            label_visibility="collapsed" 
        )
        
        if uploaded is not None:
            st.session_state.uploaded_img = Image.open(uploaded)
            if hasattr(st, "rerun"):
                st.rerun()
            else:
                st.experimental_rerun()

    # ========================================================
    # TRẠNG THÁI 2: ĐÃ CÓ ẢNH -> HIỂN THỊ ẢNH VÀ CHẠY MODEL AI
    # ========================================================
    else:
        img = st.session_state.uploaded_img
        
        # --- HIỂN THỊ ẢNH VỪA TẢI LÊN ---
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            # SỬA LẠI TITLE CHO HỢP LÝ
            st.markdown("<h4 style='text-align: center; color: #2e7d32; margin-bottom: 15px;'>📸 Hình ảnh đã tải lên</h4>", unsafe_allow_html=True)
            
            st.image(img, use_container_width=True)
            
            # TẠO KHOẢNG CÁCH CHO NÚT KHỎI BỊ DÍNH VÀO ẢNH
            st.markdown("<div style='margin-top: 15px;'></div>", unsafe_allow_html=True)
            
            # Nút xóa ảnh (Đã được CSS làm đẹp ở trên)
            if st.button("🔄 Chọn một bức ảnh khác", use_container_width=True):
                st.session_state.uploaded_img = None
                if hasattr(st, "rerun"):
                    st.rerun()
                else:
                    st.experimental_rerun()
                    
        st.markdown("<br><hr>", unsafe_allow_html=True)

        # ── Quality warnings ──
        if show_quality:
            qf = analyze_image_quality(img)
            for w in qf.get("warnings", []):
                cls = WARN_CLS.get(w.get("level","info"), "alert-info")
                st.markdown(
                    f'<div class="alert {cls}">'
                    f'<span class="alert-icon">{w["icon"]}</span>'
                    f'<span>{w["msg"]}</span></div>', unsafe_allow_html=True
                )

        # ── PREDICT ──
        if model is None:
            st.markdown("""
            <div class="alert alert-warn">
              <span class="alert-icon">⚠</span>
              <div><strong>Model chưa được load!</strong> Hãy huấn luyện mô hình trước.</div>
            </div>""", unsafe_allow_html=True)
        else:
            with st.spinner("Đang phân tích ảnh…"):
                results, analysis, qflags = predict_image(model, img, classes, device, top_k=top_k)

            status = analysis["status"]
            ac, ai, at = STATUS_META.get(status, STATUS_META["ok"])

            st.markdown("""
            <div class="results-bar">
              <span class="results-title">Kết quả</span>
              <select class="results-select"><option>Loài</option></select>
              <button class="results-btn results-btn-share">Chia sẻ</button>
              <button class="results-btn results-btn-new" onclick="window.location.reload()">Yêu cầu mới</button>
            </div>""", unsafe_allow_html=True)

            if status != "ok":
                det = analysis.get("details","")
                aw  = [w for w in analysis.get("warnings",[]) if w.get("type") not in ("blur","dark","overexposed","low_contrast","anime")]
                for w in aw:
                    wc = WARN_CLS.get(w.get("level","info"),"alert-info")
                    st.markdown(
                        f'<div class="alert {wc}"><span class="alert-icon">{w["icon"]}</span>'
                        f'<span><strong>{w["msg"]}</strong>{(" — " + det) if det else ""}</span></div>',
                        unsafe_allow_html=True
                    )

            max_p = results[0][1] if results else 1.0
            for i, (name, prob) in enumerate(results):
                display  = name.replace("_"," ").title()
                pct      = int(prob * 100)
                bar_w    = int((prob / max_p) * 100)
                is_top   = i == 0
                is_correct_html = '<div><span class="correct-badge">✔ Đây là loài đúng</span></div>' if is_top else ""

                strip_html = ""
                if show_strip:
                    placeholders = ["🌸","🌺","🌻","🌼","🌷","🌹"]
                    thumbs = "".join(f'<div class="photo-strip-thumb">{placeholders[j % len(placeholders)]}</div>' for j in range(6))
                    strip_html = f'<div class="photo-strip">{thumbs}</div>'

                genus  = display.split()[0] if display else "—"
                family = "Asteraceae" if i % 2 == 0 else "Rosaceae"
                score_icon = "🌿" if is_top else "🍃"

                st.markdown(f"""
                <div class="result-item">
                  <div class="result-header">
                    <div class="result-score">
                      <div class="result-score-inner">
                        <div class="result-score-icon">{score_icon}</div>
                        <div class="result-score-pct">{pct}%</div>
                      </div>
                    </div>
                    <div class="result-name-block">
                      <div class="result-sci-name">{display}</div>
                      <div class="result-meta">
                        <div class="result-meta-group"><div class="result-meta-label">Tên thường gọi</div><div class="result-meta-val">{display}</div></div>
                        <div class="result-meta-group"><div class="result-meta-label">Chi</div><div class="result-meta-val"><em>{genus}</em></div></div>
                        <div class="result-meta-group"><div class="result-meta-label">Họ</div><div class="result-meta-val"><em>{family}</em></div></div>
                      </div>
                    </div>
                  </div>
                  <div class="conf-bar-wrap"><div class="conf-bar-fill" style="width:{bar_w}%"></div></div>
                  {is_correct_html}{strip_html}
                </div>""", unsafe_allow_html=True)

            if show_chart:
                names_d  = [r[0].replace("_"," ").title() for r in results]
                probs_d  = [r[1]*100 for r in results]
                bar_cols = [GREEN_DARK if i==0 else GREEN_PALE for i in range(len(results))]
                txt_cols = ["#fff" if i==0 else GREEN_DARK for i in range(len(results))]
                fig = go.Figure(go.Bar(
                    x=probs_d, y=names_d, orientation="h",
                    marker=dict(color=bar_cols, line=dict(color=GREEN_MID, width=0.6)),
                    text=[f"{p:.1f}%" for p in probs_d], textposition="inside", insidetextanchor="middle",
                    textfont=dict(color=txt_cols, size=11, family="Lato"),
                ))
                fig.update_layout(
                    **PLOTLY_LAYOUT, title=dict(text="Phân phối xác suất", font=dict(size=13, color="#333")),
                    xaxis=dict(range=[0, max(probs_d)+5], showgrid=True, gridcolor="#f0f0ea", color="#999"),
                    yaxis=dict(autorange="reversed", color="#666", tickfont=dict(size=11)),
                    height=max(220, len(results)*50), bargap=0.3,
                )
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})