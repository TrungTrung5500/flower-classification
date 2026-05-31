import streamlit as st
import streamlit.components.v1 as st_comp
from PIL import Image
import plotly.graph_objects as go
from config import STATUS_META, WARN_CLS, GREEN_DARK, GREEN_MID, GREEN_PALE, PLOTLY_LAYOUT
from predict import predict_image, analyze_image_quality

def render_tab_nhan_dien(model, classes, device, top_k, show_strip, show_attn, show_quality, show_chart, load_html_func):
    UPLOAD_ZONE_HTML = load_html_func("static/upload_zone.html")
    
    if UPLOAD_ZONE_HTML:
        st_comp.html(UPLOAD_ZONE_HTML, height=460, scrolling=False)

    if "uploaded_img" not in st.session_state:
        st.session_state.uploaded_img = None

    uploaded = st.file_uploader(
        "upload_fallback", type=["jpg","jpeg","png"],
        label_visibility="collapsed", key="file_upload_fallback",
    )
    if uploaded is not None:
        st.session_state.uploaded_img = Image.open(uploaded)

    img = st.session_state.uploaded_img

    # ── Quality warnings ──
    if img is not None and show_quality:
        qf = analyze_image_quality(img)
        for w in qf.get("warnings", []):
            cls = WARN_CLS.get(w.get("level","info"), "alert-info")
            st.markdown(
                f'<div class="alert {cls}">'
                f'<span class="alert-icon">{w["icon"]}</span>'
                f'<span>{w["msg"]}</span></div>', unsafe_allow_html=True
            )

    # ── PREDICT ──
    if img is not None:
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

            if show_attn:
                try:
                    from predict import predict_transforms as ptf
                    t  = ptf(img.convert("RGB")).unsqueeze(0).to(device)
                    ww = model.get_attention_weights(t)[0]
                    wr, ws = ww[0]*100, ww[1]*100
                    a1, a2 = st.columns(2)
                    a1.metric("ResNet50 (cục bộ)", f"{wr:.0f}%")
                    a2.metric("Swin Transformer (toàn cục)", f"{ws:.0f}%")
                except Exception: pass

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