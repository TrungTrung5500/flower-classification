import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from config import GREEN_DARK, GREEN_MID, GREEN_LIGHT, GREEN_PALE, PLOTLY_LAYOUT

def render_tab_hieu_nang(history, metrics, safe_img_func):
    if history is None and metrics is None:
        st.markdown("""
        <div class="alert alert-warn">
          <span class="alert-icon">⚠</span>
          <div>
            Chưa có dữ liệu huấn luyện.<br>
            Chạy <code>python src/train.py</code> rồi
            <code>python src/evaluate.py</code>.
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # ── Metric tiles ──────────────────────────────────
        acc  = (metrics.get("accuracy",0)*100)           if metrics else max(history.get("val_acc",[0]))
        prec = (metrics.get("precision_weighted",0)*100) if metrics else 0.0
        rec  = (metrics.get("recall_weighted",0)*100)    if metrics else 0.0
        f1   = (metrics.get("f1_weighted",0)*100)        if metrics else 0.0
        ep   = len(history.get("train_loss",[])) if history else 0

        st.markdown(f"""
        <div class="metrics-grid">
          <div class="metric-card">
            <div class="metric-val">{acc:.1f}%</div>
            <div class="metric-name">Accuracy</div>
          </div>
          <div class="metric-card">
            <div class="metric-val">{prec:.1f}%</div>
            <div class="metric-name">Precision</div>
          </div>
          <div class="metric-card">
            <div class="metric-val">{rec:.1f}%</div>
            <div class="metric-name">Recall</div>
          </div>
          <div class="metric-card">
            <div class="metric-val">{f1:.1f}%</div>
            <div class="metric-name">F1-Score</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # ── Training curves ───────────────────────────────
        if history:
            st.markdown('<div class="sec-head">📈 Training Curves</div>', unsafe_allow_html=True)
            epochs = list(range(1, len(history["train_loss"])+1))
            warmup = history.get("warmup_epochs", 5)

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=epochs, y=history["train_loss"], name="Train Loss",
                line=dict(color=GREEN_DARK, width=2), yaxis="y1"))
            fig.add_trace(go.Scatter(
                x=epochs, y=history["val_loss"], name="Val Loss",
                line=dict(color=GREEN_MID, width=2, dash="dot"), yaxis="y1"))
            fig.add_trace(go.Scatter(
                x=epochs, y=history["train_acc"], name="Train Acc",
                line=dict(color="#2563eb", width=2), yaxis="y2"))
            fig.add_trace(go.Scatter(
                x=epochs, y=history["val_acc"], name="Val Acc",
                line=dict(color="#60a5fa", width=2, dash="dot"), yaxis="y2"))
            
            if warmup and warmup < len(epochs):
                fig.add_vline(x=warmup+0.5, line_dash="dash",
                              line_color="#aaa", opacity=0.7,
                              annotation_text="Unfreeze",
                              annotation_font_color="#aaa")
            fig.update_layout(
                **PLOTLY_LAYOUT,
                height=380,
                xaxis=dict(title="Epoch", showgrid=True, gridcolor="#f0f0ea", color="#999"),
                yaxis=dict(title="Loss", showgrid=True, gridcolor="#f0f0ea", color="#999"),
                yaxis2=dict(title="Accuracy (%)", overlaying="y", side="right", showgrid=False, color="#2563eb"),
                legend=dict(bgcolor="rgba(0,0,0,0)", x=0.01, y=0.99, font=dict(color="#666")),
                hovermode="x unified",
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

            if history.get("lr"):
                fig_lr = go.Figure(go.Scatter(
                    x=epochs, y=history["lr"],
                    line=dict(color=GREEN_LIGHT, width=2),
                    fill="tozeroy", fillcolor="rgba(232, 242, 232, 0.5)",
                ))
                fig_lr.update_layout(
                    **PLOTLY_LAYOUT,
                    title=dict(text="Learning Rate Schedule", font=dict(size=13, color="#333")),
                    height=220,
                    xaxis=dict(title="Epoch", showgrid=True, gridcolor="#f0f0ea", color="#999"),
                    yaxis=dict(title="LR", type="log", showgrid=True, gridcolor="#f0f0ea", color="#999"),
                )
                st.plotly_chart(fig_lr, use_container_width=True, config={"displayModeBar": False})

        # ── Per-class F1 ──────────────────────────────────
        if metrics and metrics.get("per_class"):
            st.markdown('<div class="sec-head">🔬 Chi tiết từng lớp</div>', unsafe_allow_html=True)
            rows = []
            for cname, vals in metrics["per_class"].items():
                if cname in ("accuracy","macro avg","weighted avg"):
                    continue
                rows.append({
                    "Lớp":       cname.replace("_"," ").title(),
                    "Precision": round(vals.get("precision",0)*100, 1),
                    "Recall":    round(vals.get("recall",0)*100, 1),
                    "F1-Score":  round(vals.get("f1-score",0)*100, 1),
                    "Số mẫu":    int(vals.get("support",0)),
                })
            df = pd.DataFrame(rows).sort_values("F1-Score", ascending=False)

            fig_cls = go.Figure(go.Bar(
                x=df["Lớp"].head(30),
                y=df["F1-Score"].head(30),
                marker=dict(
                    color=df["F1-Score"].head(30),
                    colorscale=[[0,GREEN_PALE],[0.5,GREEN_MID],[1,GREEN_DARK]],
                    line=dict(color="#fff", width=0.5),
                ),
                text=df["F1-Score"].head(30).map(lambda v: f"{v:.0f}%"),
                textposition="outside",
                textfont=dict(color="#666", size=10),
            ))
            fig_cls.update_layout(
                **PLOTLY_LAYOUT,
                height=380,
                xaxis=dict(tickangle=-45, showgrid=False, color="#999", tickfont=dict(size=9)),
                yaxis=dict(showgrid=True, gridcolor="#f0f0ea", color="#999", title="F1-Score (%)"),
                bargap=0.3,
                title=dict(text="F1-Score từng lớp (Top 30)", font=dict(size=13, color="#333")),
            )
            st.plotly_chart(fig_cls, use_container_width=True, config={"displayModeBar": False})

            with st.expander("Xem bảng chi tiết đầy đủ"):
                st.dataframe(
                    df.style.background_gradient(
                        subset=["Precision","Recall","F1-Score"],
                        cmap="Greens",
                    ).format({"Precision":"{:.1f}","Recall":"{:.1f}", "F1-Score":"{:.1f}"}),
                    use_container_width=True, height=380,
                )

        # ── Confusion Matrix ──────────────────────────────
        # Gọi qua tham số safe_img_func thay vì gọi trực tiếp
        cm_img = safe_img_func("models/confusion_matrix.png")
        if cm_img:
            st.markdown('<div class="sec-head">🔢 Confusion Matrix</div>', unsafe_allow_html=True)
            st.image(cm_img, use_container_width=True)