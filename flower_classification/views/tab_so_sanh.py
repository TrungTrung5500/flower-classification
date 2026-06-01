import streamlit as st
import plotly.graph_objects as go
from config import GREEN_DARK, GREEN_MID, GREEN_PALE, PLOTLY_LAYOUT

def render_tab_so_sanh(cmp_data, safe_img_func):
    if cmp_data is None:
        st.markdown("""
        <div class="alert alert-info">
          <span class="alert-icon">ℹ</span>
          <div>
            Chưa có dữ liệu so sánh.<br>
            Chạy: <code>python src/compare_models.py</code>
          </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        rows_sorted = sorted(cmp_data.items(), key=lambda x: -x[1]["best_val_acc"])
        best_v = rows_sorted[0][1]["best_val_acc"]

        st.markdown('<div class="sec-head">📋 Bảng so sánh</div>', unsafe_allow_html=True)

        # Custom HTML table
        trows = ""
        for rank, (name, v) in enumerate(rows_sorted, 1):
            is_ours  = "Ours" in name
            row_cls  = "ours" if is_ours else ""
            bar_w    = int((v["best_val_acc"] / best_v) * 100)
            acc_col  = GREEN_DARK if is_ours else "#aaa"
            name_tag = f'<strong style="color:{GREEN_DARK}">{name}</strong>' if is_ours else name
            
            trows += f"""
            <tr class="{row_cls}">
              <td><span class="rank-dot">{rank}</span></td>
              <td>{name_tag}</td>
              <td>
                <div style="display:flex;align-items:center;gap:.6rem">
                  <div style="flex:1;height:5px;background:#f0f0ea;border-radius:99px;overflow:hidden">
                    <div style="width:{bar_w}%;height:100%;background:{acc_col};border-radius:99px"></div>
                  </div>
                  <span class="cmp-acc-val">{v['best_val_acc']:.1f}%</span>
                </div>
              </td>
              <td style="color:#aaa">{v['final_val_acc']:.1f}%</td>
            </tr>"""

        st.markdown(f"""
        <table class="cmp-table">
          <thead>
            <tr>
              <th>#</th><th>Mô hình</th>
              <th>Best Val Accuracy</th><th>Final Accuracy</th>
            </tr>
          </thead>
          <tbody>{trows}</tbody>
        </table>
        """, unsafe_allow_html=True)

        # Bar chart
        st.markdown('<div class="sec-head">📊 Biểu đồ so sánh</div>', unsafe_allow_html=True)
        names_c  = [r[0] for r in rows_sorted]
        accs_c   = [r[1]["best_val_acc"] for r in rows_sorted]
        bar_c    = [GREEN_DARK if "Ours" in n else GREEN_PALE for n in names_c]
        txt_c    = ["#fff" if "Ours" in n else GREEN_DARK for n in names_c]
        
        fig_cmp  = go.Figure(go.Bar(
            x=accs_c, y=names_c, orientation="h",
            marker=dict(color=bar_c, line=dict(color=GREEN_MID, width=0.6)),
            text=[f"{a:.1f}%" for a in accs_c],
            textposition="inside",
            insidetextanchor="middle",
            textfont=dict(color=txt_c, size=11, family="Lato"),
        ))
        
        fig_cmp.update_layout(
            **PLOTLY_LAYOUT,
            height=max(260, len(rows_sorted)*55),
            xaxis=dict(range=[0, max(accs_c)+8], showgrid=True, gridcolor="#f0f0ea", color="#999"),
            yaxis=dict(autorange="reversed", color="#666", tickfont=dict(size=11)),
            bargap=0.35,
            title=dict(text="Best Validation Accuracy", font=dict(size=13, color="#333")),
        )
        st.plotly_chart(fig_cmp, use_container_width=True, config={"displayModeBar": False})

        # Insight
        our_rows = [(n,v) for n,v in rows_sorted if "Ours" in n]
        if our_rows:
            our_name, our_v = our_rows[0]
            our_rank = next(i+1 for i,(n,_) in enumerate(rows_sorted) if "Ours" in n)
            if our_rank == 1:
                st.markdown(f"""
                <div class="alert alert-ok">
                  <span class="alert-icon">✔</span>
                  <strong>{our_name}</strong> đạt accuracy cao nhất:
                  <strong>{our_v['best_val_acc']:.2f}%</strong> — vượt trội mọi baseline.
                </div>""", unsafe_allow_html=True)
            else:
                diff = rows_sorted[0][1]["best_val_acc"] - our_v["best_val_acc"]
                st.markdown(f"""
                <div class="alert alert-warn">
                  <span class="alert-icon">⚠</span>
                  Mô hình lai đạt <strong>{our_v['best_val_acc']:.2f}%</strong>
                  (hạng {our_rank}/{len(rows_sorted)}).
                  Kém mô hình tốt nhất {diff:.2f}%.
                </div>""", unsafe_allow_html=True)

        # Epoch curve image
        cmp_img = safe_img_func("models/comparison_chart.png")
        if cmp_img:
            st.markdown('<div class="sec-head">📈 Val Accuracy theo Epoch</div>', unsafe_allow_html=True)
            st.image(cmp_img, use_container_width=True)