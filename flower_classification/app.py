"""
app.py  —  Flower Recognition AI  (PlantNet-style UI)
"""
import os, sys, json, base64
import torch
from PIL import Image
import streamlit as st

# Thêm đường dẫn src để import các hàm model
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from predict import load_model

# Import View Layouts
from views.sidebar_info import render_sidebar_info
from views.tab_nhan_dien import render_tab_nhan_dien
from views.tab_hieu_nang import render_tab_hieu_nang
from views.tab_so_sanh import render_tab_so_sanh
from views.tab_kien_truc import render_tab_kien_truc

# ══════════════════════════════════════════════════════════════
# PAGE CONFIG & UTILS
# ══════════════════════════════════════════════════════════════
st.set_page_config(page_title="Nhận Diện Hoa", page_icon="🌿", layout="wide", initial_sidebar_state="collapsed")

def load_interface_file(path: str) -> str:
    full = os.path.join(os.path.dirname(__file__), path)
    return open(full, encoding="utf-8").read() if os.path.exists(full) else ""

def inject_css(path="static/style.css"):
    css = load_interface_file(path)
    if css: st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

def inject_header(path="static/header.html", modal_path="static/modal_auth.html"):
    import streamlit.components.v1 as components
    html_frag = load_interface_file(path)
    if not html_frag: return
    modal_frag = load_interface_file(modal_path)
    
    full_html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>* {{ margin:0; padding:0; box-sizing:border-box; }} html, body {{ background:transparent; overflow:hidden; height:0; }}</style>
<link id="gfont" href="https://fonts.googleapis.com/css2?family=Lato:wght@400;600;700&family=Merriweather:ital,wght@0,700;1,400&display=swap" rel="stylesheet">
</head>
<body>{html_frag}\n{modal_frag}</body>
</html>"""
    components.html(full_html, height=0, scrolling=False)

def safe_json(path, default=None):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f: return json.load(f)
    return default

def safe_img(path):
    return Image.open(path) if os.path.exists(path) else None

# ══════════════════════════════════════════════════════════════
# INITIALIZE
# ══════════════════════════════════════════════════════════════
inject_css()
inject_header()

@st.cache_resource(show_spinner=False)
def load_everything():
    device  = "cuda" if torch.cuda.is_available() else "cpu"
    classes = safe_json("models/classes.json")
    if classes is None: return None, None, device
    ckpt = "models/best_model.pth"
    if not os.path.exists(ckpt): return None, classes, device
    mdl = load_model(ckpt, len(classes), device)
    return mdl, classes, device

model, classes, device = load_everything()
history = safe_json("models/history.json")
metrics = safe_json("models/eval_metrics.json")
cmp_data = safe_json("models/comparison_results.json")

# ══════════════════════════════════════════════════════════════
# MAIN ROUTER LAYOUT
# ══════════════════════════════════════════════════════════════
col_info, col_main = st.columns([1, 3], gap="large")

with col_info:
    # Đã xóa show_attn khỏi phần nhận biến
    top_k, show_strip, show_quality, show_chart = render_sidebar_info(history, classes, model)

with col_main:
    tab1, tab2, tab3, tab4 = st.tabs(["Nhận diện", "Hiệu năng", "So sánh", "Kiến trúc & Hướng dẫn"])

    with tab1:
        # Gọi hàm bằng Keyword Arguments để tránh lỗi lệch vị trí tham số
        render_tab_nhan_dien(
            model=model, 
            classes=classes, 
            device=device, 
            top_k=top_k, 
            show_strip=show_strip, 
            show_quality=show_quality, 
            show_chart=show_chart, 
            load_html_func=load_interface_file
        )
        
    with tab2:
        render_tab_hieu_nang(history, metrics, safe_img)
        
    with tab3:
        render_tab_so_sanh(cmp_data, safe_img)
        
    with tab4:
        render_tab_kien_truc()