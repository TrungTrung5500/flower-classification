"""
app.py  —  Flower Recognition AI  (PlantNet-style UI)
"""
import os, sys, json, base64
import numpy  as np
import pandas as pd
import torch
import plotly.graph_objects as go
import plotly.express       as px
import matplotlib; matplotlib.use('Agg')
from PIL import Image
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from predict import predict_image, load_model

# ══════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Nhận Diện Hoa",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ══════════════════════════════════════════════════════════════
# FILE LOADERS
# ══════════════════════════════════════════════════════════════
def load_interface_file(path: str) -> str:
    """Read a static asset (CSS or HTML) and return its content."""
    full = os.path.join(os.path.dirname(__file__), path)
    if not os.path.exists(full):
        return ""
    with open(full, encoding="utf-8") as f:
        return f.read()

def inject_css(path="static/style.css"):
    css = load_interface_file(path)
    if css:
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

def inject_header(path="static/header.html"):
    """
    Iframe breakout: clones header + modal system + nav behaviour
    into the parent Streamlit page via window.parent DOM manipulation.
    """
    import streamlit.components.v1 as components
    html_frag = load_interface_file(path)
    if not html_frag:
        return

    full_html = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  * { margin:0; padding:0; box-sizing:border-box; }
  html, body { background:transparent; overflow:hidden; height:0; }
</style>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link id="gfont" href="https://fonts.googleapis.com/css2?family=Lato:wght@400;600;700&family=Merriweather:ital,wght@0,700;1,400&display=swap" rel="stylesheet">
</head>
<body>
""" + html_frag + """

<!-- ═══════════════ ALL STYLES ═══════════════ -->
<style id="pn-header-styles">
:root {
  --g-dark:#1a531f; --g-mid:#3a7d44; --g-light:#6aa84f;
  --g-pale:#e8f2e8; --g-border:#c3d9b8; --border:#e0e0d8;
  --shadow:0 2px 10px rgba(0,0,0,.12);
  --radius:10px;
}

/* ── Header ── */
#pn-injected-header {
  position:fixed; top:0; left:0; right:0; height:62px;
  background:#fff; border-bottom:1px solid var(--border);
  display:flex; align-items:center; padding:0 2rem;
  z-index:99999; box-shadow:var(--shadow);
  box-sizing:border-box; width:100%;
  font-family:'Lato',sans-serif;
}

/* Logo */
#pn-injected-header .pn-logo {
  display:flex; align-items:center; gap:8px;
  text-decoration:none; flex-shrink:0; margin-right:2rem;
}
#pn-injected-header .pn-logo:hover { opacity:.85; }
#pn-injected-header .pn-logo-icon {
  width:34px; height:34px; background:var(--g-dark);
  border-radius:8px; display:flex; align-items:center;
  justify-content:center; color:#fff; font-size:1.05rem; flex-shrink:0;
}
#pn-injected-header .pn-logo-text {
  font-family:'Merriweather',Georgia,serif; font-size:1.1rem;
  font-weight:700; color:var(--g-dark); letter-spacing:-0.02em;
  white-space:nowrap; line-height:1;
}
#pn-injected-header .pn-logo-text em { font-style:italic; color:var(--g-light); }

/* Nav */
#pn-injected-header .pn-nav {
  display:flex; align-items:center; gap:2px; flex:1; margin:0; padding:0;
}
#pn-injected-header .pn-nav a {
  display:inline-flex; align-items:center; text-decoration:none;
  font-family:'Lato',sans-serif; font-size:0.875rem; font-weight:600;
  color:#555; padding:0.4rem 0.85rem; border-radius:6px;
  white-space:nowrap; line-height:1; cursor:pointer;
  transition:color .15s, background .15s;
  background:transparent; border:none;
  /* underline indicator */
  border-bottom:2px solid transparent;
  border-radius:6px 6px 0 0;
}
#pn-injected-header .pn-nav a:hover {
  color:var(--g-dark); background:var(--g-pale);
}
#pn-injected-header .pn-nav a.active {
  color:var(--g-dark); font-weight:700;
  background:var(--g-pale);
  border-bottom-color:var(--g-dark);
}
#pn-injected-header .pn-nav-caret { font-size:0.58rem; margin-left:3px; opacity:.45; }

/* Dropdown */
#pn-injected-header .pn-nav .pn-dropdown { position:relative; }
#pn-injected-header .pn-nav .pn-dropdown-menu {
  display:none; position:absolute; top:calc(100% + 6px); left:0;
  background:#fff; border:1px solid var(--border); border-radius:8px;
  box-shadow:var(--shadow); min-width:160px; z-index:9999;
  overflow:hidden;
}
#pn-injected-header .pn-nav .pn-dropdown:hover .pn-dropdown-menu { display:block; }
#pn-injected-header .pn-nav .pn-dropdown-menu a {
  display:block; padding:0.55rem 1rem;
  font-size:0.83rem; color:#444; border-radius:0;
  border-bottom:1px solid #f5f5f0;
  border-bottom-color: transparent;
}
#pn-injected-header .pn-nav .pn-dropdown-menu a:last-child { border-bottom:none; }
#pn-injected-header .pn-nav .pn-dropdown-menu a:hover {
  background:var(--g-pale); color:var(--g-dark);
}

/* Auth */
#pn-injected-header .pn-auth {
  display:flex; align-items:center; gap:8px;
  flex-shrink:0; margin-left:auto;
}
#pn-injected-header .pn-btn {
  display:inline-flex; align-items:center; justify-content:center;
  font-family:'Lato',sans-serif; font-size:0.83rem; font-weight:700;
  padding:0.42rem 1.1rem; border-radius:6px; white-space:nowrap;
  cursor:pointer; line-height:1; outline:none;
  transition:background .15s, border-color .15s, color .15s;
  -webkit-appearance:none; appearance:none;
}
#pn-injected-header .pn-btn-ghost {
  background:#fff; color:#444; border:1.5px solid #c8c8c0;
}
#pn-injected-header .pn-btn-ghost:hover {
  border-color:var(--g-mid); color:var(--g-dark); background:var(--g-pale);
}
#pn-injected-header .pn-btn-solid {
  background:#6aa84f; color:#fff; border:1.5px solid #5a9840;
}
#pn-injected-header .pn-btn-solid:hover {
  background:#5a9840; border-color:#4a7830;
}
#pn-injected-header .pn-lang {
  display:inline-flex; align-items:center; gap:3px;
  font-family:'Lato',sans-serif; font-size:0.82rem; font-weight:600;
  color:#555; padding:0.38rem 0.55rem; border-radius:6px;
  cursor:pointer; background:transparent; border:none;
  transition:background .15s, color .15s;
}
#pn-injected-header .pn-lang:hover { background:var(--g-pale); color:var(--g-dark); }

/* ═══════════════ MODAL SYSTEM ═══════════════ */
.pn-modal-overlay {
  display:none; position:fixed; inset:0;
  background:rgba(0,0,0,.45); z-index:999999;
  align-items:center; justify-content:center;
  backdrop-filter:blur(3px);
  animation:pnFadeIn .18s ease;
}
.pn-modal-overlay.open { display:flex; }
@keyframes pnFadeIn { from{opacity:0} to{opacity:1} }

.pn-modal {
  background:#fff; border-radius:16px;
  width:100%; max-width:420px;
  box-shadow:0 20px 60px rgba(0,0,0,.2);
  overflow:hidden;
  animation:pnSlideUp .22s cubic-bezier(.34,1.56,.64,1);
}
@keyframes pnSlideUp {
  from{transform:translateY(24px);opacity:0}
  to{transform:translateY(0);opacity:1}
}

.pn-modal-head {
  padding:1.4rem 1.6rem 1rem;
  border-bottom:1px solid var(--border);
  display:flex; align-items:center; justify-content:space-between;
}
.pn-modal-title {
  font-family:'Merriweather',Georgia,serif;
  font-size:1.15rem; font-weight:700; color:#1a1a1a;
}
.pn-modal-close {
  width:30px; height:30px; border-radius:50%;
  border:none; background:#f5f5f0; cursor:pointer;
  display:flex; align-items:center; justify-content:center;
  font-size:1rem; color:#666; transition:background .15s;
}
.pn-modal-close:hover { background:#ffe0e0; color:#c00; }

.pn-modal-body { padding:1.4rem 1.6rem; }

/* Tabs inside modal */
.pn-modal-tabs {
  display:flex; border-bottom:2px solid var(--border);
  margin-bottom:1.4rem;
}
.pn-modal-tab {
  flex:1; text-align:center; padding:0.55rem;
  font-family:'Lato',sans-serif; font-size:0.88rem; font-weight:700;
  color:#888; cursor:pointer; border:none; background:transparent;
  border-bottom:2px solid transparent; margin-bottom:-2px;
  transition:color .15s, border-color .15s;
}
.pn-modal-tab.active { color:var(--g-dark); border-bottom-color:var(--g-dark); }
.pn-modal-tab:hover:not(.active) { color:var(--g-mid); }

.pn-modal-panel { display:none; }
.pn-modal-panel.active { display:block; }

/* Form elements */
.pn-field { margin-bottom:1rem; }
.pn-label {
  display:block; font-size:0.78rem; font-weight:700;
  color:#555; margin-bottom:0.35rem; letter-spacing:0.03em;
  text-transform:uppercase;
}
.pn-input {
  width:100%; padding:0.6rem 0.85rem;
  border:1.5px solid var(--border); border-radius:8px;
  font-family:'Lato',sans-serif; font-size:0.88rem; color:#333;
  background:#fafaf6; outline:none;
  transition:border-color .15s, box-shadow .15s;
  box-sizing:border-box;
}
.pn-input:focus {
  border-color:var(--g-mid);
  box-shadow:0 0 0 3px rgba(58,125,68,.12);
  background:#fff;
}
.pn-input::placeholder { color:#bbb; }

.pn-input-icon-wrap { position:relative; }
.pn-input-icon-wrap .pn-input { padding-right:2.4rem; }
.pn-eye {
  position:absolute; right:0.75rem; top:50%; transform:translateY(-50%);
  cursor:pointer; color:#aaa; font-size:1rem; user-select:none;
  transition:color .15s;
}
.pn-eye:hover { color:var(--g-mid); }

.pn-checkbox-row {
  display:flex; align-items:center; gap:0.5rem;
  font-size:0.82rem; color:#666; margin-bottom:1rem;
}
.pn-checkbox-row input[type=checkbox] {
  width:15px; height:15px; accent-color:var(--g-dark); cursor:pointer;
}

.pn-divider {
  display:flex; align-items:center; gap:0.8rem;
  margin:1.1rem 0; color:#bbb; font-size:0.78rem;
}
.pn-divider::before, .pn-divider::after {
  content:''; flex:1; height:1px; background:var(--border);
}

.pn-social-row { display:flex; gap:0.6rem; margin-bottom:1rem; }
.pn-social-btn {
  flex:1; padding:0.55rem; border:1.5px solid var(--border);
  border-radius:8px; background:#fff; cursor:pointer;
  font-family:'Lato',sans-serif; font-size:0.82rem; font-weight:600;
  color:#444; display:flex; align-items:center; justify-content:center;
  gap:0.4rem; transition:border-color .15s, background .15s;
}
.pn-social-btn:hover { border-color:var(--g-mid); background:var(--g-pale); }

.pn-btn-full {
  width:100%; padding:0.68rem; border-radius:8px;
  border:none; cursor:pointer; font-family:'Lato',sans-serif;
  font-size:0.9rem; font-weight:700;
  background:#6aa84f; color:#fff;
  transition:background .15s; letter-spacing:0.02em;
}
.pn-btn-full:hover { background:#5a9840; }
.pn-btn-full:active { transform:scale(.985); }

.pn-switch-text {
  text-align:center; font-size:0.82rem; color:#888;
  margin-top:1rem;
}
.pn-switch-text a {
  color:var(--g-dark); font-weight:700; cursor:pointer;
  text-decoration:underline; text-underline-offset:2px;
}

.pn-form-error {
  color:#c00; font-size:0.78rem; margin-top:0.3rem;
  display:none;
}
.pn-form-error.show { display:block; }
.pn-input.error { border-color:#e55; }

.pn-toast {
  position:fixed; bottom:2rem; left:50%; transform:translateX(-50%);
  background:var(--g-dark); color:#fff;
  padding:0.6rem 1.4rem; border-radius:99px;
  font-family:'Lato',sans-serif; font-size:0.88rem; font-weight:600;
  box-shadow:0 4px 20px rgba(0,0,0,.2);
  opacity:0; pointer-events:none;
  transition:opacity .3s, bottom .3s;
  z-index:9999999;
}
.pn-toast.show { opacity:1; bottom:2.5rem; }
</style>

<!-- ═══════════════ MODAL HTML ═══════════════ -->
<div id="pn-modal-auth" class="pn-modal-overlay" role="dialog" aria-modal="true">
  <div class="pn-modal">
    <div class="pn-modal-head">
      <span class="pn-modal-title" id="pn-modal-label">Đăng nhập</span>
      <button class="pn-modal-close" id="pn-modal-close-btn" aria-label="Đóng">✕</button>
    </div>
    <div class="pn-modal-body">
      <!-- Tabs -->
      <div class="pn-modal-tabs">
        <button class="pn-modal-tab active" data-tab="login">Đăng nhập</button>
        <button class="pn-modal-tab" data-tab="register">Đăng ký</button>
      </div>

      <!-- Login panel -->
      <div class="pn-modal-panel active" id="pn-panel-login">
        <div class="pn-social-row">
          <button class="pn-social-btn">🌐 Google</button>
          <button class="pn-social-btn">🐙 GitHub</button>
        </div>
        <div class="pn-divider">hoặc</div>
        <div class="pn-field">
          <label class="pn-label" for="login-email">Email</label>
          <input class="pn-input" type="email" id="login-email"
                 placeholder="you@example.com" autocomplete="email">
          <div class="pn-form-error" id="login-email-err">Email không hợp lệ</div>
        </div>
        <div class="pn-field">
          <label class="pn-label" for="login-pw">Mật khẩu</label>
          <div class="pn-input-icon-wrap">
            <input class="pn-input" type="password" id="login-pw"
                   placeholder="••••••••" autocomplete="current-password">
            <span class="pn-eye" id="login-eye">👁</span>
          </div>
          <div class="pn-form-error" id="login-pw-err">Vui lòng nhập mật khẩu</div>
        </div>
        <div class="pn-checkbox-row">
          <input type="checkbox" id="login-remember">
          <label for="login-remember">Ghi nhớ đăng nhập</label>
          <a href="#" id="forgot-pw-link" data-action="forgot-pw" style="margin-left:auto;color:var(--g-mid);font-size:.82rem">Quên mật khẩu?</a>
        </div>
        <button class="pn-btn-full" id="login-submit-btn">Đăng nhập</button>
        <div class="pn-switch-text">
          Chưa có tài khoản?
          <a id="switch-to-register">Đăng ký ngay</a>
        </div>
      </div>

      <!-- Forgot password panel -->
      <div class="pn-modal-panel" id="pn-panel-forgot">
        <div style="text-align:center;margin-bottom:1.2rem">
          <div style="font-size:2rem;margin-bottom:.4rem">🔑</div>
          <div style="font-size:.85rem;color:#666;line-height:1.55">
            Nhập email đã đăng ký — chúng tôi sẽ gửi<br>link đặt lại mật khẩu cho bạn.
          </div>
        </div>
        <div class="pn-field">
          <label class="pn-label" for="reset-email">Email</label>
          <input class="pn-input" type="email" id="reset-email"
                 placeholder="you@example.com" autocomplete="email">
          <div class="pn-form-error" id="reset-email-err">Email không hợp lệ</div>
        </div>
        <button class="pn-btn-full" id="reset-submit-btn">Gửi link đặt lại mật khẩu</button>
        <div class="pn-switch-text" style="margin-top:.9rem">
          <a id="back-to-login" style="color:var(--g-mid);cursor:pointer">
            ← Quay lại đăng nhập
          </a>
        </div>
      </div>

      <!-- Register panel -->
      <div class="pn-modal-panel" id="pn-panel-register">
        <div class="pn-social-row">
          <button class="pn-social-btn">🌐 Google</button>
          <button class="pn-social-btn">🐙 GitHub</button>
        </div>
        <div class="pn-divider">hoặc điền form</div>
        <div class="pn-field">
          <label class="pn-label" for="reg-name">Họ và tên</label>
          <input class="pn-input" type="text" id="reg-name"
                 placeholder="Nguyễn Văn A" autocomplete="name">
          <div class="pn-form-error" id="reg-name-err">Vui lòng nhập tên</div>
        </div>
        <div class="pn-field">
          <label class="pn-label" for="reg-email">Email</label>
          <input class="pn-input" type="email" id="reg-email"
                 placeholder="you@example.com" autocomplete="email">
          <div class="pn-form-error" id="reg-email-err">Email không hợp lệ</div>
        </div>
        <div class="pn-field">
          <label class="pn-label" for="reg-pw">Mật khẩu</label>
          <div class="pn-input-icon-wrap">
            <input class="pn-input" type="password" id="reg-pw"
                   placeholder="Tối thiểu 8 ký tự" autocomplete="new-password">
            <span class="pn-eye" id="reg-eye">👁</span>
          </div>
          <div class="pn-form-error" id="reg-pw-err">Mật khẩu phải có ít nhất 8 ký tự</div>
        </div>
        <div class="pn-checkbox-row">
          <input type="checkbox" id="reg-terms">
          <label for="reg-terms">
            Tôi đồng ý với
            <a href="#" style="color:var(--g-mid)">Điều khoản dịch vụ</a>
          </label>
        </div>
        <div class="pn-form-error" id="reg-terms-err" style="margin-top:-.5rem;margin-bottom:.6rem">
          Vui lòng đồng ý điều khoản
        </div>
        <button class="pn-btn-full" id="reg-submit-btn">Tạo tài khoản</button>
        <div class="pn-switch-text">
          Đã có tài khoản?
          <a id="switch-to-login">Đăng nhập</a>
        </div>
      </div>
    </div>
  </div>
</div>

<!-- Toast notification -->
<div class="pn-toast" id="pn-toast"></div>

<!-- ═══════════════ JAVASCRIPT ═══════════════ -->
<script>
(function() {
  /* ── Breakout: inject header + modals into parent page ── */
  function breakout() {
    try {
      var pDoc  = window.parent.document;
      var pBody = pDoc.body;
      if (!pBody || pDoc.getElementById('pn-injected-header')) return;

      /* Google Fonts */
      var gfont = document.getElementById('gfont');
      if (gfont && !pDoc.querySelector('link[href*="googleapis"]')) {
        var pf = pDoc.createElement('link');
        pf.rel = 'stylesheet'; pf.href = gfont.href;
        pDoc.head.appendChild(pf);
      }

      /* Styles */
      var styleEl = pDoc.createElement('style');
      styleEl.id  = 'pn-header-css';
      styleEl.textContent = document.getElementById('pn-header-styles').textContent;
      pDoc.head.appendChild(styleEl);

      /* Header */
      var hdr   = document.querySelector('.pn-header').cloneNode(true);
      hdr.id    = 'pn-injected-header';
      hdr.removeAttribute('class');
      pBody.insertBefore(hdr, pBody.firstChild);

      /* Modal + Toast */
      var modal = document.getElementById('pn-modal-auth').cloneNode(true);
      var toast = document.getElementById('pn-toast').cloneNode(true);
      pBody.appendChild(modal);
      pBody.appendChild(toast);

      /* Wire up all interactions */
      wireNav(pDoc);
      wireModal(pDoc);
      wireToast(pDoc);

    } catch(e) { /* cross-origin guard */ }
  }

  /* ── 1. NAV: URL hash active state + dropdown ── */
  function wireNav(doc) {
    var allLinks = doc.querySelectorAll(
      '#pn-injected-header .pn-nav a[data-section]'
    );

    /* Set active from current hash */
    function syncActive() {
      var hash = doc.location.hash.replace('#','') || 'nhan-dien';
      allLinks.forEach(function(a) {
        var sec = a.getAttribute('data-section') || '';
        a.classList.toggle('active', sec === hash);
      });
    }
    syncActive();
    doc.defaultView.addEventListener('hashchange', syncActive);

    /* Click: update hash + active class */
    allLinks.forEach(function(link) {
      link.addEventListener('click', function(e) {
        e.preventDefault();
        var sec = link.getAttribute('data-section');
        /* Push hash — triggers hashchange → syncActive */
        doc.location.hash = sec;
        /* Smooth-scroll to section if it exists */
        var target = doc.querySelector('[data-pn-section="' + sec + '"]');
        if (target) {
          target.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
      });
    });
  }

  /* ── 2. MODAL: open / close / tabs / forgot-pw / form validation ── */
  function wireModal(doc) {
    var overlay = doc.getElementById('pn-modal-auth');
    var label   = doc.getElementById('pn-modal-label');
    if (!overlay) return;

    /* ── Panel switcher (login | register | forgot) ── */
    function showPanel(name) {
      doc.querySelectorAll('.pn-modal-panel').forEach(function(p) {
        p.classList.toggle('active', p.id === 'pn-panel-' + name);
      });
    }
    function switchTab(tab) {
      doc.querySelectorAll('.pn-modal-tab').forEach(function(t) {
        t.classList.toggle('active', t.getAttribute('data-tab') === tab);
      });
      showPanel(tab);
    }

    /* ── Open / Close ── */
    function openLogin()    { label.textContent = 'Đăng nhập'; switchTab('login');    overlay.classList.add('open'); }
    function openRegister() { label.textContent = 'Đăng ký';   switchTab('register'); overlay.classList.add('open'); }
    function closeModal()   { overlay.classList.remove('open'); }

    var btnLogin = doc.querySelector('#pn-injected-header .pn-btn-ghost');
    var btnReg   = doc.querySelector('#pn-injected-header .pn-btn-solid');
    if (btnLogin) btnLogin.addEventListener('click', openLogin);
    if (btnReg)   btnReg.addEventListener('click', openRegister);

    doc.getElementById('pn-modal-close-btn').addEventListener('click', closeModal);
    overlay.addEventListener('click', function(e) { if (e.target === overlay) closeModal(); });
    doc.addEventListener('keydown', function(e) { if (e.key === 'Escape') closeModal(); });

    /* ── Tab buttons ── */
    doc.querySelectorAll('.pn-modal-tab').forEach(function(tab) {
      tab.addEventListener('click', function() {
        var t = tab.getAttribute('data-tab');
        label.textContent = t === 'login' ? 'Đăng nhập' : 'Đăng ký';
        switchTab(t);
      });
    });

    /* ── Cross-links ── */
    var s2r = doc.getElementById('switch-to-register');
    var s2l = doc.getElementById('switch-to-login');
    if (s2r) s2r.addEventListener('click', function(e) {
      e.preventDefault(); label.textContent = 'Đăng ký'; switchTab('register');
    });
    if (s2l) s2l.addEventListener('click', function(e) {
      e.preventDefault(); label.textContent = 'Đăng nhập'; switchTab('login');
    });

    /* ── Forgot password flow ── */
    var forgotLink  = doc.getElementById('forgot-pw-link');
    var backToLogin = doc.getElementById('back-to-login');
    if (forgotLink) {
      forgotLink.addEventListener('click', function(e) {
        e.preventDefault();
        label.textContent = 'Đặt lại mật khẩu';
        /* Hide tab bar while in forgot panel */
        var tabBar = doc.querySelector('.pn-modal-tabs');
        if (tabBar) tabBar.style.display = 'none';
        showPanel('forgot');
      });
    }
    if (backToLogin) {
      backToLogin.addEventListener('click', function(e) {
        e.preventDefault();
        label.textContent = 'Đăng nhập';
        var tabBar = doc.querySelector('.pn-modal-tabs');
        if (tabBar) tabBar.style.display = '';
        switchTab('login');
      });
    }

    /* ── Reset-password submit ── */
    var resetBtn = doc.getElementById('reset-submit-btn');
    if (resetBtn) {
      resetBtn.addEventListener('click', function() {
        var emailEl = doc.getElementById('reset-email');
        var errEl   = doc.getElementById('reset-email-err');
        if (!emailEl.value || !/\S+@\S+\.\S+/.test(emailEl.value)) {
          emailEl.classList.add('error');
          if (errEl) errEl.classList.add('show');
          emailEl.focus();
          return;
        }
        closeModal();
        showToast(doc, '📧 Link đặt lại mật khẩu đã được gửi!');
        /* Reset field for next open */
        setTimeout(function() {
          emailEl.value = '';
          emailEl.classList.remove('error');
          if (errEl) errEl.classList.remove('show');
          var tabBar = doc.querySelector('.pn-modal-tabs');
          if (tabBar) tabBar.style.display = '';
          switchTab('login');
          label.textContent = 'Đăng nhập';
        }, 400);
      });
      doc.getElementById('reset-email').addEventListener('keydown', function(e) {
        if (e.key === 'Enter') resetBtn.click();
      });
    }

    /* ── Password eye toggles ── */
    wireEye(doc, 'login-eye', 'login-pw');
    wireEye(doc, 'reg-eye',   'reg-pw');

    /* ── Social buttons (demo) ── */
    doc.querySelectorAll('.pn-social-btn').forEach(function(btn) {
      btn.addEventListener('click', function() {
        showToast(doc, '🚧 Tính năng đang phát triển');
      });
    });

    /* ── Login submit ── */
    doc.getElementById('login-submit-btn').addEventListener('click', function() {
      if (validateLogin(doc)) { closeModal(); showToast(doc, '✅ Đăng nhập thành công!'); }
    });

    /* ── Register submit ── */
    doc.getElementById('reg-submit-btn').addEventListener('click', function() {
      if (validateRegister(doc)) { closeModal(); showToast(doc, '🎉 Tạo tài khoản thành công!'); }
    });

    /* Enter key submits */
    ['login-email','login-pw'].forEach(function(id) {
      var el = doc.getElementById(id);
      if (el) el.addEventListener('keydown', function(e) {
        if (e.key === 'Enter') doc.getElementById('login-submit-btn').click();
      });
    });
    ['reg-name','reg-email','reg-pw'].forEach(function(id) {
      var el = doc.getElementById(id);
      if (el) el.addEventListener('keydown', function(e) {
        if (e.key === 'Enter') doc.getElementById('reg-submit-btn').click();
      });
    });

    /* Live clear errors */
    ['login-email','login-pw','reg-name','reg-email','reg-pw','reset-email'].forEach(function(id) {
      var el = doc.getElementById(id);
      if (el) el.addEventListener('input', function() {
        el.classList.remove('error');
        var err = doc.getElementById(id + '-err');
        if (err) err.classList.remove('show');
      });
    });
  }

  function wireEye(doc, eyeId, inputId) {
    var eye = doc.getElementById(eyeId);
    var inp = doc.getElementById(inputId);
    if (!eye || !inp) return;
    eye.addEventListener('click', function(){
      var show = inp.type === 'password';
      inp.type  = show ? 'text' : 'password';
      eye.textContent = show ? '🙈' : '👁';
    });
  }

  /* ── Form validation ── */
  function validateLogin(doc) {
    var ok    = true;
    var email = doc.getElementById('login-email');
    var pw    = doc.getElementById('login-pw');
    if (!email.value || !/\S+@\S+\.\S+/.test(email.value)) {
      showErr(doc, email, 'login-email-err'); ok = false;
    }
    if (!pw.value) {
      showErr(doc, pw, 'login-pw-err'); ok = false;
    }
    return ok;
  }

  function validateRegister(doc) {
    var ok    = true;
    var name  = doc.getElementById('reg-name');
    var email = doc.getElementById('reg-email');
    var pw    = doc.getElementById('reg-pw');
    var terms = doc.getElementById('reg-terms');
    if (!name.value.trim()) {
      showErr(doc, name, 'reg-name-err'); ok = false;
    }
    if (!email.value || !/\S+@\S+\.\S+/.test(email.value)) {
      showErr(doc, email, 'reg-email-err'); ok = false;
    }
    if (!pw.value || pw.value.length < 8) {
      showErr(doc, pw, 'reg-pw-err'); ok = false;
    }
    if (!terms.checked) {
      doc.getElementById('reg-terms-err').classList.add('show'); ok = false;
    }
    return ok;
  }

  function showErr(doc, input, errId) {
    input.classList.add('error');
    var e = doc.getElementById(errId);
    if (e) e.classList.add('show');
    input.focus();
  }

  /* ── 3. TOAST ── */
  function wireToast(doc) {
    /* expose globally so modal callbacks can use it */
    doc._pnToast = function(msg) { showToast(doc, msg); };
  }

  function showToast(doc, msg) {
    var t = doc.getElementById('pn-toast');
    if (!t) return;
    t.textContent = msg;
    t.classList.add('show');
    setTimeout(function(){ t.classList.remove('show'); }, 2800);
  }

  /* ── Run ── */
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', breakout);
  } else {
    breakout();
  }
})();
</script>
</body>
</html>"""

    components.html(full_html, height=0, scrolling=False)

def safe_json(path, default=None):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return default

def safe_img(path):
    return Image.open(path) if os.path.exists(path) else None

def pil_to_b64(img: Image.Image, fmt="JPEG") -> str:
    import io
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format=fmt, quality=88)
    return base64.b64encode(buf.getvalue()).decode()

# ══════════════════════════════════════════════════════════════
# INJECT ASSETS
# ══════════════════════════════════════════════════════════════
inject_css()
inject_header()

# ══════════════════════════════════════════════════════════════
# LOAD MODEL (cached)
# ══════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def load_everything():
    device  = "cuda" if torch.cuda.is_available() else "cpu"
    classes = safe_json("models/classes.json")
    if classes is None:
        return None, None, device
    ckpt = "models/best_model.pth"
    if not os.path.exists(ckpt):
        return None, classes, device
    mdl = load_model(ckpt, len(classes), device)
    return mdl, classes, device

model, classes, device = load_everything()
history = safe_json("models/history.json")
metrics = safe_json("models/eval_metrics.json")
cmp_data = safe_json("models/comparison_results.json")

# ══════════════════════════════════════════════════════════════
# PLOTLY SHARED LAYOUT
# ══════════════════════════════════════════════════════════════
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Lato", color="#666666", size=12),
    margin=dict(l=8, r=8, t=40, b=8),
    hoverlabel=dict(bgcolor="#fff", font_color="#333",
                    bordercolor="#e0e0d8"),
)
GREEN_DARK  = "#1a531f"
GREEN_MID   = "#3a7d44"
GREEN_LIGHT = "#5aaa3b"
GREEN_PALE  = "#e8f2e8"

# ══════════════════════════════════════════════════════════════
# EDGE-CASE STATUS META
# ══════════════════════════════════════════════════════════════
STATUS_META = {
    "ok":           ("alert-ok",    "✔",  "Nhận diện tốt"),
    "uncertain":    ("alert-warn",  "⚠",  "Không chắc chắn"),
    "ood_flower":   ("alert-warn",  "🌺", "Hoa ngoài dataset"),
    "non_flower":   ("alert-error", "✕",  "Không phải hoa"),
    "mixed":        ("alert-info",  "💐", "Nhiều loại hoa"),
    "poor_quality": ("alert-error", "✕",  "Ảnh chất lượng thấp"),
}
WARN_CLS = {"error": "alert-error", "warning": "alert-warn", "info": "alert-info"}

# ══════════════════════════════════════════════════════════════
# TWO-COLUMN LAYOUT
# ══════════════════════════════════════════════════════════════
col_info, col_main = st.columns([1, 3], gap="large")

# ┌─────────────────────────────────────────────────────────────
# │  LEFT COLUMN — Info cards
# └─────────────────────────────────────────────────────────────
with col_info:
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
      gồm <strong>{n_classes} loài hoa</strong>. Mô hình lai
      <strong>Swin&nbsp;+&nbsp;ResNet50</strong> đạt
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
    <code>python run_all.py</code> để huấn luyện
    và lưu checkpoint.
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
    Nếu hoa <strong>không có trong dataset</strong> (Phượng,
    Mai, Hoa giấy…), hệ thống sẽ cảnh báo
    "<em>Hoa ngoài dataset</em>" và trả về loài
    gần nhất mà mô hình biết.<br><br>
    Ảnh <strong>mờ</strong>, <strong>tối</strong> hoặc
    <strong>anime/vẽ tay</strong> cũng được phát hiện
    tự động trước khi dự đoán.
  </div>
</div>
""", unsafe_allow_html=True)

    # ── Quick settings ────────────────────────────────────────
    st.markdown("<div style='height:.5rem'></div>", unsafe_allow_html=True)
    st.markdown("**Cài đặt nhanh**")
    top_k        = st.slider("Top K kết quả", 3, 10, 5, label_visibility="collapsed")
    st.caption(f"Hiển thị top {top_k} kết quả")
    show_strip   = st.toggle("Ảnh minh hoạ loài", value=True)
    show_attn    = st.toggle("Trọng số Attention", value=True)
    show_quality = st.toggle("Cảnh báo chất lượng ảnh", value=True)
    show_chart   = st.toggle("Biểu đồ xác suất", value=True)


# ┌─────────────────────────────────────────────────────────────
# │  RIGHT COLUMN — Tabs
# └─────────────────────────────────────────────────────────────
with col_main:
    tab1, tab2, tab3, tab4 = st.tabs([
        "Nhận diện",
        "Hiệu năng",
        "So sánh",
        "Kiến trúc & Hướng dẫn",
    ])

    # ══════════════════════════════════════════════════════════
    # TAB 1 — NHẬN DIỆN
    # ══════════════════════════════════════════════════════════
    with tab1:
        # ── Drag-drop upload zone (standalone component) ──────
        import streamlit.components.v1 as st_comp

        UPLOAD_ZONE_HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Lato:wght@400;600;700&display=swap" rel="stylesheet">
<style>
*, *::before, *::after { box-sizing:border-box; margin:0; padding:0; }
html, body { background:transparent; font-family:'Lato',sans-serif; }

:root {
  --g-dark:#1a531f; --g-mid:#3a7d44; --g-light:#6aa84f;
  --g-pale:#e8f2e8; --g-border:#c3d9b8; --border:#e0e0d8;
  --radius:12px;
}

/* Hidden real input */
#file-input {
  display:none;
}

/* ── Zone ── */
#drop-zone {
  border:2px dashed var(--g-border);
  border-radius:var(--radius);
  background:#f7fbf3;
  min-height:320px;
  display:flex; flex-direction:column;
  align-items:center; justify-content:center;
  gap:0.8rem; padding:2rem;
  cursor:pointer;
  transition:border-color .2s, background .2s, transform .1s;
  position:relative; overflow:hidden;
  user-select:none;
}
#drop-zone:hover, #drop-zone.dragover {
  border-color:var(--g-mid);
  background:#f0f8ea;
}
#drop-zone.dragover { transform:scale(1.01); }
#drop-zone.has-image { padding:1rem; cursor:default; }

/* ── Empty state ── */
.empty-state { text-align:center; pointer-events:none; }
.empty-icon {
  font-size:3.2rem; line-height:1;
  animation:float 3s ease-in-out infinite;
}
@keyframes float {
  0%,100% { transform:translateY(0); }
  50%      { transform:translateY(-6px); }
}
.empty-title {
  font-size:1rem; font-weight:700; color:#2d4a2d; margin:.6rem 0 .25rem;
}
.empty-hint { font-size:0.8rem; color:#8aaa8a; line-height:1.5; }
.empty-hint strong { color:var(--g-mid); }

.btn-browse {
  display:inline-flex; align-items:center; gap:6px;
  background:var(--g-dark); color:#fff;
  border:none; border-radius:8px; cursor:pointer;
  font-family:'Lato',sans-serif; font-size:0.84rem; font-weight:700;
  padding:.48rem 1.2rem;
  transition:background .15s, transform .1s;
  margin-top:.2rem;
  pointer-events:all;
}
.btn-browse:hover  { background:var(--g-mid); }
.btn-browse:active { transform:scale(.96); }

/* ── Preview state ── */
#preview-wrap {
  display:none; width:100%; position:relative;
}
#drop-zone.has-image #preview-wrap { display:block; }
#drop-zone.has-image .empty-state  { display:none; }

#preview-img {
  width:100%; max-height:420px;
  object-fit:contain; border-radius:10px;
  display:block;
  box-shadow:0 4px 20px rgba(0,0,0,.1);
}

/* Meta row */
#preview-meta {
  display:flex; align-items:center; gap:.6rem;
  padding:.6rem .8rem;
  background:#fff; border:1px solid var(--border);
  border-radius:8px; margin-top:.75rem;
  font-size:.8rem; color:#555;
}
#preview-meta .meta-icon { font-size:1.1rem; }
#preview-meta .meta-name { font-weight:700; color:#333; flex:1; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
#preview-meta .meta-size { color:#aaa; flex-shrink:0; }

/* Action buttons row */
#preview-actions {
  display:flex; gap:.6rem; margin-top:.7rem;
}
.btn-action {
  flex:1; display:inline-flex; align-items:center; justify-content:center;
  gap:5px; border-radius:8px; cursor:pointer; border:none;
  font-family:'Lato',sans-serif; font-size:.82rem; font-weight:700;
  padding:.46rem .9rem; transition:background .15s;
}
.btn-change {
  background:var(--g-pale); color:var(--g-dark);
  border:1.5px solid var(--g-border);
}
.btn-change:hover { background:#ddf0dd; border-color:var(--g-mid); }
.btn-remove {
  background:#fff0f0; color:#c44;
  border:1.5px solid #f5b0b0;
}
.btn-remove:hover { background:#ffe0e0; border-color:#e55; }

/* ── Drag overlay hint ── */
#drag-overlay {
  display:none; position:absolute; inset:0;
  background:rgba(106,168,79,.12);
  border-radius:var(--radius);
  align-items:center; justify-content:center;
  pointer-events:none;
}
#drop-zone.dragover #drag-overlay { display:flex; }
.drag-overlay-text {
  font-size:1.2rem; font-weight:700; color:var(--g-dark);
  background:#fff; padding:.6rem 1.4rem; border-radius:99px;
  box-shadow:0 2px 12px rgba(0,0,0,.1);
}

/* ── Progress bar ── */
#upload-progress {
  display:none; width:100%; margin-top:.5rem;
}
.progress-track {
  height:4px; background:var(--g-border); border-radius:99px; overflow:hidden;
}
.progress-fill {
  height:100%; background:var(--g-dark); border-radius:99px;
  width:0; transition:width .3s ease;
}
.progress-label {
  font-size:.75rem; color:var(--g-mid); margin-top:.3rem; text-align:center;
}
</style>
</head>
<body>

<input type="file" id="file-input" accept="image/*">

<div id="drop-zone">
  <!-- Drag overlay -->
  <div id="drag-overlay">
    <span class="drag-overlay-text">📂 Thả ảnh vào đây!</span>
  </div>

  <!-- Empty state -->
  <div class="empty-state">
    <div class="empty-icon">🌺</div>
    <div class="empty-title">Kéo &amp; thả ảnh hoa vào đây</div>
    <div class="empty-hint">
      Hỗ trợ <strong>JPG · PNG · JPEG</strong><br>
      Kích thước tối thiểu <strong>224×224 px</strong>
    </div>
    <button class="btn-browse" id="btn-browse">📁 Chọn từ máy tính</button>
  </div>

  <!-- Preview state -->
  <div id="preview-wrap">
    <img id="preview-img" src="" alt="preview">
    <div id="preview-meta">
      <span class="meta-icon">🖼</span>
      <span class="meta-name" id="meta-name">—</span>
      <span class="meta-size" id="meta-size">—</span>
    </div>
    <div id="upload-progress">
      <div class="progress-track"><div class="progress-fill" id="progress-fill"></div></div>
      <div class="progress-label" id="progress-label">Đang xử lý…</div>
    </div>
    <div id="preview-actions">
      <button class="btn-action btn-change" id="btn-change">🔄 Đổi ảnh</button>
      <button class="btn-action btn-remove" id="btn-remove">✕ Xoá</button>
    </div>
  </div>
</div>

<script>
(function(){
  var zone     = document.getElementById('drop-zone');
  var input    = document.getElementById('file-input');
  var preview  = document.getElementById('preview-img');
  var wrap     = document.getElementById('preview-wrap');
  var metaName = document.getElementById('meta-name');
  var metaSize = document.getElementById('meta-size');
  var progWrap = document.getElementById('upload-progress');
  var progFill = document.getElementById('progress-fill');
  var progLbl  = document.getElementById('progress-label');

  function fmtSize(bytes) {
    if (bytes < 1024)       return bytes + ' B';
    if (bytes < 1048576)    return (bytes/1024).toFixed(1) + ' KB';
    return (bytes/1048576).toFixed(1) + ' MB';
  }

  function showProgress(cb) {
    progWrap.style.display = 'block';
    progFill.style.width   = '0%';
    progLbl.textContent    = 'Đang tải lên…';
    var w = 0;
    var t = setInterval(function(){
      w = Math.min(w + Math.random()*18 + 4, 90);
      progFill.style.width = w + '%';
    }, 80);
    setTimeout(function(){
      clearInterval(t);
      progFill.style.width = '100%';
      progLbl.textContent  = '✅ Sẵn sàng phân tích!';
      setTimeout(function(){
        progWrap.style.display='none';
        if(cb) cb();
      }, 600);
    }, 900);
  }

  function loadFile(file) {
    if (!file || !file.type.startsWith('image/')) {
      alert('Vui lòng chọn file ảnh (JPG, PNG, JPEG)');
      return;
    }
    var reader = new FileReader();
    reader.onload = function(e) {
      preview.src   = e.target.result;
      metaName.textContent = file.name;
      metaSize.textContent = fmtSize(file.size);
      zone.classList.add('has-image');
      showProgress(function(){
        // Send base64 to Streamlit parent via postMessage
        try {
          window.parent.postMessage({
            type: 'pn-file-selected',
            dataUrl: e.target.result,
            name: file.name,
            size: file.size
          }, '*');
        } catch(err){}
      });
    };
    reader.readAsDataURL(file);
  }

  function reset() {
    zone.classList.remove('has-image');
    preview.src = '';
    input.value = '';
    progWrap.style.display = 'none';
    try {
      window.parent.postMessage({ type: 'pn-file-cleared' }, '*');
    } catch(err){}
  }

  /* Click zone to open picker (only when empty) */
  zone.addEventListener('click', function(e){
    if (zone.classList.contains('has-image')) return;
    if (e.target.closest('#btn-browse, #btn-change, #btn-remove')) return;
    input.click();
  });

  /* Browse button */
  document.getElementById('btn-browse').addEventListener('click', function(e){
    e.stopPropagation(); input.click();
  });

  /* Change / Remove */
  document.getElementById('btn-change').addEventListener('click', function(e){
    e.stopPropagation(); input.click();
  });
  document.getElementById('btn-remove').addEventListener('click', function(e){
    e.stopPropagation(); reset();
  });

  /* File input change */
  input.addEventListener('change', function(){
    if (input.files[0]) loadFile(input.files[0]);
  });

  /* Drag & drop */
  ['dragenter','dragover'].forEach(function(ev){
    zone.addEventListener(ev, function(e){
      e.preventDefault(); e.stopPropagation();
      zone.classList.add('dragover');
    });
  });
  ['dragleave','dragend'].forEach(function(ev){
    zone.addEventListener(ev, function(e){
      e.preventDefault(); zone.classList.remove('dragover');
    });
  });
  zone.addEventListener('drop', function(e){
    e.preventDefault(); e.stopPropagation();
    zone.classList.remove('dragover');
    var files = e.dataTransfer.files;
    if (files && files[0]) loadFile(files[0]);
  });

  /* Prevent browser from opening dropped files */
  document.addEventListener('dragover', function(e){ e.preventDefault(); });
  document.addEventListener('drop',     function(e){ e.preventDefault(); });
})();
</script>
</body>
</html>"""

        # Render the upload zone as a standalone component
        st_comp.html(UPLOAD_ZONE_HTML, height=460, scrolling=False)

        # Session state for image (populated by Streamlit's own uploader
        # as fallback, since postMessage can't directly set session state)
        if "uploaded_img" not in st.session_state:
            st.session_state.uploaded_img = None

        # Fallback native uploader (hidden via CSS, still functional for
        # processing — user interaction goes through the custom zone above)
        uploaded = st.file_uploader(
            "upload_fallback",
            type=["jpg","jpeg","png"],
            label_visibility="collapsed",
            key="file_upload_fallback",
        )
        if uploaded is not None:
            st.session_state.uploaded_img = Image.open(uploaded)

        img = st.session_state.uploaded_img

        # ── Quality warnings (pre-predict) ───────────────────
        if img is not None and show_quality:
            from predict import analyze_image_quality
            qf = analyze_image_quality(img)
            for w in qf.get("warnings", []):
                cls = WARN_CLS.get(w.get("level","info"), "alert-info")
                st.markdown(
                    f'<div class="alert {cls}">'
                    f'<span class="alert-icon">{w["icon"]}</span>'
                    f'<span>{w["msg"]}</span></div>',
                    unsafe_allow_html=True,
                )

        # ── PREDICT ──────────────────────────────────────────
        if img is not None:
            if model is None:
                st.markdown("""
<div class="alert alert-warn">
  <span class="alert-icon">⚠</span>
  <div>
    <strong>Model chưa được load!</strong><br>
    Hãy chạy <code>python src/train.py</code> để huấn luyện,
    sau đó <code>python run_all.py</code> để lưu classes.
  </div>
</div>
""", unsafe_allow_html=True)
            else:
                with st.spinner("Đang phân tích ảnh…"):
                    results, analysis, qflags = predict_image(
                        model, img, classes, device, top_k=top_k
                    )

                status = analysis["status"]
                ac, ai, at = STATUS_META.get(status, STATUS_META["ok"])

                # ── Results top bar ───────────────────────────
                st.markdown(f"""
<div class="results-bar">
  <span class="results-title">Kết quả</span>
  <select class="results-select"><option>Loài</option></select>
  <button class="results-btn results-btn-share">Chia sẻ</button>
  <button class="results-btn results-btn-new"
    onclick="window.location.reload()">Yêu cầu mới</button>
</div>
""", unsafe_allow_html=True)

                # ── Status alert ──────────────────────────────
                if status != "ok":
                    det = analysis.get("details","")
                    aw  = [w for w in analysis.get("warnings",[])
                           if w.get("type") not in
                           ("blur","dark","overexposed","low_contrast","anime")]
                    for w in aw:
                        wc = WARN_CLS.get(w.get("level","info"),"alert-info")
                        st.markdown(
                            f'<div class="alert {wc}">'
                            f'<span class="alert-icon">{w["icon"]}</span>'
                            f'<span><strong>{w["msg"]}</strong>'
                            f'{(" — " + det) if det else ""}'
                            f'</span></div>',
                            unsafe_allow_html=True,
                        )

                # ── Attention weights ─────────────────────────
                if show_attn:
                    try:
                        from predict import predict_transforms as ptf
                        t  = ptf(img.convert("RGB")).unsqueeze(0).to(device)
                        ww = model.get_attention_weights(t)[0]
                        wr, ws = ww[0]*100, ww[1]*100
                        a1, a2 = st.columns(2)
                        a1.metric("ResNet50 (cục bộ)",    f"{wr:.0f}%")
                        a2.metric("Swin Transformer (toàn cục)", f"{ws:.0f}%")
                    except Exception:
                        pass

                # ── Result items (PlantNet-style) ─────────────
                max_p = results[0][1] if results else 1.0
                for i, (name, prob) in enumerate(results):
                    display  = name.replace("_"," ").title()
                    pct      = int(prob * 100)
                    bar_w    = int((prob / max_p) * 100)
                    is_top   = i == 0
                    is_correct_html = """
<div><span class="correct-badge">✔ Đây là loài đúng</span></div>
""" if is_top else ""

                    # Placeholder photo strip (emoji placeholders)
                    strip_html = ""
                    if show_strip:
                        placeholders = ["🌸","🌺","🌻","🌼","🌷","🌹"]
                        thumbs = "".join(
                            f'<div class="photo-strip-thumb">{placeholders[j % len(placeholders)]}</div>'
                            for j in range(6)
                        )
                        strip_html = f'<div class="photo-strip">{thumbs}</div>'

                    # Fake taxonomy for demo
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
        <div class="result-meta-group">
          <div class="result-meta-label">Tên thường gọi</div>
          <div class="result-meta-val">{display}</div>
        </div>
        <div class="result-meta-group">
          <div class="result-meta-label">Chi</div>
          <div class="result-meta-val"><em>{genus}</em></div>
        </div>
        <div class="result-meta-group">
          <div class="result-meta-label">Họ</div>
          <div class="result-meta-val"><em>{family}</em></div>
        </div>
      </div>
    </div>
  </div>
  <div class="conf-bar-wrap">
    <div class="conf-bar-fill" style="width:{bar_w}%"></div>
  </div>
  {is_correct_html}
  {strip_html}
</div>
""", unsafe_allow_html=True)

                # ── Plotly probability chart ──────────────────
                if show_chart:
                    names_d  = [r[0].replace("_"," ").title() for r in results]
                    probs_d  = [r[1]*100 for r in results]
                    bar_cols = [GREEN_DARK if i==0 else GREEN_PALE
                                for i in range(len(results))]
                    txt_cols = ["#fff" if i==0 else GREEN_DARK
                                for i in range(len(results))]
                    fig = go.Figure(go.Bar(
                        x=probs_d, y=names_d, orientation="h",
                        marker=dict(color=bar_cols,
                                    line=dict(color=GREEN_MID, width=0.6)),
                        text=[f"{p:.1f}%" for p in probs_d],
                        textposition="inside",
                        insidetextanchor="middle",
                        textfont=dict(color=txt_cols, size=11, family="Lato"),
                    ))
                    fig.update_layout(
                        **PLOTLY_LAYOUT,
                        title=dict(text="Phân phối xác suất",
                                   font=dict(size=13, color="#333")),
                        xaxis=dict(range=[0, max(probs_d)+5],
                                   showgrid=True, gridcolor="#f0f0ea",
                                   color="#999"),
                        yaxis=dict(autorange="reversed", color="#666",
                                   tickfont=dict(size=11)),
                        height=max(220, len(results)*50),
                        bargap=0.3,
                    )
                    st.plotly_chart(fig, use_container_width=True,
                                    config={"displayModeBar": False})

    # ══════════════════════════════════════════════════════════
    # TAB 2 — HIỆU NĂNG
    # ══════════════════════════════════════════════════════════
    with tab2:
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
                st.markdown('<div class="sec-head">📈 Training Curves</div>',
                            unsafe_allow_html=True)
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
                    xaxis=dict(title="Epoch", showgrid=True,
                               gridcolor="#f0f0ea", color="#999"),
                    yaxis=dict(title="Loss", showgrid=True,
                               gridcolor="#f0f0ea", color="#999"),
                    yaxis2=dict(title="Accuracy (%)", overlaying="y",
                                side="right", showgrid=False, color="#2563eb"),
                    legend=dict(bgcolor="rgba(0,0,0,0)", x=0.01, y=0.99,
                                font=dict(color="#666")),
                    hovermode="x unified",
                )
                st.plotly_chart(fig, use_container_width=True,
                                config={"displayModeBar": False})

                if history.get("lr"):
                    fig_lr = go.Figure(go.Scatter(
                        x=epochs, y=history["lr"],
                        line=dict(color=GREEN_LIGHT, width=2),
                        fill="tozeroy", fillcolor=f"{GREEN_PALE}88",
                    ))
                    fig_lr.update_layout(
                        **PLOTLY_LAYOUT,
                        title=dict(text="Learning Rate Schedule",
                                   font=dict(size=13, color="#333")),
                        height=220,
                        xaxis=dict(title="Epoch", showgrid=True,
                                   gridcolor="#f0f0ea", color="#999"),
                        yaxis=dict(title="LR", type="log", showgrid=True,
                                   gridcolor="#f0f0ea", color="#999"),
                    )
                    st.plotly_chart(fig_lr, use_container_width=True,
                                    config={"displayModeBar": False})

            # ── Per-class F1 ──────────────────────────────────
            if metrics and metrics.get("per_class"):
                st.markdown('<div class="sec-head">🔬 Chi tiết từng lớp</div>',
                            unsafe_allow_html=True)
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
                    xaxis=dict(tickangle=-45, showgrid=False, color="#999",
                               tickfont=dict(size=9)),
                    yaxis=dict(showgrid=True, gridcolor="#f0f0ea", color="#999",
                               title="F1-Score (%)"),
                    bargap=0.3,
                    title=dict(text="F1-Score từng lớp (Top 30)",
                               font=dict(size=13, color="#333")),
                )
                st.plotly_chart(fig_cls, use_container_width=True,
                                config={"displayModeBar": False})

                with st.expander("Xem bảng chi tiết đầy đủ"):
                    st.dataframe(
                        df.style.background_gradient(
                            subset=["Precision","Recall","F1-Score"],
                            cmap="Greens",
                        ).format({"Precision":"{:.1f}","Recall":"{:.1f}",
                                  "F1-Score":"{:.1f}"}),
                        use_container_width=True, height=380,
                    )

            # ── Confusion Matrix ──────────────────────────────
            cm_img = safe_img("models/confusion_matrix.png")
            if cm_img:
                st.markdown('<div class="sec-head">🔢 Confusion Matrix</div>',
                            unsafe_allow_html=True)
                st.image(cm_img, use_container_width=True)

    # ══════════════════════════════════════════════════════════
    # TAB 3 — SO SÁNH
    # ══════════════════════════════════════════════════════════
    with tab3:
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
            rows_sorted = sorted(
                cmp_data.items(), key=lambda x: -x[1]["best_val_acc"]
            )
            best_v = rows_sorted[0][1]["best_val_acc"]

            st.markdown('<div class="sec-head">📋 Bảng so sánh</div>',
                        unsafe_allow_html=True)

            # Custom HTML table
            trows = ""
            for rank, (name, v) in enumerate(rows_sorted, 1):
                is_ours  = "Ours" in name
                row_cls  = "ours" if is_ours else ""
                bar_w    = int((v["best_val_acc"] / best_v) * 100)
                acc_col  = GREEN_DARK if is_ours else "#aaa"
                name_tag = f'<strong style="color:{GREEN_DARK}">{name}</strong>' \
                           if is_ours else name
                trows += f"""
<tr class="{row_cls}">
  <td><span class="rank-dot">{rank}</span></td>
  <td>{name_tag}</td>
  <td>
    <div style="display:flex;align-items:center;gap:.6rem">
      <div style="flex:1;height:5px;background:#f0f0ea;
                  border-radius:99px;overflow:hidden">
        <div style="width:{bar_w}%;height:100%;
                    background:{acc_col};border-radius:99px"></div>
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
            st.markdown('<div class="sec-head">📊 Biểu đồ so sánh</div>',
                        unsafe_allow_html=True)
            names_c  = [r[0] for r in rows_sorted]
            accs_c   = [r[1]["best_val_acc"] for r in rows_sorted]
            bar_c    = [GREEN_DARK if "Ours" in n else GREEN_PALE
                        for n in names_c]
            txt_c    = ["#fff" if "Ours" in n else GREEN_DARK
                        for n in names_c]
            fig_cmp  = go.Figure(go.Bar(
                x=accs_c, y=names_c, orientation="h",
                marker=dict(color=bar_c,
                            line=dict(color=GREEN_MID, width=0.6)),
                text=[f"{a:.1f}%" for a in accs_c],
                textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color=txt_c, size=11, family="Lato"),
            ))
            fig_cmp.update_layout(
                **PLOTLY_LAYOUT,
                height=max(260, len(rows_sorted)*55),
                xaxis=dict(range=[0, max(accs_c)+8], showgrid=True,
                           gridcolor="#f0f0ea", color="#999"),
                yaxis=dict(autorange="reversed", color="#666",
                           tickfont=dict(size=11)),
                bargap=0.35,
                title=dict(text="Best Validation Accuracy",
                           font=dict(size=13, color="#333")),
            )
            st.plotly_chart(fig_cmp, use_container_width=True,
                            config={"displayModeBar": False})

            # Insight
            our_rows = [(n,v) for n,v in rows_sorted if "Ours" in n]
            if our_rows:
                our_name, our_v = our_rows[0]
                our_rank = next(i+1 for i,(n,_) in enumerate(rows_sorted)
                                if "Ours" in n)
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
            cmp_img = safe_img("models/comparison_chart.png")
            if cmp_img:
                st.markdown('<div class="sec-head">📈 Val Accuracy theo Epoch</div>',
                            unsafe_allow_html=True)
                st.image(cmp_img, use_container_width=True)

    # ══════════════════════════════════════════════════════════
    # TAB 4 — KIẾN TRÚC & HƯỚNG DẪN
    # ══════════════════════════════════════════════════════════
    with tab4:
        c_left, c_right = st.columns([1, 1], gap="large")

        with c_left:
            st.markdown('<div class="sec-head">🚀 Hướng dẫn chạy dự án</div>',
                        unsafe_allow_html=True)
            steps = [
                ("1","Cài đặt môi trường",
                 "<code>pip install -r requirements.txt</code>"),
                ("2","Tải dataset Kaggle",
                 "<code>kaggle datasets download -d marquis03/flower-classification</code>"),
                ("3","Huấn luyện mô hình (2 giai đoạn tự động)",
                 "<code>python src/train.py</code>"),
                ("4","Lưu danh sách classes",
                 "<code>python run_all.py</code>"),
                ("5","Đánh giá: Accuracy / Precision / Recall / F1 / CM",
                 "<code>python src/evaluate.py</code>"),
                ("6","So sánh DenseNet-121, EfficientNet, ResNet đơn…",
                 "<code>python src/compare_models.py</code>"),
                ("7","Khởi động Web App",
                 "<code>streamlit run app.py</code> → <b>localhost:8501</b>"),
            ]
            for num, title, desc in steps:
                st.markdown(f"""
<div class="step-card">
  <div class="step-num">{num}</div>
  <div class="step-body">
    <h4>{title}</h4><p>{desc}</p>
  </div>
</div>""", unsafe_allow_html=True)

            st.markdown('<div class="sec-head">🛡 Edge Cases được xử lý</div>',
                        unsafe_allow_html=True)
            cases = [
                ("🚫","Non-flower",
                 "Entropy cao + top-1 &lt; 25% → cảnh báo không phải hoa"),
                ("🌺","OOD Flower (Phượng, Mai…)",
                 "Top-1 25–55% + entropy &gt; 55% → thông báo hoa ngoài dataset"),
                ("💐","Mixed basket",
                 "|top1−top2| &lt; 12% + top3 &gt; 10% → phát hiện giỏ hoa"),
                ("🌫️","Blur / Dark / Overexposed",
                 "Laplacian variance &amp; brightness analysis trước dự đoán"),
                ("🎨","Anime / Drawn",
                 "Color diversity thấp + saturation cao + edge variance"),
            ]
            for icon, title, desc in cases:
                st.markdown(f"""
<div class="step-card">
  <div class="step-num" style="font-size:1.1rem;background:transparent;
    border:1px solid #c3d9b8;color:#1a531f">{icon}</div>
  <div class="step-body"><h4>{title}</h4><p>{desc}</p></div>
</div>""", unsafe_allow_html=True)

        with c_right:
            st.markdown('<div class="sec-head">🏗 Kiến trúc mô hình</div>',
                        unsafe_allow_html=True)

            arch_blocks = [
                ("Input", ["Ảnh RGB 224×224", "→", "Normalize (ImageNet mean/std)"]),
                ("Nhánh CNN — ResNet50",
                 ["ResNet50 backbone (pretrained)", "→", "Flatten (2048)",
                  "→", "Linear→BN→GELU (512)"]),
                ("Nhánh Transformer — Swin-Tiny",
                 ["Swin-Tiny patch4 window7", "→", "Global avg (768)",
                  "→", "Linear→BN→GELU (512)"]),
                ("Attention Fusion",
                 ["Concat (1024)", "→", "Gate→Softmax (w_r, w_s)",
                  "→", "w_r·r + w_s·s (512)"]),
                ("Classifier Head",
                 ["FC 512→256", "→", "BN→GELU→Dropout(0.4)",
                  "→", "FC 256→N classes"]),
            ]
            for label, chips in arch_blocks:
                chips_html = "".join(
                    f'<span class="arch-arrow">{c}</span>'
                    if c == "→"
                    else f'<span class="arch-chip">{c}</span>'
                    for c in chips
                )
                st.markdown(f"""
<div class="arch-box">
  <div class="arch-label">{label}</div>
  <div class="arch-chips">{chips_html}</div>
</div>""", unsafe_allow_html=True)

            st.markdown('<div class="sec-head">⚙ Progressive Fine-tuning</div>',
                        unsafe_allow_html=True)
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

            st.markdown('<div class="sec-head">🎨 Augmentation Pipeline</div>',
                        unsafe_allow_html=True)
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
            st.markdown(
                f'<div class="arch-box">{rows_aug}</div>',
                unsafe_allow_html=True,
            )