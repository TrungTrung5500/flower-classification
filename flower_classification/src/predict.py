"""
predict.py
----------
Dự đoán ảnh hoa với xử lý edge cases toàn diện:

Edge cases được xử lý:
  1. Non-flower      — ảnh không phải hoa (xe, người, đồ vật...)
  2. OOD flower      — hoa ngoài dataset (Phượng, Mai, hoa lạ)
  3. Mixed basket    — giỏ hoa nhiều loại
  4. Blurry/dark     — ảnh mờ, thiếu sáng, overexposed
  5. Anime/drawn     — hoa hoạt hình, vẽ tay, digital art
"""

import os
import sys
import math
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image, ImageStat, ImageFilter

sys.path.insert(0, os.path.dirname(__file__))

# ─────────────────────────────────────────────────────────────
# TRANSFORM
# ─────────────────────────────────────────────────────────────
predict_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

# ─────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────
def load_model(checkpoint_path: str, num_classes: int, device: str = 'cpu'):
    from model import build_model
    # Khởi tạo mô hình (đã được sửa thành ResNet152 trong tệp model.py)
    model = build_model(num_classes=num_classes, pretrained=False, device=device)
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint: {checkpoint_path}\n"
            "Hãy chạy run_all.py hoặc tệp huấn luyện trước!"
        )
        
    ckpt = torch.load(checkpoint_path, map_location=device)
    
    # Do thư viện timm và model cũ có cấu trúc lưu trọng số hơi khác nhau
    # Cần kiểm tra xem trọng số được lưu dưới dạng model_state_dict hay trực tiếp
    if 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'])
        epoch = ckpt.get('epoch', '?')
        val_acc = ckpt.get('val_acc', 0)
    else:
        # Trong trường hợp lưu trực tiếp (thường gặp khi chạy file mới)
        model.load_state_dict(ckpt)
        epoch = '?'
        val_acc = 0.0
        
    model.eval()
    print(f"[predict] Loaded '{checkpoint_path}' "
          f"(epoch={epoch}, val_acc={val_acc:.2f}%)")
    return model


# ─────────────────────────────────────────────────────────────
# IMAGE QUALITY ANALYSIS
# ─────────────────────────────────────────────────────────────
def analyze_image_quality(image: Image.Image) -> dict:
    """
    Phân tích chất lượng ảnh: độ mờ, độ sáng, độ bão hòa màu.
    Trả về dict với các cờ cảnh báo.
    """
    img_rgb = image.convert('RGB')
    img_arr = np.array(img_rgb, dtype=np.float32)

    # ── 1. Blur detection (Laplacian variance) ────────────────
    gray = np.mean(img_arr, axis=2)
    # Laplacian kernel
    laplacian = (
        np.roll(gray, 1, 0) + np.roll(gray, -1, 0) +
        np.roll(gray, 1, 1) + np.roll(gray, -1, 1) -
        4 * gray
    )
    blur_score = float(np.var(laplacian))   # cao = nét, thấp = mờ

    # ── 2. Brightness ─────────────────────────────────────────
    brightness = float(np.mean(img_arr))    # 0-255

    # ── 3. Contrast ───────────────────────────────────────────
    contrast = float(np.std(img_arr))

    # ── 4. Color saturation (HSV) ─────────────────────────────
    img_hsv = image.convert('HSV') if hasattr(image, 'convert') else None
    try:
        hsv_arr   = np.array(image.convert('HSV'), dtype=np.float32)
        saturation = float(np.mean(hsv_arr[:, :, 1]))  # 0-255
    except Exception:
        saturation = 128.0

    # ── 5. Anime/drawn detection ──────────────────────────────
    # Ảnh anime thường có: saturation cao, ít noise, màu phẳng
    # Phát hiện qua: unique color ratio thấp (màu phẳng)
    img_small = img_rgb.resize((64, 64))
    arr_small = np.array(img_small)
    n_pixels  = arr_small.shape[0] * arr_small.shape[1]
    # Quantize để đếm vùng màu phẳng
    quantized = (arr_small // 32) * 32
    unique_colors = len(np.unique(
        quantized.reshape(-1, 3), axis=0
    ))
    color_diversity = unique_colors / n_pixels  # thấp = ảnh phẳng/anime

    # Cạnh sắc (anime thường có outline rõ)
    gray_small = np.mean(arr_small, axis=2)
    edge_var   = float(np.var(
        np.abs(np.diff(gray_small, axis=0))
    ))

    is_anime_like = (
        color_diversity < 0.15 and
        saturation > 100 and
        edge_var > 200
    )

    warnings = []
    flags    = {
        'blur_score':       blur_score,
        'brightness':       brightness,
        'contrast':         contrast,
        'saturation':       saturation,
        'color_diversity':  color_diversity,
        'edge_var':         edge_var,
    }

    if blur_score < 80:
        severity = "nặng" if blur_score < 30 else "nhẹ"
        warnings.append({
            'type': 'blur',
            'icon': '🌫️',
            'msg':  f'Ảnh bị mờ ({severity}) — kết quả có thể không chính xác',
            'level': 'error' if blur_score < 30 else 'warning',
        })

    if brightness < 40:
        warnings.append({
            'type': 'dark',
            'icon': '🌑',
            'msg':  'Ảnh quá tối — khó nhận diện đặc trưng hoa',
            'level': 'error',
        })
    elif brightness > 220:
        warnings.append({
            'type': 'overexposed',
            'icon': '☀️',
            'msg':  'Ảnh quá sáng (overexposed) — mất chi tiết',
            'level': 'warning',
        })

    if contrast < 20:
        warnings.append({
            'type': 'low_contrast',
            'icon': '🔲',
            'msg':  'Độ tương phản thấp — ảnh bị flat',
            'level': 'warning',
        })

    if is_anime_like:
        warnings.append({
            'type': 'anime',
            'icon': '🎨',
            'msg':  'Phát hiện ảnh anime/vẽ tay — mô hình được train trên ảnh thật, kết quả có thể sai lệch',
            'level': 'info',
        })

    flags['warnings'] = warnings
    return flags


# ─────────────────────────────────────────────────────────────
# OOD + NON-FLOWER DETECTION
# ─────────────────────────────────────────────────────────────
def analyze_prediction_confidence(
    probs: np.ndarray,
    top_results: list,
    quality_flags: dict,
) -> dict:
    """
    Phân tích kết quả dự đoán để phát hiện:
      - Non-flower: ảnh không phải hoa
      - OOD flower: hoa ngoài dataset (Phượng, Mai...)
      - Mixed basket: nhiều loại hoa
      - Uncertain: mô hình không chắc chắn

    Trả về dict với:
      status    : 'ok' | 'uncertain' | 'ood_flower' | 'non_flower' | 'mixed' | 'poor_quality'
      confidence: float (0-1)
      warnings  : list of warning dicts
      details   : str giải thích
    """
    warnings = list(quality_flags.get('warnings', []))

    top1_prob  = top_results[0][1]
    top2_prob  = top_results[1][1] if len(top_results) > 1 else 0.0
    top3_prob  = top_results[2][1] if len(top_results) > 2 else 0.0

    # Entropy của phân phối xác suất (cao = mô hình không chắc)
    eps     = 1e-9
    entropy = float(-np.sum(probs * np.log(probs + eps)))
    max_entropy = math.log(len(probs))
    norm_entropy = entropy / max_entropy  # 0=chắc chắn, 1=rất không chắc

    # ── 1. Kiểm tra chất lượng ảnh nghiêm trọng ──────────────
    quality_errors = [w for w in warnings if w.get('level') == 'error']
    if quality_errors:
        # Nếu ảnh quá tệ, không tin vào kết quả
        if top1_prob < 0.4:
            return {
                'status': 'poor_quality',
                'confidence': top1_prob,
                'entropy': norm_entropy,
                'warnings': warnings,
                'details': 'Chất lượng ảnh thấp và mô hình không chắc chắn. '
                           'Hãy thử ảnh rõ hơn để có kết quả tốt hơn.',
            }

    # ── 2. Non-flower detection ────────────────────────────────
    # Nếu top-1 thấp VÀ entropy cao VÀ các top khác phân tán đều
    # → nhiều khả năng không phải hoa
    top5_spread = sum(r[1] for r in top_results[:5])
    is_spread   = all(r[1] < 0.25 for r in top_results[:3])

    if top1_prob < 0.25 and norm_entropy > 0.75 and is_spread:
        warnings.append({
            'type': 'non_flower',
            'icon': '🚫',
            'msg':  'Ảnh có thể KHÔNG PHẢI HOA — mô hình không nhận ra đặc trưng hoa rõ ràng',
            'level': 'error',
        })
        return {
            'status': 'non_flower',
            'confidence': top1_prob,
            'entropy': norm_entropy,
            'warnings': warnings,
            'details': f'Mô hình chỉ đạt {top1_prob*100:.1f}% cho dự đoán cao nhất. '
                       'Có thể đây là ảnh không phải hoa, hoặc hoa bị che khuất nhiều.',
        }

    # ── 3. OOD flower detection ────────────────────────────────
    # Top-1 vừa phải (0.25-0.55) + entropy cao + ảnh có màu sắc đặc trưng hoa
    # → có thể là hoa nhưng ngoài dataset (Phượng, Mai, Hoa giấy...)
    sat = quality_flags.get('saturation', 128)
    looks_like_flower = sat > 60  # Có màu sắc, không phải ảnh xám

    if 0.25 <= top1_prob <= 0.55 and norm_entropy > 0.55 and looks_like_flower:
        warnings.append({
            'type': 'ood_flower',
            'icon': '🌺',
            'msg':  'Có thể là HOA NGOÀI DATASET (Phượng, Mai, Hoa giấy...) '
                    '— mô hình đoán loài gần nhất trong tập đã học',
            'level': 'warning',
        })
        return {
            'status': 'ood_flower',
            'confidence': top1_prob,
            'entropy': norm_entropy,
            'warnings': warnings,
            'details': f'Độ tin cậy {top1_prob*100:.1f}% — thấp hơn ngưỡng lý tưởng (>70%). '
                       'Đây có thể là loài hoa chưa có trong tập huấn luyện. '
                       'Kết quả là loài HOA GẦN NHẤT mô hình biết.',
        }

    # ── 4. Mixed basket detection ─────────────────────────────
    # Nhiều top candidates có prob gần nhau → nhiều loài trong ảnh
    if (top1_prob < 0.5 and
            abs(top1_prob - top2_prob) < 0.12 and
            top3_prob > 0.10):
        warnings.append({
            'type': 'mixed',
            'icon': '💐',
            'msg':  'Phát hiện GIỎ HOA NHIỀU LOẠI — mô hình đang phân vân giữa các loài',
            'level': 'info',
        })
        return {
            'status': 'mixed',
            'confidence': top1_prob,
            'entropy': norm_entropy,
            'warnings': warnings,
            'details': f'Top-3 xác suất: {top1_prob*100:.1f}% / {top2_prob*100:.1f}% / {top3_prob*100:.1f}% '
                       '— phân phối đều cho thấy có thể có nhiều loài trong ảnh.',
        }

    # ── 5. Uncertain (top-1 thấp nhưng không OOD) ─────────────
    if top1_prob < 0.45:
        warnings.append({
            'type': 'uncertain',
            'icon': '❓',
            'msg':  f'Độ tin cậy thấp ({top1_prob*100:.1f}%) — hãy thử ảnh rõ nét hơn',
            'level': 'warning',
        })
        return {
            'status': 'uncertain',
            'confidence': top1_prob,
            'entropy': norm_entropy,
            'warnings': warnings,
            'details': 'Mô hình không chắc chắn. Có thể do góc chụp, ánh sáng, '
                       'hoặc hoa bị che khuất một phần.',
        }

    # ── 6. OK — nhận diện tốt ─────────────────────────────────
    return {
        'status': 'ok',
        'confidence': top1_prob,
        'entropy': norm_entropy,
        'warnings': warnings,
        'details': '',
    }


# ─────────────────────────────────────────────────────────────
# HÀM DỰ ĐOÁN CHÍNH
# ─────────────────────────────────────────────────────────────
def predict_image(model,
                  image_input,
                  classes: list,
                  device: str,
                  top_k: int = 5):
    """
    Dự đoán + phân tích edge cases.

    Returns
    -------
    results      : list of (class_name, probability)
    analysis     : dict từ analyze_prediction_confidence
    quality_flags: dict từ analyze_image_quality
    """
    if isinstance(image_input, str):
        image = Image.open(image_input).convert('RGB')
    else:
        image = image_input.convert('RGB')

    # Phân tích chất lượng
    quality_flags = analyze_image_quality(image)

    # Dự đoán
    tensor = predict_transforms(image).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        output = model(tensor)
        probs  = F.softmax(output, dim=1)[0].cpu().numpy()

    top_k   = min(top_k, len(classes))
    top_idx = np.argsort(probs)[::-1][:top_k]
    results = [(classes[i], float(probs[i])) for i in top_idx]

    # Phân tích edge cases
    analysis = analyze_prediction_confidence(probs, results, quality_flags)

    return results, analysis, quality_flags
