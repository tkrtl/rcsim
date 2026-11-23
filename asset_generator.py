"""
Otonom 1:10 RC Araç Simülatörü - Gerçekçi Doku ve Sprite Üretici
Kanonik YOLO11 dedektörünün (models/best_detector.onnx) tanıyabileceği,
yüksek çözünürlüklü, fotogerçekçi RGBA sprite ve dokuları üretir.
"""

import os
import cv2
import numpy as np

from config import configure_windows_console_utf8, imwrite_unicode, resolve_path


def ensure_asset_dir(asset_dir="assets"):
    asset_dir = resolve_path(asset_dir)
    os.makedirs(asset_dir, exist_ok=True)
    return asset_dir


def _composite_overlay(base_bgra: np.ndarray, overlay_bgra: np.ndarray) -> np.ndarray:
    """
    Yarı saydam katmanı (bant, cam yansıması, far halesi, damga vb.) taban BGRA üzerine
    Porter-Duff `src_over` ile harmanlar; opak gövde piksellerinin alpha=255 değerini korur.
    """
    src_a = overlay_bgra[:, :, 3:4].astype(np.float32) / 255.0
    if not np.any(src_a > 0.0):
        return base_bgra
    dst_a = base_bgra[:, :, 3:4].astype(np.float32) / 255.0
    src_rgb = overlay_bgra[:, :, :3].astype(np.float32)
    dst_rgb = base_bgra[:, :, :3].astype(np.float32)

    out_a = src_a + dst_a * (1.0 - src_a)
    safe_a = np.where(out_a > 1e-6, out_a, 1.0)
    out_rgb = (src_rgb * src_a + dst_rgb * dst_a * (1.0 - src_a)) / safe_a
    out_rgb = np.where(out_a > 1e-6, out_rgb, 0.0)

    base_bgra[:, :, :3] = np.clip(np.round(out_rgb), 0, 255).astype(np.uint8)
    base_bgra[:, :, 3:4] = np.clip(np.round(out_a * 255.0), 0, 255).astype(np.uint8)
    return base_bgra


def _draw_centered_text(img, text, cx, cy, font, scale, color, thick):
    """cv2.getTextSize kullanarak metni (cx, cy) merkezine hizalar."""
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    tx = int(cx - tw // 2)
    ty = int(cy + th // 2)
    cv2.putText(img, text, (tx, ty), font, scale, color, thick, cv2.LINE_AA)


def _save_asset(filepath, img, w, h):
    ok = imwrite_unicode(filepath, img)
    if not ok:
        raise IOError(f"Asset kaydedilemedi: {filepath}")
    print(f"[*] Üretildi: {filepath} ({w}x{h})")


def generate_rc_car_sprite(filepath):
    """
    1:10 Ölçekli Otonom RC Yarış Aracı Sprite'ı (Class 0: rc_car)
    Aerodinamik gövde, geniş yarış lastikleri, ön splitter, rüzgarlık,
    LED farlar, yarış numarası ve detaylı gölgelendirme.
    """
    w, h = 512, 280
    img = np.zeros((h, w, 4), dtype=np.uint8)

    # 1. Geniş Taban/Yer Gölgesi (Ambient Occlusion)
    shadow = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(shadow, (w // 2, h - 35), (210, 30), 0, 0, 360, 160, -1)
    shadow = cv2.GaussianBlur(shadow, (31, 31), 0)
    img[:, :, 3] = shadow

    # 2. Kauçuk Yarış Lastikleri
    tire_color = (25, 25, 25, 255)
    rim_color = (190, 195, 205, 255)
    tires = [
        (75, 175, 38, 55),
        (135, 185, 32, 50),
        (375, 185, 32, 50),
        (435, 175, 38, 55),
    ]
    for cx, cy, rx, ry in tires:
        cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, tire_color, -1)
        cv2.ellipse(img, (cx, cy), (rx // 2, ry // 2), 0, 0, 360, rim_color, -1)
        cv2.circle(img, (cx, cy), 6, (40, 40, 40, 255), -1)
        for a in range(0, 360, 60):
            rad = np.radians(a)
            bx = int(cx + (rx // 3) * np.cos(rad))
            by = int(cy + (ry // 3) * np.sin(rad))
            cv2.circle(img, (bx, by), 2, (15, 15, 15, 255), -1)

    # 3. RC Şasi ve Ön Splitter / Karbon Fiber Difüzör
    splitter_pts = np.array([[100, 215], [412, 215], [430, 228], [82, 228]], np.int32)
    cv2.fillPoly(img, [splitter_pts], (20, 20, 22, 255))
    cv2.polylines(img, [splitter_pts], True, (45, 45, 50, 255), 2)

    # 4. Aerodinamik Gövde
    body_pts = np.array(
        [
            [110, 205],
            [140, 160],
            [190, 120],
            [220, 75],
            [292, 75],
            [322, 120],
            [372, 160],
            [402, 205],
            [415, 215],
            [95, 215],
        ],
        np.int32,
    )
    body_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(body_mask, [body_pts], 255)

    for y_idx in range(70, 220):
        factor = (y_idx - 70) / 150.0
        r = int(245 - 60 * factor)
        g = int(85 + 40 * factor)
        b = int(10 + 20 * factor)
        row_mask = body_mask[y_idx, :] > 0
        img[y_idx, row_mask] = (b, g, r, 255)

    cv2.polylines(img, [body_pts], True, (15, 15, 20, 255), 3)

    # 5. Kokpit / Ön Cam (Opak taban + harmanlanmış cam yansıması)
    windshield_pts = np.array([[195, 122], [222, 82], [290, 82], [317, 122]], np.int32)
    cv2.fillPoly(img, [windshield_pts], (45, 50, 65, 255))
    cv2.polylines(img, [windshield_pts], True, (20, 25, 30, 255), 2)

    # 6. LED Farlar ve Yarı Saydam Katman (yansıma + far halesi gövde alpha=255'i bozmaz)
    cv2.circle(img, (155, 175), 10, (255, 255, 230, 255), -1)
    cv2.circle(img, (155, 175), 6, (255, 255, 255, 255), -1)
    cv2.circle(img, (357, 175), 10, (255, 255, 230, 255), -1)
    cv2.circle(img, (357, 175), 6, (255, 255, 255, 255), -1)

    overlay = np.zeros((h, w, 4), dtype=np.uint8)
    cv2.line(overlay, (225, 88), (205, 118), (170, 190, 220, 180), 4)
    cv2.line(overlay, (235, 88), (218, 118), (170, 190, 220, 120), 2)
    cv2.circle(overlay, (155, 175), 14, (255, 220, 100, 100), 2)
    cv2.circle(overlay, (357, 175), 14, (255, 220, 100, 100), 2)
    _composite_overlay(img, overlay)

    # Ön Izgara
    grille_pts = np.array([[200, 185], [312, 185], [305, 208], [207, 208]], np.int32)
    cv2.fillPoly(img, [grille_pts], (15, 15, 18, 255))
    cv2.polylines(img, [grille_pts], True, (50, 50, 55, 255), 2)

    # 7. Yarış Numarası (#7)
    cv2.circle(img, (256, 152), 22, (245, 245, 250, 255), -1)
    cv2.circle(img, (256, 152), 22, (20, 20, 25, 255), 2)
    _draw_centered_text(img, "7", 256, 152, cv2.FONT_HERSHEY_DUPLEX, 0.9, (15, 15, 20, 255), 2)

    # 8. Arka Yüksek Rüzgarlık & Anten
    wing_pts = np.array([[160, 48], [352, 48], [358, 60], [154, 60]], np.int32)
    cv2.fillPoly(img, [wing_pts], (30, 30, 35, 255))
    cv2.polylines(img, [wing_pts], True, (65, 65, 75, 255), 2)
    cv2.line(img, (205, 60), (210, 78), (25, 25, 28, 255), 4)
    cv2.line(img, (307, 60), (302, 78), (25, 25, 28, 255), 4)

    cv2.line(img, (290, 75), (296, 25), (20, 20, 20, 255), 2)
    cv2.circle(img, (296, 25), 3, (255, 50, 50, 255), -1)

    _save_asset(filepath, img, w, h)
    return img


def generate_box_obstacle_sprite(filepath):
    """
    32x32x28 cm Karton Kutu Engel Sprite'ı (Class 1: box_obstacle)
    Koli bandı, barkod kargo etiketi, 'FRAGILE' damgası ve 3B izometrik derinlik.
    """
    w, h = 400, 400
    img = np.zeros((h, w, 4), dtype=np.uint8)

    # 1. Taban Zemin Gölgesi
    shadow = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(shadow, (200, 360), (160, 28), 0, 0, 360, 180, -1)
    shadow = cv2.GaussianBlur(shadow, (35, 35), 0)
    img[:, :, 3] = shadow

    # 2. İzometrik Karton Kutu Yüzeyleri
    pt_A = (200, 60)
    pt_B = (330, 120)
    pt_C = (200, 175)
    pt_D = (70, 120)
    pt_E = (200, 340)
    pt_F = (330, 285)
    pt_G = (70, 285)

    top_face = np.array([pt_A, pt_B, pt_C, pt_D], np.int32)
    cv2.fillPoly(img, [top_face], (155, 195, 230, 255))

    left_face = np.array([pt_D, pt_C, pt_E, pt_G], np.int32)
    cv2.fillPoly(img, [left_face], (105, 145, 185, 255))

    front_face = np.array([pt_C, pt_B, pt_F, pt_E], np.int32)
    cv2.fillPoly(img, [front_face], (125, 168, 208, 255))

    # 3 & 5. Yarı Saydam Koli Bandı ve FRAGILE Damgası (gövde alpha=255 korunarak RGB harmanlanır)
    overlay = np.zeros((h, w, 4), dtype=np.uint8)
    tape_top = np.array([(185, 90), (215, 90), (215, 175), (185, 175)], np.int32)
    cv2.fillPoly(overlay, [tape_top], (70, 120, 170, 200))

    tape_front = np.array([(185, 175), (215, 175), (215, 340), (185, 340)], np.int32)
    cv2.fillPoly(overlay, [tape_front], (60, 105, 155, 200))

    stamp_pts = np.array([[85, 160], [175, 195], [175, 235], [85, 200]], np.int32)
    cv2.polylines(overlay, [stamp_pts], True, (30, 30, 210, 225), 2)
    cv2.putText(overlay, "FRAGILE", (90, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 210, 235), 1, cv2.LINE_AA)
    cv2.arrowedLine(overlay, (110, 230), (110, 205), (30, 30, 200, 235), 2, tipLength=0.35)
    cv2.arrowedLine(overlay, (135, 230), (135, 205), (30, 30, 200, 235), 2, tipLength=0.35)
    _composite_overlay(img, overlay)

    # 4. Kargo Barkod Etiketi
    label_pts = np.array([[230, 205], [300, 175], [300, 235], [230, 265]], np.int32)
    cv2.fillPoly(img, [label_pts], (240, 245, 250, 255))
    cv2.polylines(img, [label_pts], True, (160, 160, 160, 255), 1)

    for offset_x in range(238, 292, 5):
        y_top = int(205 - (offset_x - 230) * 0.43) + 8
        y_bot = y_top + 26
        thick = 2 if (offset_x % 3 == 0) else 1
        cv2.line(img, (offset_x, y_top), (offset_x, y_bot), (20, 20, 20, 255), thick)

    # 6. Kutu Kenar Çizgileri
    edges = [
        (pt_A, pt_B), (pt_B, pt_C), (pt_C, pt_D), (pt_D, pt_A),
        (pt_C, pt_E), (pt_B, pt_F), (pt_D, pt_G),
        (pt_G, pt_E), (pt_E, pt_F),
    ]
    for p1, p2 in edges:
        cv2.line(img, p1, p2, (60, 90, 120, 255), 2)

    _save_asset(filepath, img, w, h)
    return img


def generate_traffic_cone_sprite(filepath, cone_color="orange"):
    """
    Yarış Trafik Konisi Sprite'ı (Class 2: traffic_cone)
    Kare kauçuk zemin plakası, reflektif çift beyaz şerit ve hacimsel gölgelendirme.
    """
    w, h = 360, 420
    img = np.zeros((h, w, 4), dtype=np.uint8)

    # 1. Zemin Gölgesi
    shadow = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(shadow, (180, 385), (140, 25), 0, 0, 360, 190, -1)
    shadow = cv2.GaussianBlur(shadow, (27, 27), 0)
    img[:, :, 3] = shadow

    if cone_color == "blue":
        c_main = (220, 100, 20, 255)
        c_light = (245, 140, 60, 255)
    elif cone_color == "yellow":
        c_main = (20, 210, 240, 255)
        c_light = (80, 240, 255, 255)
    else:
        c_main = (20, 110, 255, 255)
        c_light = (80, 160, 255, 255)

    # 2. Kauçuk Taban Plakası
    base_pts = np.array([[50, 360], [310, 360], [340, 388], [20, 388]], np.int32)
    cv2.fillPoly(img, [base_pts], (25, 25, 28, 255))
    cv2.polylines(img, [base_pts], True, (60, 60, 65, 255), 2)
    cv2.ellipse(img, (180, 362), (105, 16), 0, 0, 360, (15, 15, 18, 255), -1)

    # 3. Koni Gövdesi
    cone_pts = np.array([[162, 50], [198, 50], [295, 360], [65, 360]], np.int32)
    cv2.fillPoly(img, [cone_pts], c_main)

    # 4. Hacimsel Koni Işık Şeridi
    for y_idx in range(50, 360):
        progress = (y_idx - 50) / 310.0
        x_left = int(162 - progress * (162 - 65))
        x_right = int(198 + progress * (295 - 198))
        cone_w = x_right - x_left
        if cone_w > 0:
            highlight_x = int(x_left + cone_w * 0.32)
            cv2.line(img, (highlight_x, y_idx), (highlight_x + int(cone_w * 0.12), y_idx), c_light, 1)

    # 5. Çift Beyaz Reflektif Şerit
    s1_pts = np.array([[141, 130], [219, 130], [236, 180], [124, 180]], np.int32)
    cv2.fillPoly(img, [s1_pts], (235, 240, 245, 255))
    cv2.polylines(img, [s1_pts], True, (190, 195, 200, 255), 2)

    s2_pts = np.array([[112, 215], [248, 215], [268, 275], [92, 275]], np.int32)
    cv2.fillPoly(img, [s2_pts], (235, 240, 245, 255))
    cv2.polylines(img, [s2_pts], True, (190, 195, 200, 255), 2)

    # 6. Koni Tepesi
    cv2.ellipse(img, (180, 50), (18, 8), 0, 0, 360, c_main, -1)
    cv2.circle(img, (180, 48), 8, (15, 15, 20, 255), -1)
    cv2.polylines(img, [cone_pts], True, (15, 30, 80, 255), 2)

    _save_asset(filepath, img, w, h)
    return img


def generate_pedestrian_sprite(filepath):
    """
    Yaya Figürü Sprite'ı (Class 3: pedestrian)
    Yüksek görünürlüklü reflektif yelekli/ceketli, kot pantolonlu insan silueti.
    """
    w, h = 300, 520
    img = np.zeros((h, w, 4), dtype=np.uint8)

    # 1. Zemin Gölgesi
    shadow = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(shadow, (150, 500), (90, 20), 0, 0, 360, 180, -1)
    shadow = cv2.GaussianBlur(shadow, (25, 25), 0)
    img[:, :, 3] = shadow

    # 2. Ayakkabılar
    cv2.ellipse(img, (115, 492), (28, 12), -5, 0, 360, (30, 30, 35, 255), -1)
    cv2.rectangle(img, (95, 498), (140, 504), (240, 240, 245, 255), -1)
    cv2.ellipse(img, (185, 488), (26, 11), 8, 0, 360, (25, 25, 30, 255), -1)
    cv2.rectangle(img, (168, 493), (208, 499), (240, 240, 245, 255), -1)

    # 3. Bacaklar / Pantolon
    denim_color = (120, 65, 35, 255)
    denim_dark = (85, 45, 20, 255)
    left_leg = np.array([[105, 310], [145, 310], [132, 490], [100, 490]], np.int32)
    cv2.fillPoly(img, [left_leg], denim_color)
    cv2.polylines(img, [left_leg], True, denim_dark, 2)
    right_leg = np.array([[150, 310], [190, 310], [198, 485], [168, 485]], np.int32)
    cv2.fillPoly(img, [right_leg], denim_color)
    cv2.polylines(img, [right_leg], True, denim_dark, 2)

    # 4. Gövde / Güvenlik Yeleği
    hi_vis_color = (30, 230, 210, 255)
    torso_pts = np.array([[90, 145], [210, 145], [200, 320], [100, 320]], np.int32)
    cv2.fillPoly(img, [torso_pts], hi_vis_color)
    cv2.polylines(img, [torso_pts], True, (20, 150, 130, 255), 2)

    cv2.rectangle(img, (97, 220), (203, 238), (240, 245, 250, 255), -1)
    cv2.rectangle(img, (97, 265), (203, 283), (240, 245, 250, 255), -1)
    cv2.line(img, (135, 145), (135, 220), (240, 245, 250, 255), 10)
    cv2.line(img, (165, 145), (165, 220), (240, 245, 250, 255), 10)

    # Kollar
    left_arm = np.array([[90, 145], [105, 150], [80, 290], [60, 285]], np.int32)
    cv2.fillPoly(img, [left_arm], hi_vis_color)
    cv2.circle(img, (68, 298), 12, (150, 180, 220, 255), -1)

    right_arm = np.array([[210, 145], [195, 150], [225, 290], [245, 285]], np.int32)
    cv2.fillPoly(img, [right_arm], hi_vis_color)
    cv2.circle(img, (238, 298), 12, (150, 180, 220, 255), -1)

    # 5. Boyun, Kafa ve Şapka
    skin_color = (155, 185, 225, 255)
    cv2.rectangle(img, (140, 125), (160, 145), skin_color, -1)
    cv2.ellipse(img, (150, 95), (28, 35), 0, 0, 360, skin_color, -1)

    cap_pts = np.array([[120, 90], [180, 90], [185, 65], [115, 65]], np.int32)
    cv2.fillPoly(img, [cap_pts], (30, 30, 40, 255))
    cv2.ellipse(img, (150, 68), (30, 18), 0, 180, 360, (30, 30, 40, 255), -1)
    cv2.ellipse(img, (135, 85), (24, 6), -10, 0, 360, (20, 20, 25, 255), -1)

    _save_asset(filepath, img, w, h)
    return img


def generate_traffic_sign_sprite(filepath, sign_type="stop"):
    """
    Avrupa / BFMC Trafik Levhası Sprite Üreticisi:
    - "stop", "park", "speed", "speed_30", "crosswalk", "priority",
      "highway_entry", "highway_exit", "no_entry", "yield", "roundabout", "one_way".
    """
    w, h = 400, 520
    img = np.zeros((h, w, 4), dtype=np.uint8)

    # 1. Zemin Gölgesi
    shadow = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(shadow, (200, 500), (60, 15), 0, 0, 360, 180, -1)
    shadow = cv2.GaussianBlur(shadow, (21, 21), 0)
    img[:, :, 3] = shadow

    # 2. Galvanizli Gri Metal Direk
    pole_color = (180, 185, 195, 255)
    pole_shadow = (120, 125, 135, 255)
    cv2.rectangle(img, (193, 220), (207, 500), pole_color, -1)
    cv2.line(img, (204, 220), (204, 500), pole_shadow, 2)
    cv2.rectangle(img, (180, 495), (220, 504), (100, 105, 115, 255), -1)
    cv2.circle(img, (186, 500), 2, (30, 30, 30, 255), -1)
    cv2.circle(img, (214, 500), 2, (30, 30, 30, 255), -1)

    # 3. Levha Çizimi
    cx, cy = 200, 140
    if sign_type == "stop":
        radius = 115
        angles = np.linspace(22.5, 382.5, 9)[:-1]
        pts = [[int(cx + radius * np.cos(np.radians(a))), int(cy + radius * np.sin(np.radians(a)))] for a in angles]
        cv2.fillPoly(img, [np.array(pts, np.int32)], (25, 25, 220, 255))
        inner_pts = [
            [int(cx + (radius - 8) * np.cos(np.radians(a))), int(cy + (radius - 8) * np.sin(np.radians(a)))]
            for a in angles
        ]
        cv2.polylines(img, [np.array(inner_pts, np.int32)], True, (250, 250, 255, 255), 4)
        _draw_centered_text(img, "STOP", cx, cy, cv2.FONT_HERSHEY_DUPLEX, 1.9, (255, 255, 255, 255), 6)

    elif sign_type == "park":
        size = 110
        cv2.rectangle(img, (cx - size, cy - size), (cx + size, cy + size), (220, 110, 15, 255), -1)
        cv2.rectangle(img, (cx - size + 6, cy - size + 6), (cx + size - 6, cy + size - 6), (255, 255, 255, 255), 4)
        _draw_centered_text(img, "P", cx, cy, cv2.FONT_HERSHEY_SIMPLEX, 4.2, (255, 255, 255, 255), 10)

    elif sign_type in ("speed", "speed_30"):
        radius = 110
        cv2.circle(img, (cx, cy), radius, (245, 245, 250, 255), -1)
        cv2.circle(img, (cx, cy), radius, (25, 25, 220, 255), 16)
        label = "30" if sign_type == "speed_30" else "20"
        _draw_centered_text(img, label, cx, cy, cv2.FONT_HERSHEY_DUPLEX, 2.7, (20, 20, 20, 255), 7)

    elif sign_type == "crosswalk":
        size = 110
        cv2.rectangle(img, (cx - size, cy - size), (cx + size, cy + size), (210, 95, 10, 255), -1)
        cv2.rectangle(img, (cx - size + 6, cy - size + 6), (cx + size - 6, cy + size - 6), (255, 255, 255, 255), 4)
        tri_pts = np.array([[cx, cy - 82], [cx - 88, cy + 78], [cx + 88, cy + 78]], np.int32)
        cv2.fillPoly(img, [tri_pts], (250, 250, 255, 255))
        for zx in range(cx - 56, cx + 60, 24):
            cv2.rectangle(img, (zx, cy + 48), (zx + 14, cy + 70), (25, 25, 30, 255), -1)
        cv2.circle(img, (cx, cy - 22), 11, (25, 25, 30, 255), -1)
        cv2.line(img, (cx, cy - 10), (cx - 6, cy + 20), (25, 25, 30, 255), 8)
        cv2.line(img, (cx - 6, cy + 20), (cx - 22, cy + 46), (25, 25, 30, 255), 7)
        cv2.line(img, (cx - 6, cy + 20), (cx + 16, cy + 46), (25, 25, 30, 255), 7)
        cv2.line(img, (cx - 22, cy + 4), (cx + 18, cy - 2), (25, 25, 30, 255), 6)

    elif sign_type == "priority":
        outer_r = 118
        inner_r = 78
        outer_pts = np.array([[cx, cy - outer_r], [cx + outer_r, cy], [cx, cy + outer_r], [cx - outer_r, cy]], np.int32)
        inner_pts = np.array([[cx, cy - inner_r], [cx + inner_r, cy], [cx, cy + inner_r], [cx - inner_r, cy]], np.int32)
        cv2.fillPoly(img, [outer_pts], (250, 250, 255, 255))
        cv2.polylines(img, [outer_pts], True, (30, 30, 35, 255), 4)
        cv2.fillPoly(img, [inner_pts], (15, 215, 255, 255))
        cv2.polylines(img, [inner_pts], True, (30, 30, 35, 255), 3)

    elif sign_type in ("highway_entry", "highway_exit"):
        size_x, size_y = 105, 115
        cv2.rectangle(img, (cx - size_x, cy - size_y), (cx + size_x, cy + size_y), (45, 145, 20, 255), -1)
        cv2.rectangle(img, (cx - size_x + 6, cy - size_y + 6), (cx + size_x - 6, cy + size_y - 6), (255, 255, 255, 255), 4)
        left_lane = np.array([[cx - 18, cy - 75], [cx - 8, cy - 75], [cx - 18, cy + 90], [cx - 58, cy + 90]], np.int32)
        right_lane = np.array([[cx + 8, cy - 75], [cx + 18, cy - 75], [cx + 58, cy + 90], [cx + 18, cy + 90]], np.int32)
        cv2.fillPoly(img, [left_lane], (255, 255, 255, 255))
        cv2.fillPoly(img, [right_lane], (255, 255, 255, 255))
        cv2.rectangle(img, (cx - 78, cy - 28), (cx + 78, cy - 12), (255, 255, 255, 255), -1)
        if sign_type == "highway_exit":
            slash_pts = np.array(
                [
                    [cx - size_x + 8, cy + size_y - 24],
                    [cx - size_x + 28, cy + size_y - 8],
                    [cx + size_x - 8, cy - size_y + 24],
                    [cx + size_x - 28, cy - size_y + 8],
                ],
                np.int32,
            )
            cv2.fillPoly(img, [slash_pts], (25, 25, 230, 255))

    elif sign_type == "no_entry":
        radius = 112
        cv2.circle(img, (cx, cy), radius, (250, 250, 255, 255), -1)
        cv2.circle(img, (cx, cy), radius - 8, (25, 25, 225, 255), -1)
        cv2.rectangle(img, (cx - 78, cy - 22), (cx + 78, cy + 22), (255, 255, 255, 255), -1)

    elif sign_type == "yield":
        # Avrupa Yol Ver (Ters Kırmızı-Beyaz Üçgen)
        outer_tri = np.array([[cx - 116, cy - 92], [cx + 116, cy - 92], [cx, cy + 108]], np.int32)
        inner_tri = np.array([[cx - 80, cy - 71], [cx + 80, cy - 71], [cx, cy + 68]], np.int32)
        cv2.fillPoly(img, [outer_tri], (25, 25, 225, 255))
        cv2.polylines(img, [outer_tri], True, (250, 250, 255, 255), 4)
        cv2.fillPoly(img, [inner_tri], (250, 250, 255, 255))

    elif sign_type == "roundabout":
        # Avrupa Mavi Daire Kavşak Tabelası (3 beyaz dönel ok)
        radius = 112
        cv2.circle(img, (cx, cy), radius, (250, 250, 255, 255), -1)
        cv2.circle(img, (cx, cy), radius - 6, (220, 110, 15, 255), -1)
        ring_r = 58
        for start_deg in (30, 150, 270):
            end_deg = start_deg + 82
            cv2.ellipse(img, (cx, cy), (ring_r, ring_r), 0, start_deg, end_deg, (255, 255, 255, 255), 12, cv2.LINE_AA)
            tip_rad = np.radians(start_deg)
            tx = int(cx + ring_r * np.cos(tip_rad))
            ty = int(cy + ring_r * np.sin(tip_rad))
            # Saat yönü tersi teğet vektör: (sin, -cos)
            tan_x, tan_y = np.sin(tip_rad), -np.cos(tip_rad)
            rad_x, rad_y = np.cos(tip_rad), np.sin(tip_rad)
            arrow_pts = np.array(
                [
                    [int(tx + 18 * tan_x), int(ty + 18 * tan_y)],
                    [int(tx - 8 * tan_x + 15 * rad_x), int(ty - 8 * tan_y + 15 * rad_y)],
                    [int(tx - 8 * tan_x - 15 * rad_x), int(ty - 8 * tan_y - 15 * rad_y)],
                ],
                np.int32,
            )
            cv2.fillPoly(img, [arrow_pts], (255, 255, 255, 255))

    elif sign_type == "one_way":
        # Avrupa Tek Yön Mavi Dikdörtgen Tabela (Yukarı Beyaz Ok)
        size_x, size_y = 104, 114
        cv2.rectangle(img, (cx - size_x, cy - size_y), (cx + size_x, cy + size_y), (220, 110, 15, 255), -1)
        cv2.rectangle(img, (cx - size_x + 6, cy - size_y + 6), (cx + size_x - 6, cy + size_y - 6), (255, 255, 255, 255), 4)
        arrow_poly = np.array(
            [
                [cx, cy - 82],
                [cx + 46, cy - 22],
                [cx + 18, cy - 22],
                [cx + 18, cy + 82],
                [cx - 18, cy + 82],
                [cx - 18, cy - 22],
                [cx - 46, cy - 22],
            ],
            np.int32,
        )
        cv2.fillPoly(img, [arrow_poly], (255, 255, 255, 255))

    _save_asset(filepath, img, w, h)
    return img


def generate_traffic_light_sprite(filepath, active_state="red"):
    """
    Üç Lambalı Trafik Işığı Sprite'ı (Class 11: traffic_light, 14: light_red, 15: light_yellow, 16: light_green)
    """
    w, h = 360, 540
    img = np.zeros((h, w, 4), dtype=np.uint8)

    shadow = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(shadow, (180, 515), (65, 16), 0, 0, 360, 180, -1)
    shadow = cv2.GaussianBlur(shadow, (21, 21), 0)
    img[:, :, 3] = shadow

    cv2.rectangle(img, (172, 310), (188, 515), (150, 155, 165, 255), -1)
    cv2.rectangle(img, (112, 35), (248, 320), (28, 30, 35, 255), -1)
    cv2.rectangle(img, (112, 35), (248, 320), (85, 90, 100, 255), 4)

    r_col = (30, 30, 255, 255) if active_state == "red" else (25, 25, 75, 255)
    y_col = (20, 220, 255, 255) if active_state == "yellow" else (20, 65, 75, 255)
    g_col = (40, 245, 60, 255) if active_state == "green" else (25, 70, 30, 255)

    for cy_lamp, col, is_on in [
        (90, r_col, active_state == "red"),
        (178, y_col, active_state == "yellow"),
        (266, g_col, active_state == "green"),
    ]:
        cv2.circle(img, (180, cy_lamp), 34, (15, 15, 18, 255), -1)
        cv2.circle(img, (180, cy_lamp), 28, col, -1)
        if is_on:
            cv2.circle(img, (180, cy_lamp), 36, col, 3)
            cv2.circle(img, (170, cy_lamp - 8), 8, (240, 250, 255, 255), -1)

    _save_asset(filepath, img, w, h)
    return img


def generate_zebra_crossing_sprite(filepath):
    """Yaya Geçidi Zebra Çizgisi Sprite'ı (Class 13: zebra_crossing)"""
    w, h = 512, 220
    img = np.zeros((h, w, 4), dtype=np.uint8)
    for x in range(24, w - 24, 68):
        pts = np.array([[x + 12, 35], [x + 48, 35], [x + 56, 185], [x + 4, 185]], np.int32)
        cv2.fillPoly(img, [pts], (240, 242, 245, 235))
        cv2.polylines(img, [pts], True, (180, 185, 190, 255), 2)
    _save_asset(filepath, img, w, h)
    return img


def generate_environment_textures(asset_dir="assets", force=False):
    """
    Pist zemin (monokrom asfalt), kaldırım bordürü ve yatay döşenebilir sarı/siyah chevron bariyer dokularını üretir.
    """
    asset_dir = ensure_asset_dir(asset_dir)

    # 1. Monokrom Asfalt Dokusu (Seamless Gray Asphalt - renkli gürültü yok)
    asphalt_path = os.path.join(asset_dir, "asphalt.png")
    if force or not os.path.exists(asphalt_path):
        rng = np.random.default_rng(42)
        gray = rng.normal(55.0, 6.0, (256, 256)).clip(35, 80).astype(np.uint8)
        pebbles = rng.integers(0, 100, (256, 256)) < 4
        gray[pebbles] = rng.integers(90, 130, size=int(np.sum(pebbles)), dtype=np.uint8)
        asphalt = np.repeat(gray[:, :, None], 3, axis=2)
        imwrite_unicode(asphalt_path, asphalt)

    # 2. FIA Kırmızı-Beyaz Kerb / Kaldırım Dokusu
    curb_path = os.path.join(asset_dir, "curb_red_white.png")
    if force or not os.path.exists(curb_path):
        curb = np.zeros((64, 256, 3), dtype=np.uint8)
        for i in range(0, 256, 64):
            curb[:, i : i + 32] = (30, 30, 225)
            curb[:, i + 32 : i + 64] = (245, 245, 250)
        curb[0:4, :] = (curb[0:4, :].astype(np.float32) * 1.25).clip(0, 255).astype(np.uint8)
        curb[-4:, :] = (curb[-4:, :].astype(np.float32) * 0.70).clip(0, 255).astype(np.uint8)
        imwrite_unicode(curb_path, curb)

    # 3. Yatay Döşenebilir Sarı/Siyah Güvenlik Chevron Bariyer Dokusu (256px % 64px == 0)
    wall_path = os.path.join(asset_dir, "wall_barrier.png")
    if force or not os.path.exists(wall_path):
        wall_h, wall_w = 128, 256
        yy, xx = np.mgrid[0:wall_h, 0:wall_w]
        chevron_mask = ((xx + np.abs(yy - wall_h // 2)) % 64) < 32
        wall = np.empty((wall_h, wall_w, 3), dtype=np.uint8)
        wall[chevron_mask] = (0, 205, 255)    # Güvenlik sarısı (BGR)
        wall[~chevron_mask] = (25, 25, 28)    # Koyu antrasit/siyah
        wall[0:6, :] = (230, 230, 230)
        wall[-8:, :] = (55, 55, 60)
        imwrite_unicode(wall_path, wall)


def build_all_assets(asset_dir="assets", force=False):
    """
    Tüm sprite ve dokuları sırayla kontrol eder ve eksik olanları üretir.
    Mevcut `assets/*_alpha.png` dosyalarına dokunmaz.
    """
    configure_windows_console_utf8()
    asset_dir = ensure_asset_dir(asset_dir)

    assets_to_build = {
        "rc_car.png": lambda p: generate_rc_car_sprite(p),
        "box_obstacle.png": lambda p: generate_box_obstacle_sprite(p),
        "traffic_cone.png": lambda p: generate_traffic_cone_sprite(p, "orange"),
        "traffic_cone_blue.png": lambda p: generate_traffic_cone_sprite(p, "blue"),
        "traffic_cone_yellow.png": lambda p: generate_traffic_cone_sprite(p, "yellow"),
        "pedestrian.png": lambda p: generate_pedestrian_sprite(p),
        "traffic_sign.png": lambda p: generate_traffic_sign_sprite(p, "stop"),
        "sign_stop.png": lambda p: generate_traffic_sign_sprite(p, "stop"),
        "sign_crosswalk.png": lambda p: generate_traffic_sign_sprite(p, "crosswalk"),
        "traffic_sign_park.png": lambda p: generate_traffic_sign_sprite(p, "park"),
        "sign_parking.png": lambda p: generate_traffic_sign_sprite(p, "park"),
        "sign_priority.png": lambda p: generate_traffic_sign_sprite(p, "priority"),
        "sign_highway_entry.png": lambda p: generate_traffic_sign_sprite(p, "highway_entry"),
        "sign_highway_exit.png": lambda p: generate_traffic_sign_sprite(p, "highway_exit"),
        "sign_no_entry.png": lambda p: generate_traffic_sign_sprite(p, "no_entry"),
        "sign_yield.png": lambda p: generate_traffic_sign_sprite(p, "yield"),
        "sign_roundabout.png": lambda p: generate_traffic_sign_sprite(p, "roundabout"),
        "sign_one_way.png": lambda p: generate_traffic_sign_sprite(p, "one_way"),
        "sign_speed_30.png": lambda p: generate_traffic_sign_sprite(p, "speed_30"),
        "traffic_sign_speed.png": lambda p: generate_traffic_sign_sprite(p, "speed"),
        "traffic_light.png": lambda p: generate_traffic_light_sprite(p, "red"),
        "light_red.png": lambda p: generate_traffic_light_sprite(p, "red"),
        "light_yellow.png": lambda p: generate_traffic_light_sprite(p, "yellow"),
        "light_green.png": lambda p: generate_traffic_light_sprite(p, "green"),
        "zebra_crossing.png": lambda p: generate_zebra_crossing_sprite(p),
    }

    for name, func in assets_to_build.items():
        if name.endswith("_alpha.png"):
            continue
        filepath = os.path.join(asset_dir, name)
        if force or not os.path.exists(filepath):
            func(filepath)

    generate_environment_textures(asset_dir, force=force)
    print("[+] Tüm simülatör sprite ve dokuları başarıyla hazırlandı.")


if __name__ == "__main__":
    build_all_assets()
