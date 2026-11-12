"""
Otonom 1:10 RC Araç Simülatörü - Gerçekçi Doku ve Sprite Üretici
Kanonik YOLO11 dedektörünün (models/best_detector.onnx) tanıyabileceği,
yüksek çözünürlüklü, fotogerçekçi RGBA sprite ve dokuları üretir.
"""

import os
import cv2
import numpy as np


def ensure_asset_dir(asset_dir="assets"):
    os.makedirs(asset_dir, exist_ok=True)
    return asset_dir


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

    # 2. Kauçuk Yarış Lastikleri (Geniş 1:10 Slicks)
    # Sol Ön, Sağ Ön, Sol Arka, Sağ Arka (Ön-Çapraz Görünüm)
    tire_color = (25, 25, 25, 255)
    rim_color = (190, 195, 205, 255)
    tires = [
        # (cx, cy, rx, ry)
        (75, 175, 38, 55),    # Arka Sol Lastik
        (135, 185, 32, 50),   # Ön Sol Lastik
        (375, 185, 32, 50),   # Ön Sağ Lastik
        (435, 175, 38, 55),   # Arka Sağ Lastik
    ]
    for cx, cy, rx, ry in tires:
        cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, tire_color, -1)
        # Jant detayı
        cv2.ellipse(img, (cx, cy), (rx // 2, ry // 2), 0, 0, 360, rim_color, -1)
        cv2.circle(img, (cx, cy), 6, (40, 40, 40, 255), -1)
        # Bijonlar
        for a in range(0, 360, 60):
            rad = np.radians(a)
            bx = int(cx + (rx // 3) * np.cos(rad))
            by = int(cy + (ry // 3) * np.sin(rad))
            cv2.circle(img, (bx, by), 2, (15, 15, 15, 255), -1)

    # 3. RC Şasi ve Ön Splitter / Karbon Fiber Difüzör
    splitter_pts = np.array([
        [100, 215], [412, 215], [430, 228], [82, 228]
    ], np.int32)
    cv2.fillPoly(img, [splitter_pts], (20, 20, 22, 255))
    cv2.polylines(img, [splitter_pts], True, (45, 45, 50, 255), 2)

    # 4. Aerodinamik Gövde (Ana Karoser - Yarış Mavisi / Neon Turuncu Çift Ton)
    body_pts = np.array([
        [110, 205],  # Ön Sol Tampon
        [140, 160],  # Ön Kaput Başlangıcı
        [190, 120],  # Ön Cam Tabanı
        [220, 75],   # Ön Cam Tepesi / Tavan
        [292, 75],   # Tavan Arkası
        [322, 120],  # Arka Cam Tabanı
        [372, 160],  # Ön Sağ Kaput
        [402, 205],  # Ön Sağ Tampon
        [415, 215],  # Sağ Etek
        [95, 215]    # Sol Etek
    ], np.int32)

    # Gövde Temel Rengi (Canlı Yarış Turuncusu ve Şeritler)
    body_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(body_mask, [body_pts], 255)

    # Gradyan Dolgu (Işık Üstten Geliyor)
    for y_idx in range(70, 220):
        factor = (y_idx - 70) / 150.0
        r = int(245 - 60 * factor)
        g = int(85 + 40 * factor)
        b = int(10 + 20 * factor)
        row_mask = (body_mask[y_idx, :] > 0)
        img[y_idx, row_mask] = (b, g, r, 255)

    # Gövde Konturları
    cv2.polylines(img, [body_pts], True, (15, 15, 20, 255), 3)

    # 5. Kokpit / Ön Cam (Tinted Glass + Yansıma)
    windshield_pts = np.array([
        [195, 122], [222, 82], [290, 82], [317, 122]
    ], np.int32)
    cv2.fillPoly(img, [windshield_pts], (45, 50, 65, 240))
    cv2.polylines(img, [windshield_pts], True, (20, 25, 30, 255), 2)

    # Cam Işık Yansıması (Diagonal Parlama)
    cv2.line(img, (225, 88), (205, 118), (170, 190, 220, 180), 4)
    cv2.line(img, (235, 88), (218, 118), (170, 190, 220, 120), 2)

    # 6. LED Farlar ve Izgara (YOLO'nun RC Aracı Önden Kolay Tanıması İçin)
    # Sol Far
    cv2.circle(img, (155, 175), 10, (255, 255, 230, 255), -1)
    cv2.circle(img, (155, 175), 6, (255, 255, 255, 255), -1)
    cv2.circle(img, (155, 175), 14, (255, 220, 100, 100), 2)
    # Sağ Far
    cv2.circle(img, (357, 175), 10, (255, 255, 230, 255), -1)
    cv2.circle(img, (357, 175), 6, (255, 255, 255, 255), -1)
    cv2.circle(img, (357, 175), 14, (255, 220, 100, 100), 2)

    # Ön Izgara
    grille_pts = np.array([[200, 185], [312, 185], [305, 208], [207, 208]], np.int32)
    cv2.fillPoly(img, [grille_pts], (15, 15, 18, 255))
    cv2.polylines(img, [grille_pts], True, (50, 50, 55, 255), 2)

    # 7. Yarış Numarası (#7) ve Livery Çıkartmaları
    cv2.circle(img, (256, 152), 22, (245, 245, 250, 255), -1)
    cv2.circle(img, (256, 152), 22, (20, 20, 25, 255), 2)
    cv2.putText(img, "7", (248, 161), cv2.FONT_HERSHEY_DUPLEX, 0.9, (15, 15, 20, 255), 2, cv2.LINE_AA)

    # 8. Arka Yüksek Rüzgarlık (Rear Wing - Karbon Fiber)
    wing_pts = np.array([
        [160, 48], [352, 48], [358, 60], [154, 60]
    ], np.int32)
    cv2.fillPoly(img, [wing_pts], (30, 30, 35, 255))
    cv2.polylines(img, [wing_pts], True, (65, 65, 75, 255), 2)
    # Kanat ayakları
    cv2.line(img, (205, 60), (210, 78), (25, 25, 28, 255), 4)
    cv2.line(img, (307, 60), (302, 78), (25, 25, 28, 255), 4)

    # RC Anteni (Klasik 2.4GHz Stubby Anten)
    cv2.line(img, (290, 75), (296, 25), (20, 20, 20, 255), 2)
    cv2.circle(img, (296, 25), 3, (255, 50, 50, 255), -1)

    cv2.imwrite(filepath, img)
    print(f"[*] Üretildi: {filepath} ({w}x{h})")
    return img


def generate_box_obstacle_sprite(filepath):
    """
    35x32x30 cm Karton Kutu Engel Sprite'ı (Class 1: box_obstacle)
    Koli bandı, barkod kargo etiketi, 'FRAGILE' damgası, oluklu mukavva dokusu
    ve 3B izometrik derinlik.
    """
    w, h = 400, 400
    img = np.zeros((h, w, 4), dtype=np.uint8)

    # 1. Taban Zemin Gölgesi
    shadow = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(shadow, (200, 360), (160, 28), 0, 0, 360, 180, -1)
    shadow = cv2.GaussianBlur(shadow, (35, 35), 0)
    img[:, :, 3] = shadow

    # 2. İzometrik Karton Kutu Yüzeyleri: Üst, Sol Yan, Ön
    # Noktalar:
    # A (üst tepe): (200, 60)
    # B (üst sağ): (330, 120)
    # C (ön orta üst): (200, 175)
    # D (üst sol): (70, 120)
    # E (ön orta alt): (200, 340)
    # F (sağ alt): (330, 285)
    # G (sol alt): (70, 285)
    pt_A = (200, 60)
    pt_B = (330, 120)
    pt_C = (200, 175)
    pt_D = (70, 120)
    pt_E = (200, 340)
    pt_F = (330, 285)
    pt_G = (70, 285)

    # Üst Kapak (En Açık Kraft Rengi)
    top_face = np.array([pt_A, pt_B, pt_C, pt_D], np.int32)
    cv2.fillPoly(img, [top_face], (155, 195, 230, 255))  # BGR = açık kraft

    # Sol Yan Yüz (Gölgede - Daha Koyu Kraft)
    left_face = np.array([pt_D, pt_C, pt_E, pt_G], np.int32)
    cv2.fillPoly(img, [left_face], (105, 145, 185, 255))

    # Sağ/Ön Yüz (Doğrudan Işık Alan Ön Yüz - Orta Kraft)
    front_face = np.array([pt_C, pt_B, pt_F, pt_E], np.int32)
    cv2.fillPoly(img, [front_face], (125, 168, 208, 255))

    # 3. Koli Bandı (Şeffaf Kahverengi Bant - Üst Ortadan Öne Doğru)
    tape_top = np.array([
        (185, 90), (215, 90), (215, 175), (185, 175)
    ], np.int32)
    cv2.fillPoly(img, [tape_top], (70, 120, 170, 220))

    tape_front = np.array([
        (185, 175), (215, 175), (215, 340), (185, 340)
    ], np.int32)
    cv2.fillPoly(img, [tape_front], (60, 105, 155, 220))

    # 4. Kargo Barkod Etiketi (Sağ Ön Yüze Yapışık)
    # Perspektif etiket
    label_pts = np.array([
        [230, 205], [300, 175], [300, 235], [230, 265]
    ], np.int32)
    cv2.fillPoly(img, [label_pts], (240, 245, 250, 255))
    cv2.polylines(img, [label_pts], True, (160, 160, 160, 255), 1)

    # Barkod çizgileri
    for offset_x in range(238, 292, 5):
        y_top = int(205 - (offset_x - 230) * 0.43) + 8
        y_bot = y_top + 26
        thick = 2 if (offset_x % 3 == 0) else 1
        cv2.line(img, (offset_x, y_top), (offset_x, y_bot), (20, 20, 20, 255), thick)

    # 5. Kırmızı "FRAGILE" / Kırılır Damgası ve Oklar
    stamp_pts = np.array([[85, 160], [175, 195], [175, 235], [85, 200]], np.int32)
    cv2.polylines(img, [stamp_pts], True, (30, 30, 210, 230), 2)
    cv2.putText(img, "FRAGILE", (90, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 210, 240), 1, cv2.LINE_AA)
    # İki yukarı yönlü ok
    cv2.arrowedLine(img, (110, 230), (110, 205), (30, 30, 200, 240), 2, tipLength=0.35)
    cv2.arrowedLine(img, (135, 230), (135, 205), (30, 30, 200, 240), 2, tipLength=0.35)

    # 6. Kutu Kenar Çizgileri ve Köşe Pahları
    edges = [
        (pt_A, pt_B), (pt_B, pt_C), (pt_C, pt_D), (pt_D, pt_A),
        (pt_C, pt_E), (pt_B, pt_F), (pt_D, pt_G),
        (pt_G, pt_E), (pt_E, pt_F)
    ]
    for p1, p2 in edges:
        cv2.line(img, p1, p2, (60, 90, 120, 255), 2)

    cv2.imwrite(filepath, img)
    print(f"[*] Üretildi: {filepath} ({w}x{h})")
    return img


def generate_traffic_cone_sprite(filepath, cone_color="orange"):
    """
    Yarış Trafik Konisi Sprite'ı (Class 2: traffic_cone)
    Kare kauçuk zemin plakası, reflektif çift beyaz şerit,
    parlak gövde konisi ve hacimsel gölgelendirme.
    """
    w, h = 360, 420
    img = np.zeros((h, w, 4), dtype=np.uint8)

    # 1. Zemin Gölgesi
    shadow = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(shadow, (180, 385), (140, 25), 0, 0, 360, 190, -1)
    shadow = cv2.GaussianBlur(shadow, (27, 27), 0)
    img[:, :, 3] = shadow

    # Renk Paleti: orange / blue / yellow
    if cone_color == "blue":
        c_dark = (160, 60, 10, 255)
        c_main = (220, 100, 20, 255)
        c_light = (245, 140, 60, 255)
    elif cone_color == "yellow":
        c_dark = (10, 160, 180, 255)
        c_main = (20, 210, 240, 255)
        c_light = (80, 240, 255, 255)
    else:  # Standart Güvenlik Turuncusu
        c_dark = (10, 80, 210, 255)
        c_main = (20, 110, 255, 255)
        c_light = (80, 160, 255, 255)

    # 2. Ağır Siyah Kauçuk Taban Plakası
    base_pts = np.array([
        [50, 360], [310, 360], [340, 388], [20, 388]
    ], np.int32)
    cv2.fillPoly(img, [base_pts], (25, 25, 28, 255))
    cv2.polylines(img, [base_pts], True, (60, 60, 65, 255), 2)
    # Taban İç Oyuğu
    cv2.ellipse(img, (180, 362), (105, 16), 0, 0, 360, (15, 15, 18, 255), -1)

    # 3. Koni Gövdesi (Üstten Taban Genişleyen Trapezoid)
    cone_pts = np.array([
        [162, 50], [198, 50], [295, 360], [65, 360]
    ], np.int32)
    cv2.fillPoly(img, [cone_pts], c_main)

    # 4. Hacimsel Koni Gölgelendirmesi (Sol taraf ışık, sağ taraf gölge)
    cone_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(cone_mask, [cone_pts], 255)

    # Sol Işık Şeridi
    for y_idx in range(50, 360):
        # Sol kenar x ve sağ kenar x
        progress = (y_idx - 50) / 310.0
        x_left = int(162 - progress * (162 - 65))
        x_right = int(198 + progress * (295 - 198))
        width = x_right - x_left
        if width > 0:
            # Işık çizgisi x_left + width * 0.35
            highlight_x = int(x_left + width * 0.32)
            cv2.line(img, (highlight_x, y_idx), (highlight_x + int(width * 0.12), y_idx), c_light, 1)

    # 5. Çift Beyaz Reflektif Şerit (Mikroprizmatik Şeritler)
    # Şerit 1 (Üst Reflektif Bant: y=130 - 180)
    s1_pts = np.array([
        [141, 130], [219, 130], [236, 180], [124, 180]
    ], np.int32)
    cv2.fillPoly(img, [s1_pts], (235, 240, 245, 255))
    # Reflektif şerit mikro dokusu
    cv2.polylines(img, [s1_pts], True, (190, 195, 200, 255), 2)

    # Şerit 2 (Alt Reflektif Bant: y=215 - 275)
    s2_pts = np.array([
        [112, 215], [248, 215], [268, 275], [92, 275]
    ], np.int32)
    cv2.fillPoly(img, [s2_pts], (235, 240, 245, 255))
    cv2.polylines(img, [s2_pts], True, (190, 195, 200, 255), 2)

    # 6. Koni Tepesi (Yuvarlatılmış Başlık)
    cv2.ellipse(img, (180, 50), (18, 8), 0, 0, 360, c_main, -1)
    cv2.circle(img, (180, 48), 8, (15, 15, 20, 255), -1)  # Koni tepe deliği

    # Dış Kontur Çizgisi
    cv2.polylines(img, [cone_pts], True, (15, 30, 80, 255), 2)

    cv2.imwrite(filepath, img)
    print(f"[*] Üretildi: {filepath} ({w}x{h})")
    return img


def generate_pedestrian_sprite(filepath):
    """
    Yaya Figürü Sprite'ı (Class 3: pedestrian)
    Yüksek görünürlüklü reflektif yelekli/ceketli, kot pantolonlu,
    yürüyüş pozunda gerçekçi insan silueti.
    """
    w, h = 300, 520
    img = np.zeros((h, w, 4), dtype=np.uint8)

    # 1. Zemin Gölgesi
    shadow = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(shadow, (150, 500), (90, 20), 0, 0, 360, 180, -1)
    shadow = cv2.GaussianBlur(shadow, (25, 25), 0)
    img[:, :, 3] = shadow

    # 2. Ayakkabılar (Spor Ayakkabılar)
    # Sol Ayak (Önde)
    cv2.ellipse(img, (115, 492), (28, 12), -5, 0, 360, (30, 30, 35, 255), -1)
    cv2.rectangle(img, (95, 498), (140, 504), (240, 240, 245, 255), -1)
    # Sağ Ayak (Hafif Arkada)
    cv2.ellipse(img, (185, 488), (26, 11), 8, 0, 360, (25, 25, 30, 255), -1)
    cv2.rectangle(img, (168, 493), (208, 499), (240, 240, 245, 255), -1)

    # 3. Bacaklar / Pantolon (Koyu Mavi Denim)
    denim_color = (120, 65, 35, 255)
    denim_dark = (85, 45, 20, 255)
    # Sol Bacak
    left_leg = np.array([[105, 310], [145, 310], [132, 490], [100, 490]], np.int32)
    cv2.fillPoly(img, [left_leg], denim_color)
    cv2.polylines(img, [left_leg], True, denim_dark, 2)
    # Sağ Bacak
    right_leg = np.array([[150, 310], [190, 310], [198, 485], [168, 485]], np.int32)
    cv2.fillPoly(img, [right_leg], denim_color)
    cv2.polylines(img, [right_leg], True, denim_dark, 2)

    # 4. Gövde / Güvenlik Yeleği (Yüksek Görünürlüklü Neon Sarı-Yeşil Ceket)
    hi_vis_color = (30, 230, 210, 255)  # Canlı limon sarısı
    torso_pts = np.array([
        [90, 145],   # Sol Omuz
        [210, 145],  # Sağ Omuz
        [200, 320],  # Sağ Bel
        [100, 320]   # Sol Bel
    ], np.int32)
    cv2.fillPoly(img, [torso_pts], hi_vis_color)
    cv2.polylines(img, [torso_pts], True, (20, 150, 130, 255), 2)

    # Gövde Üzerinde Gümüş Reflektif Şeritler
    cv2.rectangle(img, (97, 220), (203, 238), (240, 245, 250, 255), -1)
    cv2.rectangle(img, (97, 265), (203, 283), (240, 245, 250, 255), -1)
    cv2.line(img, (135, 145), (135, 220), (240, 245, 250, 255), 10)
    cv2.line(img, (165, 145), (165, 220), (240, 245, 250, 255), 10)

    # Kollar
    # Sol Kol (Yanda sarkık)
    left_arm = np.array([[90, 145], [105, 150], [80, 290], [60, 285]], np.int32)
    cv2.fillPoly(img, [left_arm], hi_vis_color)
    cv2.circle(img, (68, 298), 12, (150, 180, 220, 255), -1)  # Sol El (Ten Rengi)

    # Sağ Kol
    right_arm = np.array([[210, 145], [195, 150], [225, 290], [245, 285]], np.int32)
    cv2.fillPoly(img, [right_arm], hi_vis_color)
    cv2.circle(img, (238, 298), 12, (150, 180, 220, 255), -1)  # Sağ El

    # 5. Boyun ve Kafa
    skin_color = (155, 185, 225, 255)
    cv2.rectangle(img, (140, 125), (160, 145), skin_color, -1)  # Boyun
    cv2.ellipse(img, (150, 95), (28, 35), 0, 0, 360, skin_color, -1)  # Yüz

    # Saç / Şapka (Koyu Kahverengi / Siyah Beyzbol Şapkası)
    cap_pts = np.array([[120, 90], [180, 90], [185, 65], [115, 65]], np.int32)
    cv2.fillPoly(img, [cap_pts], (30, 30, 40, 255))
    cv2.ellipse(img, (150, 68), (30, 18), 0, 180, 360, (30, 30, 40, 255), -1)
    # Şapka Siperliği (Öne Doğru)
    cv2.ellipse(img, (135, 85), (24, 6), -10, 0, 360, (20, 20, 25, 255), -1)

    cv2.imwrite(filepath, img)
    print(f"[*] Üretildi: {filepath} ({w}x{h})")
    return img


def generate_traffic_sign_sprite(filepath, sign_type="stop"):
    """
    Trafik Levhası Sprite'ı (Class 4: traffic_sign)
    - "stop": Sekizgen Kırmızı DUR Levhası
    - "park": Mavi Kare Park 'P' Levhası
    - "speed": 20 km/h Hız Limiti Levhası
    Galvanizli metal direk ve fotogerçekçi tipografi.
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
    # Zemin Bağlantı Flanşı ve Civatalar
    cv2.rectangle(img, (180, 495), (220, 504), (100, 105, 115, 255), -1)
    cv2.circle(img, (186, 500), 2, (30, 30, 30, 255), -1)
    cv2.circle(img, (214, 500), 2, (30, 30, 30, 255), -1)

    # 3. Levha Tipi Çizimi
    cx, cy = 200, 140
    if sign_type == "stop":
        # Sekizgen STOP Levhası (Radius = 110)
        radius = 115
        angles = np.linspace(22.5, 382.5, 9)[:-1]
        pts = []
        for a in angles:
            rad = np.radians(a)
            x = int(cx + radius * np.cos(rad))
            y = int(cy + radius * np.sin(rad))
            pts.append([x, y])
        poly_pts = np.array(pts, np.int32)

        # Kırmızı Zemin
        cv2.fillPoly(img, [poly_pts], (25, 25, 220, 255))
        # Beyaz İç Çerçeve
        inner_pts = []
        for a in angles:
            rad = np.radians(a)
            x = int(cx + (radius - 8) * np.cos(rad))
            y = int(cy + (radius - 8) * np.sin(rad))
            inner_pts.append([x, y])
        cv2.polylines(img, [np.array(inner_pts, np.int32)], True, (250, 250, 255, 255), 4)

        # "STOP" Tipografisi
        text = "STOP"
        font = cv2.FONT_HERSHEY_DUPLEX
        scale = 1.9
        thick = 6
        text_size = cv2.getTextSize(text, font, scale, thick)[0]
        tx = cx - text_size[0] // 2
        ty = cy + text_size[1] // 2 - 2
        cv2.putText(img, text, (tx, ty), font, scale, (255, 255, 255, 255), thick, cv2.LINE_AA)

    elif sign_type == "park":
        # Mavi Kare Park Levhası
        size = 110
        cv2.rectangle(img, (cx - size, cy - size), (cx + size, cy + size), (220, 110, 15, 255), -1)
        cv2.rectangle(img, (cx - size + 6, cy - size + 6), (cx + size - 6, cy + size - 6), (255, 255, 255, 255), 4)
        cv2.putText(img, "P", (cx - 38, cy + 50), cv2.FONT_HERSHEY_SIMPLEX, 4.2, (255, 255, 255, 255), 10, cv2.LINE_AA)

    elif sign_type == "speed":
        # 20 Hız Limiti Levhası
        radius = 110
        cv2.circle(img, (cx, cy), radius, (245, 245, 250, 255), -1)
        cv2.circle(img, (cx, cy), radius, (25, 25, 220, 255), 16)
        cv2.putText(img, "20", (cx - 65, cy + 32), cv2.FONT_HERSHEY_DUPLEX, 2.7, (20, 20, 20, 255), 7, cv2.LINE_AA)

    elif sign_type == "crosswalk":
        # Mavi Kare İçinde Beyaz Üçgen Yaya Geçidi Tabelası (Class 5: sign_crosswalk)
        size = 110
        cv2.rectangle(img, (cx - size, cy - size), (cx + size, cy + size), (210, 95, 10, 255), -1)
        cv2.rectangle(img, (cx - size + 6, cy - size + 6), (cx + size - 6, cy + size - 6), (255, 255, 255, 255), 4)
        tri_pts = np.array([[cx, cy - 82], [cx - 88, cy + 78], [cx + 88, cy + 78]], np.int32)
        cv2.fillPoly(img, [tri_pts], (250, 250, 255, 255))
        # Zebra çizgileri ve yaya silueti
        for zx in range(cx - 56, cx + 60, 24):
            cv2.rectangle(img, (zx, cy + 48), (zx + 14, cy + 70), (25, 25, 30, 255), -1)
        cv2.circle(img, (cx, cy - 22), 11, (25, 25, 30, 255), -1)
        cv2.line(img, (cx, cy - 10), (cx - 6, cy + 20), (25, 25, 30, 255), 8)
        cv2.line(img, (cx - 6, cy + 20), (cx - 22, cy + 46), (25, 25, 30, 255), 7)
        cv2.line(img, (cx - 6, cy + 20), (cx + 16, cy + 46), (25, 25, 30, 255), 7)
        cv2.line(img, (cx - 22, cy + 4), (cx + 18, cy - 2), (25, 25, 30, 255), 6)

    elif sign_type == "priority":
        # Sarı Eşkenar Dörtgen Ana Yol / Geçiş Üstünlüğü Tabelası (Class 7: sign_priority)
        outer_r = 118
        inner_r = 78
        outer_pts = np.array([[cx, cy - outer_r], [cx + outer_r, cy], [cx, cy + outer_r], [cx - outer_r, cy]], np.int32)
        inner_pts = np.array([[cx, cy - inner_r], [cx + inner_r, cy], [cx, cy + inner_r], [cx - inner_r, cy]], np.int32)
        cv2.fillPoly(img, [outer_pts], (250, 250, 255, 255))
        cv2.polylines(img, [outer_pts], True, (30, 30, 35, 255), 4)
        cv2.fillPoly(img, [inner_pts], (15, 215, 255, 255))
        cv2.polylines(img, [inner_pts], True, (30, 30, 35, 255), 3)

    elif sign_type in ("highway_entry", "highway_exit"):
        # Otoyol Giriş / Çıkış Tabelası (Class 8 & 9)
        size_x, size_y = 105, 115
        cv2.rectangle(img, (cx - size_x, cy - size_y), (cx + size_x, cy + size_y), (45, 145, 20, 255), -1)
        cv2.rectangle(img, (cx - size_x + 6, cy - size_y + 6), (cx + size_x - 6, cy + size_y - 6), (255, 255, 255, 255), 4)
        # Çift şerit otoyol perspektifi ve üst geçit köprüsü
        left_lane = np.array([[cx - 18, cy - 75], [cx - 8, cy - 75], [cx - 18, cy + 90], [cx - 58, cy + 90]], np.int32)
        right_lane = np.array([[cx + 8, cy - 75], [cx + 18, cy - 75], [cx + 58, cy + 90], [cx + 18, cy + 90]], np.int32)
        cv2.fillPoly(img, [left_lane], (255, 255, 255, 255))
        cv2.fillPoly(img, [right_lane], (255, 255, 255, 255))
        cv2.rectangle(img, (cx - 78, cy - 28), (cx + 78, cy - 12), (255, 255, 255, 255), -1)
        if sign_type == "highway_exit":
            # Kırmızı diyagonal iptal şeridi
            slash_pts = np.array([
                [cx - size_x + 8, cy + size_y - 24],
                [cx - size_x + 28, cy + size_y - 8],
                [cx + size_x - 8, cy - size_y + 24],
                [cx + size_x - 28, cy - size_y + 8],
            ], np.int32)
            cv2.fillPoly(img, [slash_pts], (25, 25, 230, 255))

    elif sign_type == "no_entry":
        # Girilmez Tabelası (Class 10: sign_no_entry)
        radius = 112
        cv2.circle(img, (cx, cy), radius, (250, 250, 255, 255), -1)
        cv2.circle(img, (cx, cy), radius - 8, (25, 25, 225, 255), -1)
        cv2.rectangle(img, (cx - 78, cy - 22), (cx + 78, cy + 22), (255, 255, 255, 255), -1)

    cv2.imwrite(filepath, img)
    print(f"[*] Üretildi: {filepath} ({w}x{h})")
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

    # Direk
    cv2.rectangle(img, (172, 310), (188, 515), (150, 155, 165, 255), -1)
    # Siyah Gövde Kutusu
    cv2.rectangle(img, (112, 35), (248, 320), (28, 30, 35, 255), -1)
    cv2.rectangle(img, (112, 35), (248, 320), (85, 90, 100, 255), 4)

    # Kırmızı, Sarı, Yeşil Yuvalar
    r_col = (30, 30, 255, 255) if active_state == "red" else (25, 25, 75, 255)
    y_col = (20, 220, 255, 255) if active_state == "yellow" else (20, 65, 75, 255)
    g_col = (40, 245, 60, 255) if active_state == "green" else (25, 70, 30, 255)

    for cy_lamp, col, is_on in [(90, r_col, active_state == "red"),
                                (178, y_col, active_state == "yellow"),
                                (266, g_col, active_state == "green")]:
        cv2.circle(img, (180, cy_lamp), 34, (15, 15, 18, 255), -1)
        cv2.circle(img, (180, cy_lamp), 28, col, -1)
        if is_on:
            cv2.circle(img, (180, cy_lamp), 36, col, 3)
            cv2.circle(img, (170, cy_lamp - 8), 8, (240, 250, 255, 255), -1)

    cv2.imwrite(filepath, img)
    print(f"[*] Üretildi: {filepath} ({w}x{h})")
    return img


def generate_zebra_crossing_sprite(filepath):
    """Yaya Geçidi Zebra Çizgisi Sprite'ı (Class 13: zebra_crossing)"""
    w, h = 512, 220
    img = np.zeros((h, w, 4), dtype=np.uint8)
    for x in range(24, w - 24, 68):
        pts = np.array([[x + 12, 35], [x + 48, 35], [x + 56, 185], [x + 4, 185]], np.int32)
        cv2.fillPoly(img, [pts], (240, 242, 245, 235))
        cv2.polylines(img, [pts], True, (180, 185, 190, 255), 2)
    cv2.imwrite(filepath, img)
    print(f"[*] Üretildi: {filepath} ({w}x{h})")
    return img


def generate_environment_textures(asset_dir="assets"):
    """
    Pist zemin, kaldırım bordürü, bariyer ve bitiş çizgisi dokularını üretir.
    """
    # 1. Asfalt Dokusu (Seamless Gray Asphalt)
    asphalt_path = os.path.join(asset_dir, "asphalt.png")
    if not os.path.exists(asphalt_path):
        asphalt = np.random.normal(55, 6, (256, 256, 3)).clip(35, 80).astype(np.uint8)
        # İnce agrega çakıl noktaları
        pebbles = np.random.randint(0, 100, (256, 256)) < 4
        asphalt[pebbles] = np.random.randint(90, 130, size=asphalt[pebbles].shape)
        cv2.imwrite(asphalt_path, asphalt)

    # 2. FIA Kırmızı-Beyaz Kerb / Kaldırım Dokusu
    curb_path = os.path.join(asset_dir, "curb_red_white.png")
    if not os.path.exists(curb_path):
        curb = np.zeros((64, 256, 3), dtype=np.uint8)
        # 32px kırmızı, 32px beyaz tekrarlı şeritler
        for i in range(0, 256, 64):
            curb[:, i:i+32] = (30, 30, 225)       # Kırmızı (BGR)
            curb[:, i+32:i+64] = (245, 245, 250)  # Beyaz
        # 3B pah / oluk efekti
        curb[0:4, :] = (curb[0:4, :].astype(np.float32) * 1.25).clip(0, 255).astype(np.uint8)
        curb[-4:, :] = (curb[-4:, :].astype(np.float32) * 0.70).clip(0, 255).astype(np.uint8)
        cv2.imwrite(curb_path, curb)

    # 3. Güvenlik Bariyeri / Tecpro Duvar Dokusu
    wall_path = os.path.join(asset_dir, "wall_barrier.png")
    if not os.path.exists(wall_path):
        wall = np.full((128, 256, 3), 180, dtype=np.uint8)  # Beton gri
        # Siyah / Sarı güvenlik chevron çizgileri
        for i in range(0, 300, 60):
            pts = np.array([[i, 0], [i + 30, 0], [i + 60, 128], [i + 30, 128]], np.int32)
            cv2.fillPoly(wall, [pts], (25, 25, 25))
        # Üst parlama ve alt gölge
        wall[0:6, :] = (230, 230, 230)
        wall[-8:, :] = (60, 60, 60)
        cv2.imwrite(wall_path, wall)


def build_all_assets(asset_dir="assets"):
    """
    Tüm sprite ve dokuları sırayla kontrol eder ve eksik olanları üretir.
    """
    ensure_asset_dir(asset_dir)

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
        "traffic_sign_speed.png": lambda p: generate_traffic_sign_sprite(p, "speed"),
        "traffic_light.png": lambda p: generate_traffic_light_sprite(p, "red"),
        "light_red.png": lambda p: generate_traffic_light_sprite(p, "red"),
        "light_yellow.png": lambda p: generate_traffic_light_sprite(p, "yellow"),
        "light_green.png": lambda p: generate_traffic_light_sprite(p, "green"),
        "zebra_crossing.png": lambda p: generate_zebra_crossing_sprite(p),
    }

    for name, func in assets_to_build.items():
        filepath = os.path.join(asset_dir, name)
        if not os.path.exists(filepath):
            func(filepath)

    generate_environment_textures(asset_dir)
    print("[+] Tüm simülatör sprite ve dokuları başarıyla hazırlandı.")


if __name__ == "__main__":
    build_all_assets()
