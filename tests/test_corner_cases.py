import math
import numpy as np
import pytest

from fusion_and_controller import SensorFusionAndController


def test_obstacle_flank_speed_capping():
    """Kutu veya engel yanından geçerken (flank) dip gaz yapmayı engeller (hız <= 2.85 m/s)."""
    ctl = SensorFusionAndController()
    ranges = np.full(len(ctl.relative_angles), 5.0, dtype=np.float32)
    # Ön sağ flankte kutu simülasyonu
    box_mask = (ctl.relative_angles >= -np.radians(65.0)) & (ctl.relative_angles <= -np.radians(25.0))
    ranges[box_mask] = 0.55

    _, t_speed, _, _, _, _ = ctl.compute_follow_the_gap(ranges, vehicle_speed=3.0)
    assert t_speed <= 2.85, f"Kutu yanından geçerken hız çok yüksek: {t_speed}"


def test_active_overtake_planner():
    """Önde rakip RC araç varken arkasına takılı kalmaz, açık koridora doğru aktif sollama açısı üretir."""
    ctl = SensorFusionAndController()
    ranges = np.full(len(ctl.relative_angles), 5.0, dtype=np.float32)
    # Tam ön koridorda (0 derece, 1.8m mesafede) rakip araç
    opp_mask = (ctl.relative_angles >= -np.radians(12.0)) & (ctl.relative_angles <= np.radians(12.0))
    ranges[opp_mask] = 1.8

    t_steer, _, _, _, _, _ = ctl.compute_follow_the_gap(ranges, vehicle_speed=3.0)
    assert abs(math.degrees(t_steer)) > 10.0, f"Sollama yönelimi yetersiz: {math.degrees(t_steer)}"


def test_pinch_rejection_and_blockade_standoff():
    """Kutu ve araç yan yana geldiğinde 0.78m altındaki dar yarığa dalmaz, güvenli takip ve bekleme hızına geçer."""
    ctl = SensorFusionAndController()
    ranges = np.full(len(ctl.relative_angles), 0.75, dtype=np.float32)
    pinch_mask = (ctl.relative_angles >= -np.radians(12.0)) & (ctl.relative_angles <= np.radians(12.0))
    ranges[pinch_mask] = 1.50  # 0.55m dar yarık

    _, t_speed, _, _, _, meta = ctl.compute_follow_the_gap(ranges, vehicle_speed=2.0)
    assert meta["passable_width_m"] < 0.78
    assert t_speed <= 1.5, f"Darboğazda güvenli bekleme hızına düşmedi: {t_speed}"


def test_corridor_aware_pedestrian_yielding():
    """
    Yaya yol kenarında/kaldırımda iken gereksiz acil duruş yapmaz.
    Yol rotasında iken yol veriş yapar ve histeresis ile titremeyi engeller.
    """
    ctl = SensorFusionAndController()
    ranges_clear = np.full(len(ctl.relative_angles), 5.0, dtype=np.float32)

    # 1. Yaya yol kenarında (e_lat = 1.8 * sin(30°) = 0.90m > 0.55m): acil duruş tetiklenmez
    ctl._update_semantic_sign_state_machine(
        0.02, [{"cls_id": 3, "cls_name": "pedestrian", "dist_m": 1.8, "theta_deg": 30.0}], ranges_clear
    )
    assert ctl.pedestrian_stop_active is False

    # 2. Yaya tam rotada (e_lat = 1.8 * sin(5°) = 0.15m < 0.55m): yol veriş aktif
    ctl._update_semantic_sign_state_machine(
        0.02, [{"cls_id": 3, "cls_name": "pedestrian", "dist_m": 1.8, "theta_deg": 5.0}], ranges_clear
    )
    assert ctl.pedestrian_stop_active is True

    # 3. Yaya koridordan çıksa bile histeresis süresince duruşu korur (ani titreme yok)
    ctl._update_semantic_sign_state_machine(0.02, [], ranges_clear)
    assert ctl.pedestrian_stop_active is True
