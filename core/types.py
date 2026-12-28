"""Canonical shared dataclasses for sensors, vehicle state, and control commands."""

from dataclasses import dataclass, field
from typing import List

import numpy as np


@dataclass
class VisualDetection:
    """Kamera üzerinde tespit edilen nesne ve açısal izdüşümü."""

    x1: int
    y1: int
    x2: int
    y2: int
    conf: float
    cls_id: int
    cls_name: str
    theta_min: float  # Radyan (Sol pozitif, Sağ negatif — ROS 2 standart ekseni)
    theta_max: float  # Radyan
    theta_center: float
    est_dist_m: float = 10.0
    lidar_confirmed: bool = True


@dataclass
class ControlOutput:
    """Hem ROS 2 (AutoDRIVE / F1TENTH) hem de TCP (DonkeyCar) için birleşik kontrol çıktısı."""

    steering_rad: float          # Radyan cinsinden direksiyon açısı (Sol +, Sağ -)
    steering_norm: float         # [-1.0, +1.0] normalize direksiyon komutu
    target_speed_mps: float      # Hedef hız (m/s)
    throttle_norm: float         # [-1.0, +1.0] normalize gaz/fren komutu
    brake_norm: float            # [0.0, +1.0] fren şiddeti
    ttc_sec: float               # Çarpışma süresi (saniye)
    min_front_dist_m: float      # Ön koridordaki en yakın engel mesafesi (m)
    emergency_brake: bool        # TTC acil fren bayrağı
    in_recovery: bool            # Takılma kurtarma (geri manevra) aktif mi?
    status_text: str             # Telemetri durum açıklaması
    detections: List[VisualDetection] = field(default_factory=list)


@dataclass
class VehicleState:
    """6-state vehicle kinematics/dynamics estimate in world + body frames."""

    x: float = 0.0
    y: float = 0.0
    psi: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    yaw_rate: float = 0.0
    steer_rad: float = 0.0
    timestamp_sec: float = 0.0


@dataclass
class LidarScan:
    """Raw 2D planar LiDAR scan metadata container."""

    ranges: np.ndarray
    angle_min: float
    angle_max: float
    max_range_m: float = 30.0
    scan_duration_sec: float = 0.0
