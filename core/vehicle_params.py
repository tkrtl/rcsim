"""Runtime vehicle physics parameter container loaded from YAML (SysID-ready)."""

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

_DEFAULT_F1TENTH_YAML = Path(__file__).resolve().parent.parent / "arenas" / "f1tenth" / "vehicle_params.yaml"


@dataclass
class VehicleParams:
    """1:10 autonomous RC vehicle physical & tire parameters."""

    wheelbase_m: float = 0.3302
    lf_m: float = 0.15875
    lr_m: float = 0.17145
    mass_kg: float = 3.74
    Iz_kgm2: float = 0.04712
    car_width_m: float = 0.31
    car_length_m: float = 0.58
    C_Sf: float = 4.718
    C_Sr: float = 5.4562
    pacejka_c: float = 1.55
    mu_nom: float = 1.0489
    max_steer_rad: float = 0.4189
    max_steer_rate_rad_s: float = 3.2
    a_max_mps2: float = 9.0
    a_brake_mps2: float = 9.5
    v_max_mps: float = 12.5
    esc_lag_sec: float = 0.05
    servo_latency_sec: float = 0.02
    tire_model: str = "linear"
    scan_duration_sec: float = 0.0
    gravity: float = 9.81

    @classmethod
    def from_yaml(
        cls,
        path: Optional[Union[str, Path]] = None,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> "VehicleParams":
        """Load parameters from YAML (defaults to arenas/f1tenth/vehicle_params.yaml)."""
        target = Path(path) if path is not None else _DEFAULT_F1TENTH_YAML
        data: Dict[str, Any] = {}
        if target.is_file():
            loaded = yaml.safe_load(target.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data.update(loaded)
        if overrides:
            data.update({k: v for k, v in overrides.items() if v is not None})

        valid_fields = {f.name for f in fields(cls)}
        kwargs: Dict[str, Any] = {}
        for key, val in data.items():
            if key not in valid_fields:
                continue
            if key == "tire_model":
                kwargs[key] = str(val).strip().lower()
            else:
                kwargs[key] = float(val)
        return cls(**kwargs)

    def to_mpcc_kwargs(self) -> Dict[str, Any]:
        """Return parameter dict directly accepted by ``RacelineMPCCController``."""
        return {
            "lf": self.lf_m,
            "lr": self.lr_m,
            "mass": self.mass_kg,
            "Iz": self.Iz_kgm2,
            "C_Sf": self.C_Sf,
            "C_Sr": self.C_Sr,
            "pacejka_c": self.pacejka_c,
            "mu_nom": self.mu_nom,
            "sv_max": self.max_steer_rate_rad_s,
            "a_max": self.a_max_mps2,
            "a_brake": self.a_brake_mps2,
            "gravity": self.gravity,
            "tire_model": self.tire_model,
        }
