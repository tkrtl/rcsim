"""ESP32 16-bayt binary UART protokolü, CRC-16/CCITT-FALSE ve seri port köprüsü."""

import math
import struct
import time


def calculate_crc16_ccitt(data: bytes) -> int:
    """
    CRC-16/CCITT-FALSE Hesaplama:
    Polinom: 0x1021, Başlangıç: 0xFFFF, No Reflect, Final XOR: 0x0000
    """
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


class ESP32SerialBridge:
    """16-baytlık AA 55 + CRC-16/CCITT-FALSE ESP32 UART paketleyici ve yeniden bağlanma köprüsü."""

    def __init__(
        self,
        serial_port=None,
        baudrate: int = 115200,
        timeout: float = 0.01,
        write_timeout: float = 0.02,
        reconnect_cooldown_sec: float = 2.0,
        time_provider=None,
    ):
        self.serial_port = serial_port
        self.baudrate = int(baudrate)
        self.timeout = float(timeout)
        self.write_timeout = float(write_timeout)
        self.serial_conn = None
        self.serial_connected = False
        self.serial_error = ""
        self._serial_write_errors = 0
        self._last_serial_reconnect_ts = -10.0
        self._serial_reconnect_cooldown_sec = float(reconnect_cooldown_sec)
        self.seq_id = 0
        self._time_provider = time_provider
        self.init_serial()

    def _monotonic(self) -> float:
        tmod = self._time_provider() if self._time_provider is not None else time
        return float(tmod.monotonic())

    def init_serial(self):
        """Yapılandırılmış seri porta bağlanmayı dener; başarısızsa simülasyon modunda hatayı kaydeder."""
        if self.serial_port and str(self.serial_port).lower() != "none":
            try:
                import serial

                self.serial_conn = serial.Serial(
                    self.serial_port,
                    baudrate=self.baudrate,
                    timeout=self.timeout,
                    write_timeout=self.write_timeout,
                )
                self.serial_connected = True
                self.serial_error = ""
                self._serial_write_errors = 0
                print(f"[+] ESP32 Seri Port Bağlandı: {self.serial_port}")
            except Exception as e:
                print(f"[!] Seri port açılamadı ({self.serial_port}): {e}. Simülasyon modunda devam ediliyor.")
                self.serial_conn = None
                self.serial_connected = False
                self.serial_error = str(e)
                self._last_serial_reconnect_ts = self._monotonic()

    def build_packet(
        self,
        is_autonomous,
        has_obstacle,
        emergency_brake,
        target_speed,
        steer,
        min_dist_m,
        obs_angle_deg,
        sector_mask,
    ):
        """
        C-Struct Biçiminde 16-Baytlık Binary Paket Üretir:
        <BBBhhHhHB (telde ilk iki bayt 0xAA 0x55 senkron başlığı) + <H (CRC16)
        """
        header_hi = 0xAA
        header_lo = 0x55
        mode_flags = 0
        if is_autonomous:
            mode_flags |= 1 << 0
        if has_obstacle:
            mode_flags |= 1 << 1
        if emergency_brake:
            mode_flags |= 1 << 2
        if steer > math.radians(8.0):
            mode_flags |= 1 << 3
        elif steer < -math.radians(8.0):
            mode_flags |= 1 << 4

        target_speed_mms = int(max(-32768, min(32767, target_speed * 1000)))
        steering_mrad = int(max(-32768, min(32767, steer * 1000)))
        min_obstacle_dist_mm = int(max(0, min(65535, min_dist_m * 1000)))
        obstacle_angle_decideg = int(max(-32768, min(32767, obs_angle_deg * 10.0)))
        sector_mask_u16 = int(sector_mask) & 0xFFFF

        self.seq_id = (self.seq_id + 1) & 0xFF

        payload = struct.pack(
            "<BBBhhHhHB",
            header_hi,
            header_lo,
            mode_flags,
            target_speed_mms,
            steering_mrad,
            min_obstacle_dist_mm,
            obstacle_angle_decideg,
            sector_mask_u16,
            self.seq_id,
        )

        crc = calculate_crc16_ccitt(payload)
        packet = payload + struct.pack("<H", crc)

        if self.serial_conn is None and self.serial_port and str(self.serial_port).lower() != "none":
            now = self._monotonic()
            if (now - self._last_serial_reconnect_ts) >= self._serial_reconnect_cooldown_sec:
                self._last_serial_reconnect_ts = now
                self.init_serial()

        if self.serial_conn is not None:
            try:
                self.serial_conn.write(packet)
                self._serial_write_errors = 0
                self.serial_connected = True
                self.serial_error = ""
            except Exception as e:
                self._serial_write_errors += 1
                self.serial_error = str(e)
                if self._serial_write_errors >= 3:
                    try:
                        self.serial_conn.close()
                    except Exception:
                        pass
                    self.serial_conn = None
                    self.serial_connected = False
                    self._last_serial_reconnect_ts = self._monotonic()

        hex_str = " ".join(f"{b:02X}" for b in packet)
        return packet, hex_str

    @staticmethod
    def parse_rx_telemetry(line: str):
        """Parse optional ESP32 telemetry line: `ENC:<mps>,BAT:<V>,YAW:<deg>,ESTOP:<0|1>`."""
        import re

        out = {}
        if not isinstance(line, str) or not line.strip():
            return out
        m_enc = re.search(r"ENC:([-+]?\d+(?:\.\d+)?)", line, re.IGNORECASE)
        m_bat = re.search(r"BAT:([-+]?\d+(?:\.\d+)?)", line, re.IGNORECASE)
        m_yaw = re.search(r"YAW:([-+]?\d+(?:\.\d+)?)", line, re.IGNORECASE)
        m_estop = re.search(r"ESTOP:([01])", line, re.IGNORECASE)
        if m_enc:
            out["enc_speed_mps"] = float(m_enc.group(1))
        if m_bat:
            out["battery_v"] = float(m_bat.group(1))
        if m_yaw:
            out["imu_yaw_deg"] = float(m_yaw.group(1))
        if m_estop:
            out["estop_active"] = bool(int(m_estop.group(1)))
        return out

    def read_telemetry_line(self):
        """Non-blocking read of one optional telemetry line from ESP32 serial port."""
        if self.serial_conn is None or not getattr(self.serial_conn, "in_waiting", 0):
            return None
        try:
            raw = self.serial_conn.readline()
            if not raw:
                return None
            text = raw.decode("utf-8", errors="ignore").strip()
            parsed = self.parse_rx_telemetry(text)
            if parsed:
                self.last_rx_telemetry = dict(parsed)
                return parsed
        except Exception as e:
            self.serial_error = str(e)
        return None

    def send_safe_stop(self):
        """ESP32'ye sıfır hız + acil fren (AA 55 başlıklı) güvenli duruş paketi gönderir."""
        return self.build_packet(
            is_autonomous=False,
            has_obstacle=False,
            emergency_brake=True,
            target_speed=0.0,
            steer=0.0,
            min_dist_m=0.0,
            obs_angle_deg=0.0,
            sector_mask=0,
        )

    def close(self):
        """Kapanışta güvenli duruş paketi gönderir ve seri portu temiz biçimde kapatır."""
        if self.serial_conn is not None:
            try:
                self.send_safe_stop()
            except Exception:
                pass
            if self.serial_conn is not None:
                try:
                    self.serial_conn.close()
                except Exception:
                    pass
                self.serial_conn = None
        self.serial_connected = False
