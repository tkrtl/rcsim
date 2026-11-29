import math
import struct

from fusion_and_controller import SensorFusionAndController, calculate_crc16_ccitt


def test_crc16_ccitt_reference_vector():
    assert calculate_crc16_ccitt(b"123456789") == 0x29B1


def test_esp32_packet_layout_and_crc():
    controller = SensorFusionAndController()
    packet, hex_str = controller._build_esp32_packet(
        is_autonomous=True,
        has_obstacle=True,
        emergency_brake=False,
        target_speed=3.25,
        steer=math.radians(12.0),
        min_dist_m=1.5,
        obs_angle_deg=-8.0,
        sector_mask=0b101,
    )

    assert len(packet) == 16
    assert packet[:2] == b"\xaa\x55"
    assert hex_str.startswith("AA 55 ")
    h0, h1, flags, speed_mms, steer_mrad, dist_mm, angle_ddeg, sector, seq = struct.unpack(
        "<BBBhhHhHB", packet[:14]
    )
    crc_received = struct.unpack("<H", packet[14:])[0]

    assert (h0, h1) == (0xAA, 0x55)
    assert flags == 0b1011
    assert speed_mms == 3250
    assert steer_mrad == int(math.radians(12.0) * 1000)
    assert dist_mm == 1500
    assert angle_ddeg == -80
    assert sector == 0b101
    assert crc_received == calculate_crc16_ccitt(packet[:14])
    assert hex_str.count(" ") == 15
