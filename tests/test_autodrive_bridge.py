import base64

import cv2
import numpy as np
import pytest

from autodrive_direct_bridge import (
    STEER_TOPIC,
    THROTTLE_TOPIC,
    build_command_payload,
    decode_base64_image,
    parse_ips,
    parse_lidar_ranges,
    parse_scalar,
)


def _jpeg_b64() -> str:
    image = np.zeros((32, 48, 3), dtype=np.uint8)
    image[:, :24] = (10, 20, 30)
    ok, buffer = cv2.imencode(".jpg", image)
    assert ok
    return base64.b64encode(buffer.tobytes()).decode("ascii")


def test_decode_base64_image_plain_and_data_url():
    encoded = _jpeg_b64()
    for payload in (encoded, f"data:image/jpeg;base64,{encoded}"):
        frame = decode_base64_image(payload)
        assert frame is not None
        assert frame.shape == (32, 48, 3)


def test_decode_base64_image_dict_and_bytes():
    encoded = _jpeg_b64()
    assert decode_base64_image({"front_camera_image": encoded}) is not None
    assert decode_base64_image({"image": base64.b64decode(encoded)}) is not None
    assert decode_base64_image("not-base64!!!") is None


def test_parse_lidar_ranges_1080_and_invalid_values():
    raw = list(np.linspace(0.4, 9.0, 1080))
    raw[0] = float("nan")
    raw[1] = -1.0
    ranges = parse_lidar_ranges({"lidar_range_array": raw}, max_range=12.0)
    assert ranges is not None
    assert ranges.shape == (1080,)
    assert ranges[0] == pytest.approx(12.0)
    assert ranges[1] == pytest.approx(12.0)
    assert float(ranges.min()) >= 0.05


def test_parse_lidar_dict_list_and_short_rejection():
    ranges = parse_lidar_ranges([{"d": 1.5}, {"d": 2.5}])
    assert ranges is None
    ranges = parse_lidar_ranges([{"d": float(i)} for i in range(12)])
    assert ranges is not None
    assert ranges[0] == pytest.approx(12.0)
    assert ranges[5] == pytest.approx(5.0)


def test_build_command_payload_clamps_and_string_values():
    payload = build_command_payload(2.0, -3.0)
    assert set(payload) == {STEER_TOPIC, THROTTLE_TOPIC}
    assert payload[STEER_TOPIC] == "1.0000"
    assert payload[THROTTLE_TOPIC] == "-1.0000"


def test_parse_scalar_and_ips():
    assert parse_scalar({"speed": "3.25"}, ("speed",)) == pytest.approx(3.25)
    assert parse_scalar({}, ("speed",), 1.5) == pytest.approx(1.5)
    ips = parse_ips({"ips": {"x": 1, "y": 2, "yaw": 0.5}})
    assert ips == {"x": 1.0, "y": 2.0, "yaw": 0.5}
    assert parse_ips([1.0, 2.0])["yaw"] == 0.0
