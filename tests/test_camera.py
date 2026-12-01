import json
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from bibazu_part_scanner import camera


def test_replay_uses_original_pixels_and_steps_without_aravis(tmp_path, monkeypatch):
    aravis = Mock(side_effect=AssertionError("replay attempted to access the camera"))
    monkeypatch.setattr(camera, "_load_aravis", aravis)
    first = np.full((17, 19, 3), (20, 60, 100), dtype=np.uint8)
    second = np.full((23, 29, 3), (100, 60, 20), dtype=np.uint8)
    assert cv2.imwrite(str(tmp_path / "002.PNG"), second)
    assert cv2.imwrite(str(tmp_path / "001.png"), first)
    (tmp_path / "README.txt").touch()

    source = camera.ReplaySource(tmp_path)
    assert source.open()["image_count"] == 2
    assert source.read().metadata["frame_id"] == 1
    frame = source.read()
    np.testing.assert_array_equal(frame.bgr, first)
    assert frame.metadata["roi"] == [0, 0, 19, 17]
    assert frame.metadata["source_file"] == "001.png"
    assert frame.metadata["camera_timestamp_ns"] is None
    json.dumps(frame.metadata, allow_nan=False)

    source.seek(-1)
    np.testing.assert_array_equal(source.read().bgr, second)
    assert source.read().metadata["frame_id"] == 2
    source.seek(1)
    assert source.read().metadata["frame_id"] == 1
    source.close()
    with pytest.raises(RuntimeError, match="nicht geöffnet"):
        source.read()
    assert source.open()["frame_id"] == 1
    aravis.assert_not_called()


def test_unreadable_replay_image_does_not_change_current_frame(tmp_path):
    assert cv2.imwrite(str(tmp_path / "001.png"), np.zeros((5, 5, 3), dtype=np.uint8))
    (tmp_path / "002.png").touch()
    source = camera.ReplaySource(tmp_path)
    source.open()
    with pytest.raises(ValueError, match="002.png"):
        source.seek(1)
    assert source.read().metadata["source_file"] == "001.png"


def test_ids_uses_latest_complete_buffer_and_correct_bayer_channels(monkeypatch):
    monkeypatch.setattr(camera, "_FRAME_SIZE", (8, 8))
    mosaic = np.tile(np.array([[220, 90], [90, 40]], dtype=np.uint8), (4, 4))
    padded = np.pad(mosaic, ((0, 0), (0, 2)))
    older = SimpleNamespace(get_status=lambda: 0)
    incomplete = SimpleNamespace(get_status=lambda: 1)
    latest = SimpleNamespace(
        get_status=lambda: 0,
        get_image_width=lambda: 8,
        get_image_height=lambda: 8,
        get_image_padding=lambda: (2, 0),
        get_data=lambda: padded.tobytes(),
        get_frame_id=lambda: 20,
        get_timestamp=lambda: 30,
    )
    stream = Mock()
    stream.timeout_pop_buffer.side_effect = [incomplete, older]
    stream.try_pop_buffer.side_effect = [incomplete, latest, None]
    source = camera.IdsSource()
    source._aravis = SimpleNamespace(BufferStatus=SimpleNamespace(SUCCESS=0))
    source._stream = stream
    source._identity = {"id": "ids-test", "serial": "test", "model": "U3-328xCP-C"}
    source._settings = {"exposure_us": 1234.0}

    frame = source.read()

    np.testing.assert_array_equal(frame.bgr, np.tile([40, 90, 220], (8, 8, 1)))
    assert frame.metadata["frame_id"] == 20
    assert frame.metadata["camera_timestamp_ns"] == 30
    assert frame.metadata["device_serial"] == "test"
    assert frame.metadata["exposure_us"] == 1234.0
    assert [call.args[0] for call in stream.push_buffer.call_args_list] == [incomplete, incomplete, older, latest]

    stream.timeout_pop_buffer.side_effect = None
    stream.timeout_pop_buffer.return_value = None
    with pytest.raises(TimeoutError):
        source.read()
