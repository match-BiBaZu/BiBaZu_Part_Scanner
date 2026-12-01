from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from bibazu_part_scanner.board import Detection
from bibazu_part_scanner.calibration import Calibration, CalibrationObservation, calibrate, load_calibration
from bibazu_part_scanner.session import Session


def test_calibration_recovers_intrinsics_and_loads_tracker_yaml(tmp_path: Path):
    size = (1280, 960)
    matrix = np.array([[1100.0, 0, 640], [0, 1095.0, 480], [0, 0, 1]])
    distortion = np.array([-0.07, 0.02, 0.001, 0, 0])
    model_points = np.array(
        [(8 * x, 8 * y, 0) for y in range(-4, 5) for x in range(-5, 6)], dtype=np.float32
    )
    observations = []
    for index in range(18):
        rotation = np.array([0.16 * (index % 5 - 2), 0.12 * (index % 7 - 3), 0.03 * index])
        translation = np.array([13.0 * (index % 3 - 1), 12.0 * (index % 4 - 2), 150.0 + 4 * index])
        projected, _ = cv2.projectPoints(model_points, rotation, translation, matrix, distortion)
        observations.append(CalibrationObservation(model_points, projected.reshape(-1, 2), size))

    profile = calibrate(observations, device_serial="camera-1")
    assert profile.rms_px < 0.01
    assert np.allclose(profile.camera_matrix, matrix, atol=0.05)
    assert profile.compatible(size, "camera-1")
    assert not profile.compatible(size, "camera-2")
    with pytest.raises(ValueError, match="Richtungen neigen"):
        calibrate([observations[0]] * 15)

    json_path = tmp_path / "profile.json"
    profile.save(json_path)
    assert load_calibration(json_path).to_dict() == profile.to_dict()

    tracker_data = profile.to_dict()
    del tracker_data["schema_version"], tracker_data["device_serial"]
    tracker_data["board_config"] = {"board_type": "charuco"}
    yaml_path = tmp_path / "tracker.yaml"
    yaml_path.write_text(yaml.safe_dump(tracker_data), encoding="utf-8")
    assert load_calibration(yaml_path).compatible(size, "camera-2")


def test_session_orientation_lossless_reopen_and_calibration_provenance(tmp_path: Path):
    session = Session.create(tmp_path, "Qk4a")
    upper = session.groups[0]["id"]
    lower = session.add_group("Unterseite")
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    image[4, 5] = (11, 22, 33)
    pose = np.eye(4)
    detected = Detection(
        np.arange(8), np.ones((8, 2)), np.ones((8, 3)), 5, 70.0, 0.25, pose, "ok"
    )
    metadata = {"device_serial": "test-camera", "frame_id": 5}
    uncalibrated = session.save_frame(upper, image, metadata, detected)
    assert uncalibrated["T_camera_from_board"] is None

    matrix = np.array([[80.0, 0, 32.0], [0, 80.0, 24.0], [0, 0, 1]])
    profile = Calibration(matrix, np.zeros(5), (64, 48), 0.25, "test-camera")
    session.set_calibration(profile)
    calibrated = session.save_frame(lower, image, metadata, detected)
    assert calibrated["T_camera_from_board"] == pose.tolist()
    wrong_camera = session.save_frame(lower, image, {"device_serial": "other"}, detected)
    assert wrong_camera["quality"]["status"] == "calibration_mismatch"
    assert wrong_camera["T_camera_from_board"] is None

    session.set_rejected(uncalibrated["id"], True)
    session = Session.open(tmp_path)
    assert [frame["group_id"] for frame in session.frames] == [upper, lower, lower]
    assert session.frames[0]["rejected"]
    assert session.calibration.to_dict() == profile.to_dict()
    assert np.array_equal(cv2.imread(str(tmp_path / calibrated["image"])), image)
    with pytest.raises(ValueError, match="neue Scansitzung"):
        session.set_calibration(Calibration(matrix, np.zeros(5), (64, 48), 0.5))


def test_failed_manifest_update_rolls_back_png(tmp_path: Path):
    session = Session.create(tmp_path, "Bauteil")
    image = np.zeros((24, 32, 3), dtype=np.uint8)
    detected = Detection(np.empty(0), np.empty((0, 2)), np.empty((0, 3)), 0, 0.0)
    with pytest.raises(ValueError):
        session.save_frame(session.groups[0]["id"], image, {"invalid": float("nan")}, detected)
    assert list((tmp_path / "frames").iterdir()) == []
    assert Session.open(tmp_path).frames == []
