import json
from pathlib import Path
import re
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from bibazu_part_scanner.board import DEFAULT_BOARD, BoardDetector, draw_overlay, generate_board


def test_board_assets_match_opencv_geometry(tmp_path: Path):
    pdf, png, config = generate_board(tmp_path)
    assert pdf.read_bytes().startswith(b"%PDF-")
    assert json.loads(config.read_text(encoding="utf-8")) == DEFAULT_BOARD.to_dict()

    preview = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
    assert preview.shape == (2376, 3360)
    board = DEFAULT_BOARD.make_board()
    np.testing.assert_array_equal(board.getIds().ravel(), np.arange(652))
    active_area = preview[260:2116, 240:3120]
    reference = board.generateImage((2880, 1856), marginSize=0)
    np.testing.assert_array_equal(active_area, reference)

    if shutil.which("pdfinfo") and shutil.which("pdftoppm"):
        info = subprocess.run(["pdfinfo", str(pdf)], check=True, capture_output=True, text=True)
        page_size = re.search(r"Page size:\s*([.\d]+) x ([.\d]+) pts", info.stdout)
        assert page_size is not None
        assert tuple(map(float, page_size.groups())) == pytest.approx((420 * 72 / 25.4, 297 * 72 / 25.4), abs=0.02)
        render = subprocess.run(
            ["pdftoppm", "-f", "1", "-l", "1", "-r", "203.2", "-gray", str(pdf)],
            check=True,
            capture_output=True,
        )
        raster = cv2.imdecode(np.frombuffer(render.stdout, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        result = BoardDetector().detect(raster)
        assert result.marker_count == 652
        assert result.num_corners == 44 * 28


def test_marker_detection_and_metric_pose_with_hidden_target():
    spec = DEFAULT_BOARD
    pixels_per_mm = 8
    width_mm, height_mm = spec.pattern_width_mm, spec.pattern_height_mm
    board = spec.make_board()
    marker_image = board.generateImage((int(width_mm * pixels_per_mm), int(height_mm * pixels_per_mm)))

    # Make the part hide a group of central markers. Most of the entire A3 target is also out of frame.
    cv2.rectangle(marker_image, (1248, 800), (1632, 1056), 141, thickness=-1)
    camera_matrix = np.array([[1330, 0, 480], [0, 1340, 360], [0, 0, 1]], dtype=np.float64)
    distortion = np.zeros(5)
    rvec = np.array([0.43, -0.26, 0.09])
    rotation, _ = cv2.Rodrigues(rvec)
    translation = np.array([0, 0, 220]) - rotation @ np.array([width_mm / 2, height_mm / 2, 0])
    target_corners = np.array([[0, 0, 0], [width_mm, 0, 0], [width_mm, height_mm, 0], [0, height_mm, 0]])
    projected, _ = cv2.projectPoints(target_corners, rvec, translation, camera_matrix, distortion)
    source = target_corners[:, :2].astype(np.float32) * pixels_per_mm
    homography = cv2.getPerspectiveTransform(source, projected.reshape(4, 2).astype(np.float32))
    frame = cv2.warpPerspective(marker_image, homography, (960, 720), borderValue=220)

    detector = BoardDetector()
    uncalibrated = detector.detect(frame)
    assert uncalibrated.status == "uncalibrated"
    assert uncalibrated.T_camera_from_board is None
    result = detector.detect(frame, camera_matrix, distortion)
    assert result.status == "ok"
    assert 8 <= result.num_corners < 44 * 28
    assert result.reprojection_error_px < 1.0
    np.testing.assert_allclose(result.T_camera_from_board[:3, 3], translation, atol=0.5)
    np.testing.assert_allclose(result.T_camera_from_board[:3, :3], rotation, atol=0.01)
    assert result.image_points_px.shape == (result.num_corners, 2)
    np.testing.assert_array_equal(result.object_points_mm, board.getChessboardCorners()[result.corner_ids])

    original_frame = frame.copy()
    overlay = draw_overlay(frame, result)
    assert overlay.shape == (720, 960, 3)
    np.testing.assert_array_equal(frame, original_frame)


def test_empty_view_returns_a_shaped_detection():
    result = BoardDetector().detect(np.full((320, 480, 3), 128, dtype=np.uint8))
    assert result.status == "no_board"
    assert result.sharpness == 0
    assert result.marker_count == result.num_corners == 0
    assert result.corner_ids.shape == (0,)
    assert result.image_points_px.shape == (0, 2)
    assert result.object_points_mm.shape == (0, 3)
    assert result.T_camera_from_board is None
