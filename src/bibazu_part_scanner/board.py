"""Metric ChArUco scanner target, observations, and camera pose."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class BoardSpec:
    board_id: str = "bibazu-charuco-a3-v1"
    squares_x: int = 45
    squares_y: int = 29
    square_length_mm: float = 8.0
    marker_length_mm: float = 6.0
    aruco_dict: str = "DICT_6X6_1000"
    paper_width_mm: float = 420.0
    paper_height_mm: float = 297.0

    @property
    def pattern_width_mm(self) -> float:
        return self.squares_x * self.square_length_mm

    @property
    def pattern_height_mm(self) -> float:
        return self.squares_y * self.square_length_mm

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "board_id": self.board_id,
            "board_type": "charuco",
            "squares_x": self.squares_x,
            "squares_y": self.squares_y,
            "square_length_mm": self.square_length_mm,
            "marker_length_mm": self.marker_length_mm,
            "aruco_dict": self.aruco_dict,
            "marker_id_start": 0,
            "marker_id_end": (self.squares_x * self.squares_y) // 2 - 1,
            "marker_border_bits": 1,
            "legacy_pattern": False,
            "paper_width_mm": self.paper_width_mm,
            "paper_height_mm": self.paper_height_mm,
            "pattern_width_mm": self.pattern_width_mm,
            "pattern_height_mm": self.pattern_height_mm,
            "scale_check_mm": 100.0,
            "coordinate_frame": {
                "origin": "top-left corner of the printed checkerboard",
                "x": "right",
                "y": "down",
                "z": "into board",
                "length_unit": "mm",
            },
        }

    def make_board(self) -> cv2.aruco.CharucoBoard:
        dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.aruco_dict))
        board = cv2.aruco.CharucoBoard(
            (self.squares_x, self.squares_y),
            self.square_length_mm,
            self.marker_length_mm,
            dictionary,
        )
        board.setLegacyPattern(False)
        return board


DEFAULT_BOARD = BoardSpec()
MIN_POSE_CORNERS = 8
MIN_POSE_HULL_FRACTION = 0.01
MAX_POSE_RMS_PX = 1.5
AMBIGUOUS_POSE_RMS_GAP_PX = 0.2
AMBIGUOUS_POSE_NORMAL_DEGREES = 3.0


@dataclass(frozen=True)
class Detection:
    corner_ids: np.ndarray
    image_points_px: np.ndarray
    object_points_mm: np.ndarray
    marker_count: int
    sharpness: float
    reprojection_error_px: float | None = None
    T_camera_from_board: np.ndarray | None = None
    status: str = "no_board"

    @property
    def num_corners(self) -> int:
        return len(self.corner_ids)


class BoardDetector:
    def __init__(self, spec: BoardSpec = DEFAULT_BOARD):
        self.board = spec.make_board()
        self._detector = cv2.aruco.CharucoDetector(self.board)
        self._marker_ids = self.board.getIds().reshape(-1)
        self._object_points_mm = self.board.getChessboardCorners()

    def detect(
        self,
        image_bgr: np.ndarray,
        camera_matrix: np.ndarray | None = None,
        dist_coeffs: np.ndarray | None = None,
    ) -> Detection:
        """Measure native-resolution corners and, with matching intrinsics, board pose."""
        gray = image_bgr if image_bgr.ndim == 2 else cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        center = gray[height // 4 : height - height // 4, width // 4 : width - width // 4]
        sharpness = float(cv2.Laplacian(center, cv2.CV_32F).var())

        parameters = cv2.aruco.CharucoParameters()
        if camera_matrix is not None:
            camera_matrix = np.asarray(camera_matrix, dtype=np.float64)
            dist_coeffs = None if dist_coeffs is None else np.asarray(dist_coeffs, dtype=np.float64)
            parameters.cameraMatrix = camera_matrix
            parameters.distCoeffs = dist_coeffs
        self._detector.setCharucoParameters(parameters)
        image_points, corner_ids, _, marker_ids = self._detector.detectBoard(gray)

        marker_count = 0
        if marker_ids is not None:
            marker_count = int(np.count_nonzero(np.isin(marker_ids, self._marker_ids)))
        if corner_ids is None:
            return Detection(
                np.empty(0, dtype=np.int32),
                np.empty((0, 2), dtype=np.float32),
                np.empty((0, 3), dtype=np.float32),
                marker_count,
                sharpness,
                status="insufficient_corners" if marker_count else "no_board",
            )

        corner_ids = corner_ids.reshape(-1)
        image_points = image_points.reshape(-1, 2)
        object_points = self._object_points_mm[corner_ids]
        observations = (corner_ids, image_points, object_points, marker_count, sharpness)

        if (
            len(corner_ids) < MIN_POSE_CORNERS
            or self.board.checkCharucoCornersCollinear(corner_ids)
            or cv2.contourArea(cv2.convexHull(image_points)) < MIN_POSE_HULL_FRACTION * width * height
        ):
            return Detection(*observations, status="insufficient_corners")
        if camera_matrix is None:
            return Detection(*observations, status="uncalibrated")

        transform, rms = _estimate_pose(object_points, image_points, camera_matrix, dist_coeffs)
        if rms is not None and rms > MAX_POSE_RMS_PX:
            return Detection(*observations, rms, status="poor_reprojection")
        if transform is None:
            return Detection(*observations, rms, status="invalid_pose")
        return Detection(*observations, rms, transform, "ok")


def _estimate_pose(
    object_points: np.ndarray,
    image_points: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray | None,
) -> tuple[np.ndarray | None, float | None]:
    # A nearly affine projection of the plane can admit two distinct front-facing poses.
    try:
        _, rotations, translations, _ = cv2.solvePnPGeneric(
            object_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_IPPE
        )
    except cv2.error:
        return None, None

    candidates = []
    for rvec, tvec in zip(rotations, translations, strict=True):
        if not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
            continue
        rvec, tvec = cv2.solvePnPRefineLM(object_points, image_points, camera_matrix, dist_coeffs, rvec, tvec)
        rotation, _ = cv2.Rodrigues(rvec)
        translation = tvec.reshape(3)
        depths = object_points @ rotation[2] + translation[2]
        camera_z_in_board = -rotation[:, 2] @ translation
        if not np.isfinite(depths).all() or np.any(depths <= 0) or camera_z_in_board >= 0:
            continue

        projected, _ = cv2.projectPoints(object_points, rvec, tvec, camera_matrix, dist_coeffs)
        errors = projected.reshape(-1, 2) - image_points
        rms = float(np.sqrt(np.mean(np.sum(errors**2, axis=1))))
        if np.isfinite(rms):
            transform = np.eye(4, dtype=np.float64)
            transform[:3, :3] = rotation
            transform[:3, 3] = translation
            candidates.append((rms, transform))

    if not candidates:
        return None, None
    candidates.sort(key=lambda candidate: candidate[0])
    rms, transform = candidates[0]
    normal_similarity_limit = np.cos(np.deg2rad(AMBIGUOUS_POSE_NORMAL_DEGREES))
    for alternative_rms, alternative_transform in candidates[1:]:
        normal_similarity = transform[:3, 2] @ alternative_transform[:3, 2]
        if (
            alternative_rms <= MAX_POSE_RMS_PX
            and alternative_rms - rms < AMBIGUOUS_POSE_RMS_GAP_PX
            and normal_similarity < normal_similarity_limit
        ):
            return None, rms
    return transform, rms


def draw_overlay(image_bgr: np.ndarray, detection: Detection) -> np.ndarray:
    """Draw ChArUco corners on a preview copy without altering the stored image."""
    image = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR) if image_bgr.ndim == 2 else image_bgr.copy()
    if detection.num_corners:
        color = (110, 231, 52) if detection.status == "ok" else (0, 197, 255)
        radius = max(2, int(round(min(image.shape[:2]) / 420)))
        for x, y in np.rint(detection.image_points_px).astype(int):
            cv2.circle(image, (x, y), radius, color, -1, cv2.LINE_AA)
    return image


def generate_board(output_dir: str | Path) -> tuple[Path, Path, Path]:
    """Write exact-size A3 PDF, PNG preview, and matching board geometry JSON."""
    import cairo

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    pdf_path = directory / "board-a3.pdf"
    png_path = directory / "board-a3.png"
    json_path = directory / "board-a3.json"

    spec = DEFAULT_BOARD
    board = spec.make_board()
    points_per_mm = 72.0 / 25.4
    pdf_surface = cairo.PDFSurface(
        str(pdf_path), spec.paper_width_mm * points_per_mm, spec.paper_height_mm * points_per_mm
    )
    pdf_surface.set_metadata(cairo.PDF_METADATA_TITLE, "BiBaZu ChArUco A3")
    pdf_context = cairo.Context(pdf_surface)
    pdf_context.scale(points_per_mm, points_per_mm)
    _draw_board_page(pdf_context, spec, board)
    pdf_surface.show_page()
    pdf_surface.finish()

    pixels_per_mm = 8
    preview = cairo.ImageSurface(
        cairo.FORMAT_RGB24,
        int(spec.paper_width_mm * pixels_per_mm),
        int(spec.paper_height_mm * pixels_per_mm),
    )
    preview_context = cairo.Context(preview)
    preview_context.scale(pixels_per_mm, pixels_per_mm)
    _draw_board_page(preview_context, spec, board)
    preview.write_to_png(str(png_path))
    json_path.write_text(json.dumps(spec.to_dict(), indent=2) + "\n", encoding="utf-8")
    return pdf_path, png_path, json_path


def _draw_board_page(context, spec: BoardSpec, board: cv2.aruco.CharucoBoard) -> None:
    x0 = (spec.paper_width_mm - spec.pattern_width_mm) / 2
    y0 = (spec.paper_height_mm - spec.pattern_height_mm) / 2
    square = spec.square_length_mm
    dictionary = board.getDictionary()
    module_count = dictionary.markerSize + 2
    module = spec.marker_length_mm / module_count

    context.set_source_rgb(1, 1, 1)
    context.paint()
    context.set_source_rgb(0, 0, 0)
    for row in range(spec.squares_y):
        for col in range(row % 2, spec.squares_x, 2):
            context.rectangle(x0 + col * square, y0 + row * square, square, square)
    context.fill()

    for marker_id, marker_corners in zip(board.getIds().reshape(-1), board.getObjPoints()):
        marker = cv2.aruco.generateImageMarker(dictionary, int(marker_id), module_count)
        x, y, _ = marker_corners[0]
        for row, col in np.argwhere(marker == 0):
            context.rectangle(x0 + x + col * module, y0 + y + row * module, module, module)
        context.fill()

    context.select_font_face("sans-serif")
    _draw_text(context, x0, 16, 6, "BiBaZu · ChArUco A3")
    _draw_text(context, x0, 23, 3.5, "45 × 29 Felder à 8 mm · Marker 6 mm · DICT_6X6_1000 · Version 1")
    _draw_text(context, x0, 28, 3.5, "100 % / tatsächliche Größe drucken. Ausdruck plan auf starre, matte Unterlage kleben.")

    _draw_scale(context, x0, 276)
    context.save()
    context.translate(18, 198)
    context.rotate(-np.pi / 2)
    _draw_scale(context, 0, 0)
    context.restore()
    _draw_text(context, x0 + 122, 277.2, 3.5, "Vor der Aufnahme beide 100-mm-Strecken nachmessen.")


def _draw_text(context, x: float, y: float, size: float, text: str) -> None:
    context.set_font_size(size)
    context.move_to(x, y)
    context.show_text(text)


def _draw_scale(context, x: float, y: float) -> None:
    context.set_line_width(0.25)
    context.move_to(x, y)
    context.line_to(x + 100, y)
    for delta in (0, 100):
        context.move_to(x + delta, y - 1.7)
        context.line_to(x + delta, y + 1.7)
    context.stroke()
    _draw_text(context, x + 43, y + 5.5, 3.5, "100 mm")
