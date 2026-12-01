"""Intrinsics calibration for the camera's locked scanning optics."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import cv2
import numpy as np
import yaml

if TYPE_CHECKING:
    from .board import Detection


MIN_CALIBRATION_VIEWS = 15


@dataclass(frozen=True)
class Calibration:
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    image_size: tuple[int, int]
    rms_px: float
    device_serial: str | None = None
    per_view_errors_px: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        matrix = np.array(self.camera_matrix, dtype=np.float64, copy=True)
        distortion = np.array(self.dist_coeffs, dtype=np.float64, copy=True).reshape(-1)
        width, height = self.image_size
        if (
            matrix.shape != (3, 3)
            or not np.isfinite(matrix).all()
            or matrix[0, 0] <= 0
            or matrix[1, 1] <= 0
            or not np.allclose(matrix[2], [0, 0, 1])
            or not np.allclose([matrix[0, 1], matrix[1, 0]], [0, 0])
            or distortion.size not in (4, 5, 8, 12, 14)
            or not np.isfinite(distortion).all()
            or (width, height) != (int(width), int(height))
            or min(width, height) <= 0
            or not math.isfinite(self.rms_px)
            or self.rms_px < 0
            or any(not math.isfinite(error) or error < 0 for error in self.per_view_errors_px)
        ):
            raise ValueError("Ungültige Kamerakalibrierung.")
        matrix.flags.writeable = False
        distortion.flags.writeable = False
        object.__setattr__(self, "camera_matrix", matrix)
        object.__setattr__(self, "dist_coeffs", distortion)
        object.__setattr__(self, "image_size", (int(width), int(height)))

    def compatible(self, image_size: tuple[int, int], device_serial: str | None) -> bool:
        return self.image_size == image_size and (
            self.device_serial is None or self.device_serial == device_serial
        )

    def to_dict(self) -> dict:
        return {
            "schema_version": 1,
            "image_width": self.image_size[0],
            "image_height": self.image_size[1],
            "camera_matrix": self.camera_matrix.tolist(),
            "dist_coeffs": self.dist_coeffs.tolist(),
            "rms_px": self.rms_px,
            "per_view_errors_px": list(self.per_view_errors_px),
            "device_serial": self.device_serial,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Calibration:
        if data.get("schema_version", 1) != 1:
            raise ValueError("Unbekannte Version der Kamerakalibrierung.")
        return cls(
            camera_matrix=data["camera_matrix"],
            dist_coeffs=data["dist_coeffs"],
            image_size=(data["image_width"], data["image_height"]),
            rms_px=float(data["rms_px"]),
            device_serial=data.get("device_serial"),
            per_view_errors_px=tuple(map(float, data.get("per_view_errors_px", []))),
        )

    def save(self, path: Path) -> None:
        with Path(path).open("w", encoding="utf-8") as output:
            json.dump(self.to_dict(), output, indent=2, ensure_ascii=False, allow_nan=False)
            output.write("\n")


def load_calibration(path: Path) -> Calibration:
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return Calibration.from_dict(data)
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise ValueError("Diese Datei enthält keine unterstützte Kamerakalibrierung.") from exc


@dataclass(frozen=True)
class CalibrationObservation:
    object_points_mm: np.ndarray
    image_points_px: np.ndarray
    image_size: tuple[int, int]

    @classmethod
    def from_detection(
        cls, detection: Detection, image_size: tuple[int, int]
    ) -> CalibrationObservation:
        observation = cls(
            np.array(detection.object_points_mm, dtype=np.float32, copy=True).reshape(-1, 3),
            np.array(detection.image_points_px, dtype=np.float32, copy=True).reshape(-1, 2),
            image_size,
        )
        observation.validate()
        return observation

    def validate(self) -> None:
        if (
            len(self.image_points_px) < 12
            or len(self.object_points_mm) != len(self.image_points_px)
            or not np.isfinite(self.object_points_mm).all()
            or not np.isfinite(self.image_points_px).all()
        ):
            raise ValueError("Für ein Kalibrierbild werden mindestens 12 gültige Ecken benötigt.")
        hull = cv2.convexHull(self.image_points_px)
        if cv2.contourArea(hull) < 0.02 * math.prod(self.image_size):
            raise ValueError("Die erkannten Ecken sollten einen größeren Bildbereich abdecken.")


def calibrate(
    observations: Sequence[CalibrationObservation], device_serial: str | None = None
) -> Calibration:
    if len(observations) < MIN_CALIBRATION_VIEWS:
        raise ValueError(f"Mindestens {MIN_CALIBRATION_VIEWS} Kalibrierbilder aufnehmen.")

    image_size = observations[0].image_size
    for observation in observations:
        observation.validate()
        if observation.image_size != image_size:
            raise ValueError("Alle Kalibrierbilder müssen dieselbe Auflösung haben.")

    object_points = [observation.object_points_mm for observation in observations]
    image_points = [observation.image_points_px for observation in observations]
    try:
        rms, matrix, distortion, rotations, translations = cv2.calibrateCamera(
            object_points, image_points, image_size, None, None
        )
    except cv2.error as exc:
        raise ValueError("Die Kalibrierung ist fehlgeschlagen. Weitere Blickwinkel aufnehmen.") from exc

    normals = np.stack([cv2.Rodrigues(rotation)[0][:, 2] for rotation in rotations])
    if not np.isfinite(normals).all() or np.min(normals @ normals.T) > math.cos(math.radians(15)):
        raise ValueError("Das Board bei weiteren Kalibrierbildern stärker in mehrere Richtungen neigen.")
    if not math.isfinite(rms) or rms > 1.5:
        raise ValueError(f"Der Kalibrierfehler ist zu hoch ({rms:.2f} px). Die Aufnahmen prüfen.")

    errors = []
    for model_points, pixels, rotation, translation in zip(
        object_points, image_points, rotations, translations, strict=True
    ):
        projected, _ = cv2.projectPoints(model_points, rotation, translation, matrix, distortion)
        residuals = projected.reshape(-1, 2) - pixels
        errors.append(float(np.sqrt(np.mean(np.sum(residuals**2, axis=1)))))
    return Calibration(matrix, distortion, image_size, float(rms), device_serial, tuple(errors))
