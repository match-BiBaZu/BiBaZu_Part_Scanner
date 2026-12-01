"""On-disk scan sessions and lossless, full-resolution captures."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from .board import DEFAULT_BOARD, Detection
from .calibration import Calibration


MANIFEST = "session.json"


def _atomic_write(destination: Path, content: bytes) -> None:
    descriptor, name = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


class Session:
    def __init__(self, path: Path, document: dict) -> None:
        self.path = path
        self._document = document
        self._lock = threading.RLock()

    @classmethod
    def create(cls, path: Path, part_name: str) -> Session:
        path = Path(path).resolve()
        if not part_name.strip():
            raise ValueError("Einen Namen für das Bauteil eingeben.")
        path.mkdir(parents=True, exist_ok=True)
        if any(path.iterdir()):
            raise ValueError("Für eine neue Sitzung einen leeren Ordner auswählen.")
        frames_dir = path / "frames"
        frames_dir.mkdir()
        document = {
            "schema_version": 1,
            "part_name": part_name.strip(),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "target": DEFAULT_BOARD.to_dict(),
            "pose_convention": "p_camera_mm = T_camera_from_board @ p_board_mm (homogeneous)",
            "calibration": None,
            "groups": [{"id": uuid4().hex, "name": "Lage 1"}],
            "frames": [],
        }
        session = cls(path, document)
        try:
            session._replace_document(document)
        except Exception:
            frames_dir.rmdir()
            raise
        return session

    @classmethod
    def open(cls, path: Path) -> Session:
        path = Path(path).resolve()
        if path.is_file() and path.name == MANIFEST:
            path = path.parent
        try:
            document = json.loads((path / MANIFEST).read_text(encoding="utf-8"))
            if document.get("schema_version") != 1 or document["target"] != DEFAULT_BOARD.to_dict():
                raise ValueError("Unbekannte Sitzungs- oder Targetversion.")
            if document["calibration"] is not None:
                Calibration.from_dict(document["calibration"])
            group_ids = {group["id"] for group in document["groups"]}
            frames_dir = path / "frames"
            if not frames_dir.is_dir() or frames_dir.is_symlink():
                raise ValueError("Der Bilderordner der Sitzung ist ungültig.")
            for frame in document["frames"]:
                image = Path(frame["image"])
                if (
                    frame["group_id"] not in group_ids
                    or image.parent != Path("frames")
                    or image.suffix != ".png"
                    or not (path / image).is_file()
                    or (path / image).is_symlink()
                ):
                    raise ValueError("Eine Aufnahme im Sitzungsmanifest ist ungültig oder fehlt.")
            document["part_name"]
        except (AttributeError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError("Das Sitzungsmanifest ist ungültig.") from exc
        return cls(path, document)

    @property
    def part_name(self) -> str:
        return self._document["part_name"]

    @property
    def groups(self) -> list[dict]:
        return deepcopy(self._document["groups"])

    @property
    def frames(self) -> list[dict]:
        return deepcopy(self._document["frames"])

    @property
    def calibration(self) -> Calibration | None:
        data = self._document["calibration"]
        return Calibration.from_dict(data) if data is not None else None

    def _replace_document(self, document: dict) -> None:
        content = json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        _atomic_write(self.path / MANIFEST, content.encode("utf-8"))
        self._document = document

    def add_group(self, name: str) -> str:
        if not name.strip():
            raise ValueError("Einen Namen für die Bauteillage eingeben.")
        group_id = uuid4().hex
        with self._lock:
            groups = [*self._document["groups"], {"id": group_id, "name": name.strip()}]
            self._replace_document({**self._document, "groups": groups})
        return group_id

    def set_calibration(self, calibration: Calibration) -> None:
        calibration_data = calibration.to_dict()
        with self._lock:
            if calibration_data == self._document["calibration"]:
                return
            if any(frame["T_camera_from_board"] is not None for frame in self._document["frames"]):
                raise ValueError("Für eine neue Kalibrierung eine neue Scansitzung anlegen.")
            self._replace_document({**self._document, "calibration": calibration_data})

    def save_frame(
        self,
        group_id: str,
        image_bgr: np.ndarray,
        metadata: dict,
        detection: Detection,
        quality: dict | None = None,
    ) -> dict:
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or image_bgr.dtype != np.uint8:
            raise ValueError("Ein 8-Bit-Farbbild mit drei Kanälen wird benötigt.")
        height, width = image_bgr.shape[:2]
        frame_id = uuid4().hex
        image = Path("frames") / f"{frame_id}.png"
        with self._lock:
            if not any(group["id"] == group_id for group in self._document["groups"]):
                raise ValueError("Die Aufnahmelage ist in dieser Sitzung unbekannt.")
            calibration = self.calibration
            pose = detection.T_camera_from_board
            error = detection.reprojection_error_px
            status = detection.status
            if calibration is None or not calibration.compatible((width, height), metadata.get("device_serial")):
                pose = error = None
                status = "no_calibration" if calibration is None else "calibration_mismatch"

            record = {
                "id": frame_id,
                "group_id": group_id,
                "image": image.as_posix(),
                "image_size": [width, height],
                "metadata": deepcopy(metadata),
                "corner_ids": detection.corner_ids.reshape(-1).tolist(),
                "image_points_px": detection.image_points_px.reshape(-1, 2).tolist(),
                "marker_count": detection.marker_count,
                "T_camera_from_board": pose.tolist() if pose is not None else None,
                "reprojection_error_px": error,
                "quality": {**deepcopy(quality or {}), "status": status, "board_status": detection.status},
                "rejected": False,
            }
            success, png = cv2.imencode(".png", image_bgr)
            if not success:
                raise OSError("Die Aufnahme konnte nicht als PNG gespeichert werden.")
            _atomic_write(self.path / image, png.tobytes())
            try:
                frames = [*self._document["frames"], record]
                self._replace_document({**self._document, "frames": frames})
            except Exception:
                (self.path / image).unlink(missing_ok=True)
                raise
        return deepcopy(record)

    def set_rejected(self, frame_id: str, rejected: bool) -> None:
        with self._lock:
            frames = self._document["frames"]
            if not any(frame["id"] == frame_id for frame in frames):
                raise ValueError("Die Aufnahme ist in dieser Sitzung unbekannt.")
            updated = [
                {**frame, "rejected": bool(rejected)} if frame["id"] == frame_id else frame for frame in frames
            ]
            self._replace_document({**self._document, "frames": updated})
