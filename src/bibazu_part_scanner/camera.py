"""Frame sources for the IDS USB3 Vision camera and recorded images."""

from __future__ import annotations

import math
import time
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np


_IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
_FRAME_SIZE = (2448, 2048)
_PIXEL_FORMAT = "BayerRG8"
_STREAM_BUFFERS = 4


@dataclass(frozen=True)
class Frame:
    bgr: np.ndarray
    metadata: dict[str, Any]


class CameraUnavailableError(RuntimeError):
    """The local backend or a requested camera could not be opened."""


def _load_aravis() -> Any:
    # Replay can run on systems without GObject Introspection or Aravis.
    try:
        import gi

        gi.require_version("Aravis", "0.8")
        from gi.repository import Aravis
    except (ImportError, ValueError) as exc:
        raise CameraUnavailableError(
            "Für die IDS-Kamera werden PyGObject (python3-gi) und Aravis 0.8 "
            "(gir1.2-aravis-0.8) benötigt."
        ) from exc
    return Aravis


def discover_ids_devices() -> list[dict[str, str]]:
    aravis = _load_aravis()
    aravis.update_device_list()
    devices = []
    for index in range(aravis.get_n_devices()):
        vendor = aravis.get_device_vendor(index) or ""
        model = aravis.get_device_model(index) or ""
        if vendor.strip().casefold().startswith("ids") or model.startswith("U3-328"):
            devices.append(
                {
                    "id": aravis.get_device_id(index) or "",
                    "vendor": vendor,
                    "model": model,
                    "serial": aravis.get_device_serial_nbr(index) or "",
                    "protocol": aravis.get_device_protocol(index) or "",
                }
            )
    return devices


def _capture_times() -> dict[str, int | str]:
    return {
        "host_monotonic_ns": time.monotonic_ns(),
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _clamp(value: float, bounds: tuple[float, float]) -> float:
    if not math.isfinite(value):
        raise ValueError("Der Kamerawert muss endlich sein.")
    lower, upper = bounds
    return min(max(value, lower), upper)


class IdsSource:
    """Full-sensor Aravis source. Call all methods from the owning worker thread."""

    def __init__(self, device_id: str | None = None) -> None:
        self._device_id = device_id
        self._camera: Any = None
        self._device: Any = None
        self._stream: Any = None
        self._aravis: Any = None
        self._identity: dict[str, str] = {}
        self._settings: dict[str, Any] = {}

    def open(self) -> dict[str, Any]:
        if self._camera is None:
            devices = discover_ids_devices()
            if self._device_id is not None:
                devices = [device for device in devices if device["id"] == self._device_id]
            if not devices:
                selection = f" ({self._device_id})" if self._device_id else ""
                raise CameraUnavailableError(
                    f"IDS-Kamera{selection} nicht gefunden. USB-Verbindung und Zugriffsrechte prüfen."
                )
            if len(devices) > 1:
                ids = ", ".join(device["id"] for device in devices)
                raise CameraUnavailableError(f"Mehrere IDS-Kameras gefunden. Kamera-ID auswählen: {ids}")

            self._aravis = _load_aravis()
            self._identity = devices[0]
            try:
                self._camera = self._aravis.Camera.new(self._identity["id"])
                if self._camera is None:
                    raise CameraUnavailableError("Die IDS-Kamera konnte nicht geöffnet werden.")
                self._device = self._camera.get_device()
                with suppress(Exception):
                    self._camera.stop_acquisition()
                self._configure()
                self._settings = self._read_settings()
                self._start_stream()
            except Exception:
                self.close()
                raise

        return {
            **self._identity,
            **self._settings,
            "source": "ids",
            "exposure_bounds_us": list(self._camera.get_exposure_time_bounds()),
            "gain_bounds": list(self._camera.get_gain_bounds()),
            "auto_exposure_available": self._feature_available("ExposureAuto"),
            "auto_white_balance_available": self._feature_available("BalanceWhiteAuto"),
        }

    def _configure(self) -> None:
        camera = self._camera
        device = self._device
        for feature in ("OffsetX", "OffsetY"):
            device.set_integer_feature_value(feature, 0)
        camera.set_binning(1, 1)
        if tuple(camera.get_sensor_size()) != _FRAME_SIZE:
            raise CameraUnavailableError("Die Kamera hat nicht die erwartete Auflösung 2448 × 2048.")
        camera.set_region(0, 0, *_FRAME_SIZE)
        camera.set_pixel_format_from_string(_PIXEL_FORMAT)
        camera.set_acquisition_mode(self._aravis.AcquisitionMode.CONTINUOUS)
        device.set_string_feature_value("TriggerSelector", "ExposureStart")
        device.set_string_feature_value("TriggerMode", "Off")
        for feature in ("ExposureAuto", "GainAuto", "BalanceWhiteAuto"):
            if self._feature_available(feature):
                device.set_string_feature_value(feature, "Off")
        camera.set_exposure_time(_clamp(15000.0, camera.get_exposure_time_bounds()))
        camera.set_gain(_clamp(1.0, camera.get_gain_bounds()))
        camera.set_frame_rate(_clamp(15.0, camera.get_frame_rate_bounds()))

        if tuple(camera.get_region()) != (0, 0, *_FRAME_SIZE) or tuple(camera.get_binning()) != (1, 1):
            raise CameraUnavailableError("Die IDS-Kamera liefert kein unbeschnittenes Vollbild.")

    def _feature_available(self, name: str) -> bool:
        return bool(self._device.is_feature_available(name))

    def _read_white_balance(self) -> dict[str, Any]:
        device = self._device
        mode = (
            device.get_string_feature_value("BalanceWhiteAuto")
            if self._feature_available("BalanceWhiteAuto")
            else None
        )
        ratios: dict[str, float] = {}
        if self._feature_available("BalanceRatioSelector") and self._feature_available("BalanceRatio"):
            # Some firmware versions expose read-only balance ratios. Keep any
            # successfully read values and restore the original channel selection.
            with suppress(Exception):
                selector = "BalanceRatioSelector"
                original = device.get_string_feature_value(selector)
                try:
                    for channel in device.dup_available_enumeration_feature_values_as_strings(selector):
                        device.set_string_feature_value(selector, channel)
                        ratios[channel.lower()] = float(device.get_float_feature_value("BalanceRatio"))
                finally:
                    device.set_string_feature_value(selector, original)
        return {"mode": mode, "ratios": ratios}

    def _read_settings(self) -> dict[str, Any]:
        camera = self._camera
        return {
            "roi": list(camera.get_region()),
            "binning": list(camera.get_binning()),
            "pixel_format": camera.get_pixel_format_as_string(),
            "exposure_us": float(camera.get_exposure_time()),
            "gain": float(camera.get_gain()),
            "white_balance": self._read_white_balance(),
        }

    def _start_stream(self) -> None:
        camera = self._camera
        stream = camera.create_stream(None, None)
        if stream is None:
            raise CameraUnavailableError("Der IDS-Bildstrom konnte nicht geöffnet werden.")
        payload = camera.get_payload()
        for _ in range(_STREAM_BUFFERS):
            stream.push_buffer(self._aravis.Buffer.new_allocate(payload))
        self._stream = stream
        camera.start_acquisition()

    def _stop_stream(self) -> None:
        if self._stream is not None:
            try:
                self._camera.stop_acquisition()
            finally:
                self._stream = None

    def close(self) -> None:
        with suppress(Exception):
            self._stop_stream()
        self._device = None
        self._camera = None

    def _require_open(self) -> None:
        if self._stream is None:
            raise RuntimeError("Die IDS-Kamera ist nicht geöffnet.")

    def read(self, timeout_ms: int = 500) -> Frame:
        self._require_open()
        stream = self._stream
        success = self._aravis.BufferStatus.SUCCESS
        deadline = time.monotonic_ns() + timeout_ms * 1_000_000

        while True:
            remaining_us = (deadline - time.monotonic_ns()) // 1000
            if remaining_us <= 0:
                raise TimeoutError(f"Kein vollständiges IDS-Bild innerhalb von {timeout_ms} ms.")
            latest = stream.timeout_pop_buffer(remaining_us)
            if latest is None:
                raise TimeoutError(f"Kein IDS-Bild innerhalb von {timeout_ms} ms.")
            if latest.get_status() == success:
                break
            stream.push_buffer(latest)

        try:
            # A fixed drain bound avoids postponing delivery under continuous input.
            for _ in range(_STREAM_BUFFERS - 1):
                newer = stream.try_pop_buffer()
                if newer is None:
                    break
                if newer.get_status() == success:
                    stream.push_buffer(latest)
                    latest = newer
                else:
                    stream.push_buffer(newer)

            timestamp = _capture_times()
            width = latest.get_image_width()
            height = latest.get_image_height()
            if (width, height) != _FRAME_SIZE:
                raise RuntimeError(f"Unerwartete Bildgröße der IDS-Kamera: {width} × {height}.")
            # Older Aravis 0.8 releases expose only the tightly packed image bytes.
            x_padding, _ = latest.get_image_padding() if hasattr(latest, "get_image_padding") else (0, 0)
            stride = width + x_padding
            raw = np.frombuffer(latest.get_data(), dtype=np.uint8, count=stride * height)
            mosaic = raw.reshape(height, stride)[:, :width]
            bgr = cv2.cvtColor(mosaic, cv2.COLOR_BayerRGGB2BGR)
            metadata = {
                **self._settings,
                **timestamp,
                "source": "ids",
                "device_id": self._identity["id"],
                "device_serial": self._identity["serial"],
                "model": self._identity["model"],
                "frame_id": int(latest.get_frame_id()),
                "camera_timestamp_ns": int(latest.get_timestamp()),
            }
            return Frame(bgr, metadata)
        finally:
            stream.push_buffer(latest)

    def _refresh_stream(self) -> None:
        """Apply a metadata snapshot to fresh frames after a setting change."""
        try:
            self._stop_stream()
            self._settings = self._read_settings()
            self._start_stream()
        except Exception:
            self.close()
            raise

    def set_exposure(self, exposure_us: float) -> float:
        self._require_open()
        value = _clamp(exposure_us, self._camera.get_exposure_time_bounds())
        self._camera.set_exposure_time(value)
        self._refresh_stream()
        return self._settings["exposure_us"]

    def set_gain(self, gain: float) -> float:
        self._require_open()
        value = _clamp(gain, self._camera.get_gain_bounds())
        self._camera.set_gain(value)
        self._refresh_stream()
        return self._settings["gain"]

    def _run_auto_once(self, feature: str, label: str) -> None:
        self._require_open()
        if not self._feature_available(feature):
            raise RuntimeError(f"Automatische Einstellung für {label} ist an dieser Kamera nicht verfügbar.")
        device = self._device
        device.set_string_feature_value(feature, "Once")
        try:
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and device.get_string_feature_value(feature) != "Off":
                time.sleep(0.05)
        finally:
            device.set_string_feature_value(feature, "Off")
            self._refresh_stream()

    def auto_exposure(self) -> float:
        self._run_auto_once("ExposureAuto", "Belichtung")
        return self._settings["exposure_us"]

    def auto_white_balance(self) -> None:
        self._run_auto_once("BalanceWhiteAuto", "Weißabgleich")


class ReplaySource:
    """Display a still from a folder until the caller steps to another image."""

    def __init__(self, directory: Path | str) -> None:
        self._directory = Path(directory)
        self._paths: list[Path] = []
        self._index = 0
        self._bgr: np.ndarray | None = None

    def open(self) -> dict[str, Any]:
        if self._bgr is None:
            paths = sorted(
                path
                for path in self._directory.iterdir()
                if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
            )
            if not paths:
                raise ValueError(f"Keine Bilddateien im Ordner {self._directory} gefunden.")
            self._paths = paths
            self._select(0)
        return {**self._metadata(), "serial": None, "id": None, "image_count": len(self._paths)}

    def _select(self, index: int) -> None:
        path = self._paths[index]
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None or bgr.size == 0:
            raise ValueError(f"Bild konnte nicht gelesen werden: {path}")
        self._bgr = bgr
        self._index = index

    def close(self) -> None:
        self._bgr = None
        self._paths = []

    def seek(self, offset: int) -> None:
        if self._bgr is None:
            raise RuntimeError("Der Bildordner ist nicht geöffnet.")
        index = (self._index + offset) % len(self._paths)
        if index != self._index:
            self._select(index)

    def _metadata(self) -> dict[str, Any]:
        assert self._bgr is not None
        height, width = self._bgr.shape[:2]
        return {
            "source": "replay",
            "source_file": self._paths[self._index].name,
            "device_id": None,
            "device_serial": None,
            "model": "Bildordner",
            "frame_id": self._index + 1,
            "camera_timestamp_ns": None,
            "pixel_format": "BGR8",
            "roi": [0, 0, width, height],
            "binning": None,
            "exposure_us": None,
            "gain": None,
            "white_balance": None,
        }

    def read(self, timeout_ms: int = 500) -> Frame:
        if self._bgr is None:
            raise RuntimeError("Der Bildordner ist nicht geöffnet.")
        return Frame(self._bgr, {**self._metadata(), **_capture_times()})
