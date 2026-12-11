"""Load ``lerobot-rl-stu/calibration/camera.json`` and apply it to an Isaac camera.

The file is shared by RL rollouts and evaluation. ``null`` for ``front`` or ``wrist``
keeps the task camera, which is already the course rig's calibration: the front
camera renders the real 1280x720 fisheye model, the wrist camera the 640x480
rectified view. An object replaces that camera with a pinhole camera. ``front`` is
parented to the robot base and ``wrist`` to the gripper; both poses are the camera
frame expressed in that parent frame.

Isaac's pinhole camera always puts the principal point at the image center and
averages ``fx`` and ``fy``. This module keeps the average focal length and, when
``cx`` or ``cy`` is off center, renders a larger image and crops it so the
delivered frame matches the calibrated principal point.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from starter.config import PROJECT_ROOT

_CONVENTIONS = {
    "opencv": "ros",
    "ros": "ros",
    "opengl": "opengl",
    "world": "world",
}


@dataclass(frozen=True)
class CameraCalibration:
    """One camera in ``calibration/camera.json``."""

    name: str
    position_m: tuple[float, float, float]
    quaternion_wxyz: tuple[float, float, float, float]
    convention: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    render_width: int
    render_height: int
    crop_x: int
    crop_y: int

    @property
    def isaac_convention(self) -> str:
        return _CONVENTIONS[self.convention]


@dataclass(frozen=True)
class CalibrationFile:
    path: Path
    front: CameraCalibration | None
    wrist: CameraCalibration | None


def resolve_calibration_path(path: str | Path) -> Path:
    """Find the calibration file from the process cwd or the repo layout."""
    raw = Path(path).expanduser()
    candidates = [raw, Path.cwd() / raw, PROJECT_ROOT / raw, PROJECT_ROOT.parent / raw]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    searched = ", ".join(str(item) for item in candidates)
    raise FileNotFoundError(
        f"Camera calibration file not found: {path}. Looked at {searched}. "
        "RL and evaluation expect lerobot-rl-stu/calibration/camera.json."
    )


def load_calibration(path: str | Path) -> CalibrationFile:
    file_path = resolve_calibration_path(path)
    data = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "front" not in data:
        raise ValueError(f"{file_path} must be an object with a 'front' entry (null keeps the task camera)")
    front = data["front"]
    wrist = data.get("wrist")
    return CalibrationFile(
        path=file_path,
        front=None if front is None else _parse_camera("front", front, file_path),
        wrist=None if wrist is None else _parse_camera("wrist", wrist, file_path),
    )


def apply_camera_calibration(camera_cfg: Any, calib: CameraCalibration) -> None:
    """Replace a ``TiledCameraCfg`` lens with a pinhole and write pose and resolution."""
    import isaaclab.sim as sim_utils

    focal_px = 0.5 * (calib.fx + calib.fy)
    # 20 mm is only a scale shared by focal length and aperture; pixels are focal_px.
    pixel_mm = 20.0 / focal_px
    camera_cfg.offset.pos = calib.position_m
    camera_cfg.offset.rot = calib.quaternion_wxyz
    camera_cfg.offset.convention = calib.isaac_convention
    camera_cfg.width = calib.render_width
    camera_cfg.height = calib.render_height
    # The task front camera is a FisheyeCameraCfg; editing its fields would keep the fisheye projection.
    camera_cfg.spawn = sim_utils.PinholeCameraCfg(
        focal_length=20.0,
        horizontal_aperture=pixel_mm * calib.render_width,
        vertical_aperture=pixel_mm * calib.render_height,
        clipping_range=camera_cfg.spawn.clipping_range,
    )


def _parse_camera(name: str, data: Any, path: Path) -> CameraCalibration:
    if not isinstance(data, dict):
        raise ValueError(f"{path}: '{name}' must be an object")
    position = _vec(data, "position_m", 3, path, name)
    quaternion = _vec(data, "quaternion_wxyz", 4, path, name)
    norm = math.sqrt(sum(v * v for v in quaternion))
    if norm < 1e-8:
        raise ValueError(f"{path}: {name}.quaternion_wxyz has zero length")
    quaternion = tuple(v / norm for v in quaternion)
    convention = str(data.get("convention", "opencv"))
    if convention not in _CONVENTIONS:
        raise ValueError(
            f"{path}: {name}.convention must be one of {sorted(_CONVENTIONS)}, got {convention!r}"
        )
    width = _positive_int(data, "width", path, name)
    height = _positive_int(data, "height", path, name)
    fx = _positive_float(data, "fx", path, name)
    fy = _positive_float(data, "fy", path, name)
    cx = _float(data, "cx", path, name)
    cy = _float(data, "cy", path, name)
    render_width, render_height, crop_x, crop_y = _principal_point_crop(width, height, cx, cy)
    return CameraCalibration(
        name=name,
        position_m=position,  # type: ignore[arg-type]
        quaternion_wxyz=quaternion,  # type: ignore[arg-type]
        convention=convention,
        width=width,
        height=height,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        render_width=render_width,
        render_height=render_height,
        crop_x=crop_x,
        crop_y=crop_y,
    )


def _principal_point_crop(
    width: int, height: int, cx: float, cy: float
) -> tuple[int, int, int, int]:
    """Pad the render so a crop of ``width x height`` has principal point ``(cx, cy)``."""
    pad_x = math.ceil(abs(cx - width / 2.0))
    pad_y = math.ceil(abs(cy - height / 2.0))
    render_w = width + 2 * pad_x
    render_h = height + 2 * pad_y
    crop_x = int(round(render_w / 2.0 - cx))
    crop_y = int(round(render_h / 2.0 - cy))
    if crop_x < 0 or crop_y < 0 or crop_x + width > render_w or crop_y + height > render_h:
        raise ValueError(
            f"principal point crop ({crop_x}, {crop_y}, {width}, {height}) "
            f"falls outside the {render_w}x{render_h} render"
        )
    return render_w, render_h, crop_x, crop_y


def _vec(data: dict, key: str, n: int, path: Path, name: str) -> tuple[float, ...]:
    value = data.get(key)
    if not isinstance(value, (list, tuple)) or len(value) != n:
        raise ValueError(f"{path}: {name}.{key} must be {n} numbers")
    out = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in out):
        raise ValueError(f"{path}: {name}.{key} must be finite")
    return out


def _positive_int(data: dict, key: str, path: Path, name: str) -> int:
    value = _float(data, key, path, name)
    if value != int(value) or int(value) <= 0:
        raise ValueError(f"{path}: {name}.{key} must be a positive integer")
    return int(value)


def _positive_float(data: dict, key: str, path: Path, name: str) -> float:
    value = _float(data, key, path, name)
    if value <= 0:
        raise ValueError(f"{path}: {name}.{key} must be positive")
    return value


def _float(data: dict, key: str, path: Path, name: str) -> float:
    if key not in data:
        raise ValueError(f"{path}: {name}.{key} is required")
    value = float(data[key])
    if not math.isfinite(value):
        raise ValueError(f"{path}: {name}.{key} must be finite")
    return value
