"""Environment factory. PickPlaceMulti-Cube runs in the course image or a local Isaac install."""

from __future__ import annotations

from typing import Any

from starter.envs.container import isaac_runtime_ready

from .pick_place_cube import IsaacUnavailableError, PickPlaceCubeEnvAdapter, describe_install


def isaac_available() -> bool:
    return isaac_runtime_ready()


def make_env(cfg: dict[str, Any]):
    env_cfg = cfg.get("env", cfg)
    if not isaac_runtime_ready():
        raise IsaacUnavailableError(describe_install())
    image_height = int(env_cfg.get("image_height", 64))
    image_width = int(env_cfg.get("image_width", 64))
    max_steps = int(env_cfg.get("max_episode_steps", 900))
    include_ee = bool(env_cfg.get("include_ee_in_proprio", True))
    camera = str(env_cfg.get("camera", "front"))
    hz = float(env_cfg.get("control_hz", 30.0))
    sim_device = str(env_cfg.get("sim_device", "cuda:0"))
    return PickPlaceCubeEnvAdapter(
        camera=camera,
        image_height=image_height,
        image_width=image_width,
        include_ee_in_proprio=include_ee,
        control_hz=hz,
        n_envs=int(env_cfg.get("n_envs", 1)),
        device=sim_device,
        max_episode_steps=max_steps,
        dr_level=str(env_cfg.get("dr_level", "basic")),
        layout_limit=env_cfg.get("layout_limit", 50),
        layout_sampling=str(env_cfg.get("layout_sampling", "random")),
        layout_id=env_cfg.get("layout_id", None),
        randomize_camera_mount=bool(env_cfg.get("randomize_camera_mount", False)),
        randomize_camera=bool(env_cfg.get("randomize_camera", True)),
        randomize_light=bool(env_cfg.get("randomize_light", False)),
        randomize_color=bool(env_cfg.get("randomize_color", False)),
        gripper_effort_limit_sim=env_cfg.get("gripper_effort_limit_sim", None),
        calibration_file=env_cfg.get("calibration_file", "../calibration/camera.json"),
        use_wrist_camera=bool(env_cfg.get("use_wrist_camera", False)),
    )
