"""Adapter for LeIsaac PickPlaceMulti-Cube. No object GT in policy observations.

Created inside the course container as ``ManagerBasedRLEnv(PickPlaceMultiCubeEnvCfg)``.
LeIsaac registers this task as ``LeIsaac-SO101-PickPlaceMulti-Cube-v0``.
"""

from __future__ import annotations

import os
import sys
from typing import Any

import numpy as np

from starter.envs.calibration import (
    CalibrationFile,
    CameraCalibration,
    apply_camera_calibration,
    load_calibration,
)
from starter.envs.pick_place_cube_privileged import (
    DISTRACTOR_NAMES,
    ROBOT_BASE_NAME,
    ROBOT_NAME,
    TARGET_NAME,
    ZONE_NAME,
    PickPlaceCubePrivilegedState,
    PickPlaceCubePrivilegedStateSpec,
)
from starter.interfaces.action import (
    ActionSpec,
    clip_action,
    motor_to_radians,
    radians_to_motor,
    radians_velocity_to_motor,
)
from starter.interfaces.observation import Observation, ObservationSpec, pack_proprio, proprio_dim

TASK_ID = "LeIsaac-SO101-PickPlaceMulti-Cube-v0"
SPARSE_SUCCESS_REWARD = 1.0
LEISAAC_SOURCE = "/leisaac/source/leisaac"
_SIM_APP: Any | None = None


class IsaacUnavailableError(ImportError):
    """Raised when Isaac Sim / LeIsaac cannot be imported."""


def describe_install() -> str:
    return (
        "PickPlaceMulti-Cube is created with Isaac Lab and LeIsaac, either in the course image "
        "or in a local interpreter that can import isaaclab and leisaac. The task is "
        "ManagerBasedRLEnv(PickPlaceMultiCubeEnvCfg) (LeIsaac-SO101-PickPlaceMulti-Cube-v0). "
        "From a host Python without those packages, `python -m starter.scripts.smoke_test` "
        "re-execs into the course image. Set LEISAAC_LOCAL_PATH if you want the container to "
        "mount a local leisaac checkout instead of the image's /leisaac."
    )


def try_import_leisaac() -> tuple[bool, str]:
    try:
        import isaaclab  # noqa: F401
    except Exception as exc:  # pragma: no cover - optional
        return False, f"isaaclab import failed: {exc}"
    try:
        import leisaac  # noqa: F401
    except Exception as exc:  # pragma: no cover
        return False, f"leisaac import failed: {exc}"
    return True, "ok"


def _launch_sim_app(device: str) -> Any:
    """Start Isaac before any isaaclab.envs import. Headless, with cameras."""
    global _SIM_APP
    if _SIM_APP is not None:
        return _SIM_APP
    import argparse

    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    app_args, _unknown = parser.parse_known_args()
    app_args.headless = True
    app_args.enable_cameras = True
    app_args.device = device if str(device).startswith("cuda") else "cuda:0"
    _SIM_APP = AppLauncher(app_args).app
    return _SIM_APP


def _resolve_leisaac_source() -> str | None:
    local = os.environ.get("LEISAAC_LOCAL_PATH")
    if local:
        cand = os.path.join(local, "source", "leisaac")
        if os.path.isdir(cand):
            return cand
        if os.path.isdir(local):
            return local
    if os.path.isdir(LEISAAC_SOURCE):
        return LEISAAC_SOURCE
    return None


def _import_pick_place_cube():
    """Import PickPlaceMultiCubeEnvCfg and ManagerBasedRLEnv with clean sys.path."""
    from starter.envs.container import in_course_container

    if in_course_container():
        src = _resolve_leisaac_source()
        if src and src not in sys.path:
            sys.path.insert(0, src)
        # The image may expose a USD directory named leisaac; reload the Python package.
        for name in list(sys.modules):
            if name == "leisaac" or name.startswith("leisaac."):
                del sys.modules[name]
    from isaaclab.envs import ManagerBasedRLEnv
    from leisaac.tasks.pick_place_multi_cube.pick_place_multi_cube_env_cfg import (
        PickPlaceMultiCubeEnvCfg,
    )

    return PickPlaceMultiCubeEnvCfg, ManagerBasedRLEnv


def shutdown_sim_app() -> None:
    """Close Kit. Isaac's app.close() ends the process, so call this last."""
    global _SIM_APP
    app = _SIM_APP
    _SIM_APP = None
    if app is None:
        return
    app.close()


class PickPlaceCubeEnvAdapter:
    """Wrap ``LeIsaac-SO101-PickPlaceMulti-Cube-v0`` into the starter Gym-like schema.

    Conversion of batch dim, dtype, image layout, action clip, layout pinning,
    and terminated/truncated is centralized here so BC/RL/eval never parse
    Isaac dicts directly.
    """

    name = TASK_ID

    def __init__(
        self,
        raw_env: Any | None = None,
        *,
        camera: str = "front",
        image_height: int = 64,
        image_width: int = 64,
        include_ee_in_proprio: bool = True,
        control_hz: float = 30.0,
        n_envs: int = 1,
        device: str = "cuda:0",
        max_episode_steps: int = 900,
        dr_level: str = "basic",
        layout_limit: int | None = 50,
        layout_sampling: str = "random",
        layout_id: int | None = None,
        randomize_camera_mount: bool = False,
        randomize_camera: bool = True,
        randomize_light: bool = False,
        randomize_color: bool = False,
        gripper_effort_limit_sim: float | None = None,
        calibration_file: str | None = None,
        use_wrist_camera: bool = False,
    ) -> None:
        if not calibration_file:
            raise ValueError(
                "calibration_file is required. Point env.calibration_file at "
                "lerobot-rl-stu/calibration/camera.json."
            )
        self.calibration: CalibrationFile = load_calibration(calibration_file)
        self.use_wrist_camera = bool(use_wrist_camera)
        self.camera = "front+wrist" if self.use_wrist_camera else camera
        self.include_ee = include_ee_in_proprio
        self.device = device
        self.n_envs = int(n_envs)
        self.max_episode_steps = int(max_episode_steps)
        self.dr_level = str(dr_level)
        self.layout_limit = None if layout_limit is None else int(layout_limit)
        self.layout_sampling = str(layout_sampling)
        self._default_layout_id = None if layout_id is None else int(layout_id)
        self.randomize_camera_mount = bool(randomize_camera_mount)
        self.randomize_camera = bool(randomize_camera)
        self.randomize_light = bool(randomize_light)
        self.randomize_color = bool(randomize_color)
        self.gripper_effort_limit_sim = (
            None if gripper_effort_limit_sim is None else float(gripper_effort_limit_sim)
        )
        self._owns_env = raw_env is None
        self._vector_env = None
        self._app = None
        self._raw = raw_env if raw_env is not None else self._make_raw_env()
        self._unwrapped = self._unwrap(self._raw)
        self.action_spec = ActionSpec(frequency_hz=control_hz)
        view_count = 2 if self.use_wrist_camera else 1
        self.observation_spec = ObservationSpec(
            image_shape=(image_height, image_width * view_count, 3),
            camera=self.camera,
            proprio_dim=proprio_dim(include_ee_in_proprio),
            include_ee_in_proprio=include_ee_in_proprio,
            control_hz=control_hz,
        )
        self.privileged_spec = PickPlaceCubePrivilegedStateSpec()
        self._episode_id = -1
        self._step_count = 0
        self._last_action = np.zeros(self.action_spec.dim, dtype=np.float32)

    def _make_raw_env(self) -> Any:
        from starter.envs.container import isaac_runtime_ready

        if not isaac_runtime_ready():
            raise IsaacUnavailableError(describe_install())
        try:
            self._app = _launch_sim_app(self.device)
            env_cls, manager_cls = _import_pick_place_cube()
            cfg_kwargs: dict[str, Any] = {
                "dr_level": self.dr_level,
                "layout_limit": self.layout_limit,
                "layout_sampling": self.layout_sampling,
                "layout_id": self._default_layout_id,
                "randomize_camera_mount": self.randomize_camera_mount,
                "randomize_camera": self.randomize_camera,
                "randomize_light": self.randomize_light,
                "randomize_color": self.randomize_color,
                "print_target_on_reset": False,
            }
            if self.gripper_effort_limit_sim is not None:
                cfg_kwargs["gripper_effort_limit_sim"] = self.gripper_effort_limit_sim
            # Pass DR / layout flags at construction time so __post_init__/_apply_dr
            # mounts the exact requested event terms.
            env_cfg = env_cls(**cfg_kwargs)
            # RL rollouts and evaluation do not export HDF5 demos; clearing the inherited
            # recorder avoids buffering 640x640 RGB frames and full scene states in memory.
            env_cfg.recorders = {}
            # Render after the reset events so the zone bars are already on the square.
            # The baked image may predate the same flag on the task config.
            env_cfg.rerender_on_reset = True
            env_cfg.scene.num_envs = self.n_envs
            env_cfg.sim.device = self.device if str(self.device).startswith("cuda") else "cuda:0"
            # so101leader uses absolute joint-position targets matching LeRobot motor units.
            self._apply_calibration(env_cfg)
            env_cfg.use_teleop_device("so101leader")
            env_cfg.actions.arm_action.use_default_offset = False
            env_cfg.actions.gripper_action.use_default_offset = False
            env_cfg.actions.arm_action.preserve_order = True
            env_cfg.actions.gripper_action.preserve_order = True
            dt = float(env_cfg.sim.dt) * int(env_cfg.decimation)
            env_cfg.episode_length_s = float(self.max_episode_steps) * dt
            return manager_cls(cfg=env_cfg)
        except IsaacUnavailableError:
            raise
        except Exception as exc:
            raise IsaacUnavailableError(
                f"PickPlaceMulti-Cube creation failed: {exc}\n{describe_install()}"
            ) from exc

    def _apply_calibration(self, env_cfg: Any) -> None:
        """Override task cameras that ``camera.json`` replaces; drop the wrist unless requested."""
        if getattr(env_cfg.scene, "front", None) is None:
            raise RuntimeError("PickPlaceMulti-Cube scene has no front camera")
        if self.calibration.front is not None:
            apply_camera_calibration(env_cfg.scene.front, self.calibration.front)
        if self.use_wrist_camera:
            if getattr(env_cfg.scene, "wrist", None) is None:
                raise RuntimeError("PickPlaceMulti-Cube scene has no wrist camera")
            if self.calibration.wrist is not None:
                apply_camera_calibration(env_cfg.scene.wrist, self.calibration.wrist)
        else:
            env_cfg.scene.wrist = None
            if getattr(env_cfg.observations.policy, "wrist", None) is not None:
                env_cfg.observations.policy.wrist = None

    def _unwrap(self, env: Any) -> Any:
        cur = env
        for attr in ("envs", "unwrapped"):
            if attr == "envs" and hasattr(cur, "envs"):
                try:
                    cur = cur.envs[0]
                except Exception:
                    pass
            if hasattr(cur, "unwrapped"):
                try:
                    cur = cur.unwrapped
                except Exception:
                    pass
        return cur

    def reset(
        self,
        seed: int | None = None,
        *,
        layout_id: int | None = None,
    ) -> tuple[Observation, dict[str, Any]]:
        self._episode_id += 1
        self._step_count = 0
        self._last_action = np.zeros(self.action_spec.dim, dtype=np.float32)
        cfg = getattr(self._unwrapped, "cfg", None)
        if cfg is not None and hasattr(cfg, "layout_id"):
            cfg.layout_id = self._default_layout_id if layout_id is None else int(layout_id)
        kwargs: dict[str, Any] = {}
        if seed is not None:
            kwargs["seed"] = seed
        try:
            result = self._raw.reset(**kwargs)
        except TypeError:
            result = self._raw.reset()
        obs_raw, _info_raw = self._split_reset(result)
        obs_raw = self._drop_spawn_frame(obs_raw)
        obs = self._convert_obs(obs_raw)
        info = self._public_info(success=False, reason="", reward=0.0)
        return obs, info

    def _drop_spawn_frame(self, obs_raw: Any) -> Any:
        """Advance one control step and return that frame, without counting it.

        The reset observation is still the spawn render: the zone bars are a cross
        and the carpet has not been drawn. Holding the current joint target for one
        step renders the square and the carpet. The episode clock is rewound so
        this frame is not a student step.
        """
        policy = self._policy_dict(obs_raw)
        joint = policy.get("joint_pos")
        if joint is None:
            return obs_raw
        import torch

        hold = torch.as_tensor(joint, device=self._unwrapped.device, dtype=torch.float32)
        if hold.ndim == 1:
            hold = hold.unsqueeze(0)
        stepped = self._raw.step(hold)
        obs_raw, _reward, _terminated, _truncated, _info = self._split_step(stepped)
        raw = self._unwrapped
        if hasattr(raw, "episode_length_buf"):
            raw.episode_length_buf.zero_()
        if hasattr(raw, "common_step_counter"):
            raw.common_step_counter = max(0, int(raw.common_step_counter) - 1)
        return obs_raw

    def step(self, action: np.ndarray) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        action = clip_action(np.asarray(action, dtype=np.float32), self.action_spec)
        isaac_action = self._to_isaac_action(action)
        result = self._raw.step(isaac_action)
        obs_raw, _reward, terminated, truncated, info_raw = self._split_step(result)
        obs = self._convert_obs(obs_raw)
        terminated_b = bool(self._first_bool(terminated))
        truncated_b = bool(self._first_bool(truncated))
        success = self._read_term_bool("success")
        dropped = self._read_term_bool("object_dropped")
        used_reward = SPARSE_SUCCESS_REWARD if success else 0.0
        reason = self._infer_reason(success, dropped, terminated_b, truncated_b, info_raw)
        self._last_action = action
        self._step_count += 1
        info = self._public_info(success=success, reason=reason, reward=used_reward)
        return obs, used_reward, terminated_b, truncated_b, info

    def close(self) -> None:
        for obj in (self._raw, self._vector_env, self._unwrapped):
            if obj is not None and hasattr(obj, "close"):
                try:
                    obj.close()
                except Exception:
                    pass
        self._app = None

    def _split_reset(self, result: Any) -> tuple[Any, dict]:
        if isinstance(result, tuple) and len(result) == 2:
            return result[0], result[1] if isinstance(result[1], dict) else {}
        return result, {}

    def _split_step(self, result: Any) -> tuple[Any, Any, Any, Any, dict]:
        if not isinstance(result, tuple):
            raise RuntimeError(f"Unexpected step return: {type(result)}")
        if len(result) == 5:
            obs, reward, terminated, truncated, info = result
            return obs, reward, terminated, truncated, info if isinstance(info, dict) else {}
        if len(result) == 4:
            obs, reward, done, info = result
            return obs, reward, done, False, info if isinstance(info, dict) else {}
        raise RuntimeError(f"Unexpected step tuple length {len(result)}")

    def _convert_obs(self, obs_raw: Any) -> Observation:
        policy = self._policy_dict(obs_raw)
        image = self._policy_image(policy)
        joint_pos = self._extract_vec(policy, ("joint_pos", "observation.state"), default=6)
        joint_vel = self._extract_vec(policy, ("joint_vel",), default=6)
        echoed = self._extract_vec(policy, ("actions", "last_action"), default=6, required=False)
        if "joint_pos" in policy or "observation.state" in policy:
            joint_pos = radians_to_motor(joint_pos)
        if "joint_vel" in policy:
            joint_vel = radians_velocity_to_motor(joint_vel)
        if echoed is not None:
            last_action = radians_to_motor(echoed)
        else:
            last_action = self._last_action
        ee = self._extract_ee(policy)
        proprio = pack_proprio(joint_pos, joint_vel, last_action, ee, include_ee=self.include_ee)
        return Observation(
            image=image,
            proprio=proprio,
            metadata={
                "camera": self.camera,
                "env": self.name,
                "episode_id": self._episode_id,
            },
        )

    def _policy_dict(self, obs_raw: Any) -> dict[str, Any]:
        if not isinstance(obs_raw, dict):
            raise ValueError("Isaac observation is not a dict; cannot convert safely.")
        if "policy" in obs_raw and isinstance(obs_raw["policy"], dict):
            policy = dict(obs_raw["policy"])
        else:
            policy = dict(obs_raw)
        policy.pop("subtask_terms", None)
        return policy

    def _policy_image(self, policy: dict[str, Any]) -> np.ndarray:
        """Calibrated front view, with the wrist view concatenated on the right when enabled."""
        height = int(self.observation_spec.image_shape[0])
        width = int(self.observation_spec.image_shape[1])
        view_width = width // 2 if self.use_wrist_camera else width
        front = self._resize(
            self._crop(self._read_camera(policy, "front"), self.calibration.front), height, view_width
        )
        if not self.use_wrist_camera:
            return front
        wrist = self._resize(
            self._crop(self._read_camera(policy, "wrist"), self.calibration.wrist), height, view_width
        )
        return np.ascontiguousarray(np.concatenate([front, wrist], axis=1))

    def _read_camera(self, policy: dict[str, Any], name: str) -> np.ndarray:
        raw = policy.get(name)
        if raw is None:
            raw = policy.get(f"observation.images.{name}")
        if raw is None:
            raise KeyError(
                f"Policy observation has no {name!r} image. Keys: {sorted(policy)}"
            )
        img = np.asarray(self._to_numpy(raw))
        if img.ndim == 4:
            img = img[0]
        if img.ndim == 3 and img.shape[0] in (1, 3) and img.shape[-1] not in (1, 3):
            img = np.transpose(img, (1, 2, 0))
        if img.dtype != np.uint8:
            img = img.astype(np.float32)
            if img.max() <= 1.01:
                img = img * 255.0
            img = np.clip(img, 0, 255).astype(np.uint8)
        if img.shape[-1] > 3:
            img = img[:, :, :3]
        return np.ascontiguousarray(img)

    @staticmethod
    def _crop(image: np.ndarray, calib: CameraCalibration | None) -> np.ndarray:
        if calib is None:
            return image
        y0, x0 = calib.crop_y, calib.crop_x
        cropped = image[y0 : y0 + calib.height, x0 : x0 + calib.width]
        if cropped.shape[0] != calib.height or cropped.shape[1] != calib.width:
            raise ValueError(
                f"{calib.name} image {image.shape} cannot be cropped at "
                f"({x0}, {y0}) to {calib.width}x{calib.height}"
            )
        return cropped

    @staticmethod
    def _resize(image: np.ndarray, height: int, width: int) -> np.ndarray:
        if image.shape[0] == height and image.shape[1] == width:
            return np.ascontiguousarray(image)
        # Same nearest-neighbor index sampling as the BC dataset loader.
        yy = np.linspace(0, image.shape[0] - 1, height).astype(np.int64)
        xx = np.linspace(0, image.shape[1] - 1, width).astype(np.int64)
        return np.ascontiguousarray(image[yy][:, xx])

    def _extract_vec(
        self,
        policy: dict[str, Any],
        keys: tuple[str, ...],
        default: int,
        *,
        required: bool = True,
    ) -> np.ndarray | None:
        for key in keys:
            if key in policy:
                arr = np.asarray(self._to_numpy(policy[key]), dtype=np.float32).reshape(-1)
                if arr.size >= default:
                    return arr[:default]
                out = np.zeros(default, dtype=np.float32)
                out[: arr.size] = arr
                return out
        if not required:
            return None
        return np.zeros(default, dtype=np.float32)

    def _extract_ee(self, policy: dict[str, Any]) -> np.ndarray:
        if "ee_frame_state" in policy:
            arr = np.asarray(self._to_numpy(policy["ee_frame_state"]), dtype=np.float32).reshape(-1)
            if arr.size >= 3:
                return arr[:3]
        return np.zeros(3, dtype=np.float32)

    def _to_isaac_action(self, action: np.ndarray) -> Any:
        import torch

        arr = motor_to_radians(np.asarray(action, dtype=np.float32)).reshape(1, -1)
        device = getattr(self._unwrapped, "device", self.device)
        try:
            return torch.as_tensor(arr, device=device)
        except Exception:
            return arr

    def get_privileged_state(self) -> PickPlaceCubePrivilegedState:
        """PickPlaceMulti-Cube scene state for reward code. Not a policy observation."""
        scene = getattr(self._unwrapped, "scene", None)
        if scene is None:
            raise RuntimeError("PickPlaceMulti-Cube scene is not available")
        keys = set(scene.keys()) if hasattr(scene, "keys") else set()
        required = (TARGET_NAME, ZONE_NAME, ROBOT_NAME, "ee_frame", *DISTRACTOR_NAMES)
        missing = [name for name in required if name not in keys]
        if missing:
            raise KeyError(f"Privileged entities {missing} not in scene. Keys: {sorted(keys)}")
        origin = np.asarray(self._to_numpy(scene.env_origins[0, :3]), dtype=np.float32).reshape(3)
        cube_pos = self._root_pos_env(scene[TARGET_NAME], origin)
        zone_pos = self._root_pos_env(scene[ZONE_NAME], origin)
        distractor_positions = np.stack(
            [self._root_pos_env(scene[name], origin) for name in DISTRACTOR_NAMES],
            axis=0,
        ).astype(np.float32)
        robot = scene[ROBOT_NAME]
        body_names = [str(name) for name in list(robot.data.body_names)]
        base_index = body_names.index(ROBOT_BASE_NAME)
        base = np.asarray(self._to_numpy(robot.data.body_pos_w[0, base_index, :3]), dtype=np.float32).reshape(3)
        robot_base_pos = base - origin
        jaw = np.asarray(self._to_numpy(scene["ee_frame"].data.target_pos_w[0, 1, :3]), dtype=np.float32)
        ee_jaw_pos = jaw - origin
        joint_names = [str(name) for name in list(robot.data.joint_names)]
        gripper_joint_rad = float(self._to_numpy(robot.data.joint_pos[0, joint_names.index("gripper")]))
        state = PickPlaceCubePrivilegedState(
            cube_pos=cube_pos,
            zone_pos=zone_pos,
            robot_base_pos=robot_base_pos,
            ee_jaw_pos=ee_jaw_pos,
            gripper_joint_rad=gripper_joint_rad,
            distractor_positions=distractor_positions,
            layout_id=self._read_layout_id(),
        )
        state.validate(self.privileged_spec)
        return state

    def _root_pos_env(self, asset: Any, origin: np.ndarray) -> np.ndarray:
        pos = np.asarray(self._to_numpy(asset.data.root_pos_w[0, :3]), dtype=np.float32).reshape(3)
        return pos - origin

    def _read_layout_id(self) -> int:
        ppm = getattr(self._unwrapped, "ppm", None)
        if ppm is not None and hasattr(ppm, "layout_id"):
            arr = self._to_numpy(ppm.layout_id).reshape(-1)
            if arr.size > 0:
                return int(arr[0])
        return -1

    def _read_term_bool(self, term_name: str) -> bool:
        manager = getattr(self._unwrapped, "termination_manager", None)
        if manager is None or not hasattr(manager, "get_term"):
            return False
        try:
            return bool(self._first_bool(manager.get_term(term_name)))
        except KeyError:
            return False

    def _infer_reason(
        self,
        success: bool,
        dropped: bool,
        terminated: bool,
        truncated: bool,
        info_raw: dict,
    ) -> str:
        if success:
            return "success"
        if dropped:
            return "dropped"
        if truncated:
            return "timeout"
        if terminated:
            return str(info_raw.get("termination_reason", "failed"))
        return ""

    def _public_info(self, success: bool, reason: str, reward: float) -> dict[str, Any]:
        return {
            "success": bool(success),
            "termination_reason": reason,
            "episode_id": self._episode_id,
            "step_id": self._step_count,
            "layout_id": self._read_layout_id(),
            "env_name": self.name,
            "reward_total": float(reward),
        }

    @staticmethod
    def _to_numpy(value: Any) -> np.ndarray:
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value)

    @staticmethod
    def _first_bool(value: Any) -> bool:
        arr = PickPlaceCubeEnvAdapter._to_numpy(value).reshape(-1)
        if arr.size == 0:
            return bool(value)
        return bool(arr[0])

    @staticmethod
    def _first_float(value: Any) -> float:
        arr = PickPlaceCubeEnvAdapter._to_numpy(value).reshape(-1)
        if arr.size == 0:
            return float(value)
        return float(arr[0])
