"""PickPlaceMulti-Cube privileged scene state.

Produced by :meth:`PickPlaceCubeEnvAdapter.get_privileged_state` for reward code.
These fields are not part of the policy observation. The public step reward
is 1 only when ``LeIsaac-SO101-PickPlaceMulti-Cube-v0`` triggers ``success_easy``
(all target corners inside the 10 x 10 cm red zone, one face on the table,
gripper released > 0.55 rad, gripper >= 3 cm above target top, held for 10 steps),
otherwise 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TARGET_NAME = "yellow_cube"
DISTRACTOR_NAMES: tuple[str, ...] = ("blue_step", "green_bridge", "black_diag")
ZONE_NAME = "zone"
ROBOT_NAME = "robot"
ROBOT_BASE_NAME = "base"
ZONE_SIZE_M = 0.10


@dataclass(frozen=True)
class PickPlaceCubePrivilegedStateSpec:
    """Layout of :meth:`PickPlaceCubeEnvAdapter.get_privileged_state`."""

    target_name: str = TARGET_NAME
    distractor_names: tuple[str, ...] = DISTRACTOR_NAMES
    zone_name: str = ZONE_NAME
    robot_name: str = ROBOT_NAME
    robot_base_name: str = ROBOT_BASE_NAME
    position_dim: int = 3
    num_distractors: int = len(DISTRACTOR_NAMES)
    position_frame: str = "env"
    position_units: str = "m"
    gripper_unit: str = "rad"
    ee_frame: str = "jaw"
    zone_size_m: float = ZONE_SIZE_M
    fields: tuple[str, ...] = (
        "cube_pos",
        "zone_pos",
        "robot_base_pos",
        "ee_jaw_pos",
        "gripper_joint_rad",
        "distractor_positions",
        "layout_id",
    )
    notes: str = (
        "PickPlaceMulti-Cube only. Env-frame meters: world position minus env_origins. "
        "cube_pos is yellow_cube; zone_pos is the 10x10 cm red target zone center; "
        "distractor_positions has shape (3, 3) for (blue_step, green_bridge, black_diag). "
        "ee_jaw_pos is ee_frame target index 1. "
        "gripper_joint_rad is the simulator joint, not the policy's 0-100 motor unit. "
        "The public step reward does not use these fields. Do not copy them into Observation."
    )

    def to_dict(self) -> dict:
        return {
            "target_name": self.target_name,
            "distractor_names": list(self.distractor_names),
            "zone_name": self.zone_name,
            "robot_name": self.robot_name,
            "robot_base_name": self.robot_base_name,
            "position_dim": self.position_dim,
            "num_distractors": self.num_distractors,
            "position_frame": self.position_frame,
            "position_units": self.position_units,
            "gripper_unit": self.gripper_unit,
            "ee_frame": self.ee_frame,
            "zone_size_m": self.zone_size_m,
            "fields": list(self.fields),
            "notes": self.notes,
        }


@dataclass
class PickPlaceCubePrivilegedState:
    """Target cube, zone, distractors, base, and jaw state for RL reward shaping.

    Not a policy observation.
    """

    cube_pos: np.ndarray
    zone_pos: np.ndarray
    robot_base_pos: np.ndarray
    ee_jaw_pos: np.ndarray
    gripper_joint_rad: float
    distractor_positions: np.ndarray
    layout_id: int

    def validate(self, spec: PickPlaceCubePrivilegedStateSpec | None = None) -> None:
        spec = PickPlaceCubePrivilegedStateSpec() if spec is None else spec
        cube = np.asarray(self.cube_pos, dtype=np.float32)
        zone = np.asarray(self.zone_pos, dtype=np.float32)
        base = np.asarray(self.robot_base_pos, dtype=np.float32)
        jaw = np.asarray(self.ee_jaw_pos, dtype=np.float32)
        distractors = np.asarray(self.distractor_positions, dtype=np.float32)
        dim = (spec.position_dim,)
        d_shape = (spec.num_distractors, spec.position_dim)
        if cube.shape != dim:
            raise ValueError(f"cube_pos shape {cube.shape} != {dim}")
        if zone.shape != dim:
            raise ValueError(f"zone_pos shape {zone.shape} != {dim}")
        if base.shape != dim:
            raise ValueError(f"robot_base_pos shape {base.shape} != {dim}")
        if jaw.shape != dim:
            raise ValueError(f"ee_jaw_pos shape {jaw.shape} != {dim}")
        if distractors.shape != d_shape:
            raise ValueError(f"distractor_positions shape {distractors.shape} != {d_shape}")
        for name, arr in (
            ("cube_pos", cube),
            ("zone_pos", zone),
            ("robot_base_pos", base),
            ("ee_jaw_pos", jaw),
            ("distractor_positions", distractors),
        ):
            if not np.isfinite(arr).all():
                raise ValueError(f"privileged {name} contains non-finite values")
        if not np.isfinite(self.gripper_joint_rad):
            raise ValueError("gripper_joint_rad is non-finite")
        self.cube_pos = cube
        self.zone_pos = zone
        self.robot_base_pos = base
        self.ee_jaw_pos = jaw
        self.distractor_positions = distractors
        self.gripper_joint_rad = float(self.gripper_joint_rad)
        self.layout_id = int(self.layout_id)
