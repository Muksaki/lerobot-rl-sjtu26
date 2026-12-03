"""PickPlaceMulti-Cube reward used by PPO.

Replace the body of :func:`shape_reward`. The value it returns is what PPO
learns. ``PickPlaceCubeEnvAdapter.step`` keeps returning sparse 0 or 1, and
evaluation still reads ``info["success"]``.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from starter.envs.pick_place_cube_privileged import PickPlaceCubePrivilegedState


def shape_reward(
    *,
    privileged: PickPlaceCubePrivilegedState,
    public_reward: float,
    action: np.ndarray,
    terminated: bool,
    truncated: bool,
    info: Mapping[str, Any],
) -> float:
    """Student reward for one PickPlaceMulti-Cube transition.

    ``privileged`` is the post-step scene from ``env.get_privileged_state()``:

    - ``cube_pos``: target yellow cube position in env-frame meters, shape ``(3,)``
    - ``zone_pos``: target 10 x 10 cm red zone center in env-frame meters, shape ``(3,)``
    - ``robot_base_pos``, ``ee_jaw_pos``: env-frame meters, shape ``(3,)``
    - ``gripper_joint_rad``: simulator gripper joint, radians (released > 0.55 rad)
    - ``distractor_positions``: positions of ``(blue_step, green_bridge, black_diag)``, shape ``(3, 3)``
    - ``layout_id``: current layout index in ``cube_layouts_60.json`` (0-49 train, 50-59 eval)

    ``public_reward`` is 1.0 only on ``success_easy`` termination, otherwise 0.0.
    ``action`` is the 6-D motor-unit command sent to ``step``.
    """
    del privileged, action, terminated, truncated, info
    if not np.isfinite(public_reward):
        raise ValueError("public_reward is non-finite")
    return float(public_reward)
