from typing import Any, Dict, List

import numpy as np

from rlgym.api import RewardFunction

from rlgym.lunar_lander.api.common_values import (
    SCALE,
    VIEWPORT_H,
    VIEWPORT_W,
    TICKS_PER_SECOND,
)
from rlgym.lunar_lander.api.state import LunarLanderState


class SpeedToLandingPadPunishment(RewardFunction[str, LunarLanderState, float]):
    """
    Computes the per-step reward using potential-based shaping.

    Corresponds to RewardFunction in the RLGym API.
    """

    def reset(
        self,
        agents: List[str],
        initial_state: LunarLanderState,
        shared_info: Dict[str, Any],
    ) -> None:
        pass

    def get_rewards(
        self,
        agents: List[str],
        state: LunarLanderState,
        is_terminated: Dict[str, bool],
        is_truncated: Dict[str, bool],
        shared_info: Dict[str, Any],
    ) -> Dict[str, float]:

        vel = state.lander.linearVelocity

        vel_x = vel.x * (VIEWPORT_W / SCALE / 2) / TICKS_PER_SECOND
        vel_y = vel.y * (VIEWPORT_H / SCALE / 2) / TICKS_PER_SECOND

        return {
            agent: -float(np.linalg.norm(np.asarray([vel_x, vel_y])))
            for agent in agents
        }
