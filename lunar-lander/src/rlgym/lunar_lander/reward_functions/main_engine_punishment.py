from typing import Any, Dict, List

from rlgym.api import RewardFunction

from rlgym.lunar_lander.api.state import LunarLanderState


class MainEnginePunishment(RewardFunction[str, LunarLanderState, float]):
    """
    Computes the per-step reward using potential-based shaping.

    Corresponds to RewardFunction in the RLGym API.
    """

    def __init__(self, punishment: float = -0.3) -> None:
        self.punishment = punishment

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
        _m_power = shared_info.get("m_power", 0)
        return {agent: self.punishment * _m_power for agent in agents}
