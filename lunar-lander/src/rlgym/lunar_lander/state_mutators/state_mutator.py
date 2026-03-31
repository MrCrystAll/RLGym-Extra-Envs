from typing import Any, Dict
import numpy as np

from rlgym.api import StateMutator

from rlgym.lunar_lander.api.state import LunarLanderState


class InitialBumpMutator(StateMutator[LunarLanderState]):
    def __init__(self, seed: int = 123, bump_force: float = 1000) -> None:
        self.rng = np.random.RandomState(seed)
        self.bump_force = bump_force

    def apply(self, state: LunarLanderState, shared_info: Dict[str, Any]) -> None:
        state.lander.ApplyForceToCenter(
            (
                self.rng.uniform(-self.bump_force, self.bump_force),
                self.rng.uniform(-self.bump_force, self.bump_force),
            ),
            True,
        )


class WindMutator(StateMutator[LunarLanderState]):
    def __init__(self, wind_speed: float = 15) -> None:
        self.wind_speed = wind_speed

    def apply(self, state: LunarLanderState, shared_info: Dict[str, Any]) -> None:
        state.config.wind_power = self.wind_speed


class TurbulenceMutator(StateMutator[LunarLanderState]):
    def __init__(self, perturbation: float = 1.5) -> None:
        self.perturbation = perturbation

    def apply(self, state: LunarLanderState, shared_info: Dict[str, Any]) -> None:
        state.config.turbulence_power = self.perturbation


class GravityMutator(StateMutator[LunarLanderState]):
    def __init__(self, gravity: float = -10.0) -> None:
        self.gravity = gravity

    def apply(self, state: LunarLanderState, shared_info: Dict[str, Any]) -> None:
        state.config.gravity = self.gravity
