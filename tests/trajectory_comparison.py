import random

import numpy as np
from rlgym.api import RLGym
from gymnasium import Env, make

from rlgym.cartpole.env import CartPole
from rlgym.lunar_lander.env import LunarLander


def compare_envs(gym_env: Env, rlgym_env: RLGym):
    gym_env.reset()
    rlgym_env.reset()

    _gym_obs = []
    _gym_rewards = []

    terminated = truncated = False
    while not terminated and not truncated:
        action = 0

        obs, reward, terminated, truncated, _ = gym_env.step(action)
        _gym_obs.append(obs)
        _gym_rewards.append(reward)

    gym_env.close()
    _rlgym_obs = []
    _rlgym_rewards = []

    truncated = {agent: False for agent in rlgym_env.agents}
    terminated = {agent: False for agent in rlgym_env.agents}
    while not any(truncated.values()) and not any(terminated.values()):
        action = {agent: 0 for agent in rlgym_env.agents}

        obs, reward, terminated, truncated = rlgym_env.step(action)
        _rlgym_obs.append(obs)
        _rlgym_rewards.append(reward)

    for _g_obs, _rg_obs in zip(_gym_obs, _rlgym_obs):
        _rg_value = _rg_obs[list(_rg_obs.keys())[0]]

    for _g_rew, _rg_rew in zip(_gym_rewards, _rlgym_rewards):
        _rg_value = _rg_rew[list(_rg_rew.keys())[0]]

        print(_g_rew, _rg_value)
        print(_g_rew - _rg_value)


if __name__ == "__main__":
    random.seed(123)

    gym_env = make("LunarLander-v3")
    rlgym_env = LunarLander(gymnasium_step=True)

    compare_envs(gym_env, rlgym_env)
