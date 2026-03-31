import time

from rlgym.lunar_lander.api.common_values import AGENT_NAME
from rlgym.lunar_lander.env import LunarLander
from rlgym_debugger.api.base.interception_wrapper import InterceptionWrapper
from rlgym_debugger.api.human_player.human_player import HumanPlayer

from rlgym.lunar_lander.api.common_values import AGENT_NAME
from rlgym.lunar_lander.human_player.keyboard_mapper import KeyboardMapper


if __name__ == "__main__":
    env = InterceptionWrapper(
        LunarLander(continuous=True),
        (HumanPlayer(KeyboardMapper(), lambda agents: AGENT_NAME),),
    )

    running = True

    print("Running env")
    while running:
        try:
            obs = env.reset()

            truncated = {agent: False for agent in env.agents}
            terminated = {agent: False for agent in env.agents}

            while not truncated[AGENT_NAME] and not terminated[AGENT_NAME]:
                env.render()
                time.sleep(1 / 24)

                # agent_actions = act_parser.sample(env.agents)
                agent_actions = {AGENT_NAME: 0}

                obs, reward, terminated, truncated = env.step(agent_actions)
                print(reward)

        except KeyboardInterrupt:
            print("Stopping")
            running = False
            break

    env.close()
