"""Count physical environment interactions, including reset-hook execution."""
import gymnasium as gym


class InteractionCounter(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.physical_env_steps = 0

    def step(self, action):
        result = self.env.step(action)
        self.physical_env_steps += 1
        return result

    def get_physical_env_steps(self):
        return self.physical_env_steps


def physical_steps(env):
    try:
        return int(env.get_wrapper_attr("get_physical_env_steps")())
    except AttributeError:
        return None
