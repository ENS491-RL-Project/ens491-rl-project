import pytest
from minigrid.core.constants import COLOR_NAMES

from scripts.eval_gru_variations import TASK_ENVS, add_ball, recolour_key_and_door
from src.training.node_trainer import execution_env_factory


def layout(env):
    u = env.unwrapped
    return (tuple(u.agent_pos), u.agent_dir,
            [(o.type, (i % u.width, i // u.width))
             for i, o in enumerate(u.grid.grid) if o is not None])


@pytest.mark.parametrize("name", TASK_ENVS)
def test_recolouring_preserves_layout_and_key_door_match(name):
    original = execution_env_factory(TASK_ENVS[name])()
    changed = execution_env_factory(TASK_ENVS[name])()
    try:
        original.reset(seed=100000)
        before = layout(original)
        for colour in COLOR_NAMES:
            changed.reset(seed=100000)
            recolour_key_and_door(colour)(changed)
            assert layout(changed) == before
            objects = [o for o in changed.unwrapped.grid.grid if o is not None and o.type in ("key", "door")]
            assert len(objects) == 2 and all(o.color == colour for o in objects)
    finally:
        original.close()
        changed.close()


@pytest.mark.parametrize("name", TASK_ENVS)
@pytest.mark.parametrize("placement", ("near", "far"))
def test_ball_hook_keeps_agent_and_original_objects(name, placement):
    env = execution_env_factory(TASK_ENVS[name])()
    try:
        env.reset(seed=101000)
        before = layout(env)
        add_ball(placement)(env)
        after = layout(env)
        assert after[:2] == before[:2]
        assert [o for o in after[2] if o[0] != "ball"] == before[2]
        balls = [o for o in env.unwrapped.grid.grid if o is not None and o.type == "ball"]
        assert len(balls) == 1
        assert env.unwrapped.grid.get(*env.unwrapped.agent_pos) is None
    finally:
        env.close()
