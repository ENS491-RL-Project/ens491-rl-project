from types import SimpleNamespace

from src.skills.node import NEVER, Predicate, SkillNode
from src.task_detection.routing import TaskRouter
from src.training.node_trainer import execution_env_factory
from src.types import NodeStatus
import pytest


def test_unknown_predictions_end_at_external_limit_without_a_root():
    class Unknown:
        num_tasks = 1

        def __call__(self, observations):
            return SimpleNamespace(task_id=-1, confidence=0.2)

    node = SkillNode("unselected", goal=NEVER)
    node.status = NodeStatus.FROZEN
    node.policy = object()
    router = TaskRouter(Unknown(), {0: node}, 10)
    env = execution_env_factory("MiniGrid-Unlock-v0")()
    env.unwrapped.max_steps = 8
    try:
        result = router.run_episode(env, 1, task_goal=NEVER)
        assert result["steps"] == 8
        assert result["selected_root"] is None
        assert result["recognition_steps"] is None
        assert result["task_success"] is False
        assert result["trace"] == []
    finally:
        env.close()


def test_shared_observer_finishes_before_root_selection_even_at_env_end():
    class Confident:
        num_tasks = 1

        def __call__(self, observations):
            return SimpleNamespace(task_id=0, confidence=1.0)

    class Action:
        def act(self, obs, deterministic=True):
            return 0

    node = SkillNode("observer", goal=Predicate("step>=3", lambda s: s.step_count >= 3), timeout=5)
    node.status = NodeStatus.FROZEN
    node.policy = Action()
    router = TaskRouter(Confident(), {0: node}, 20, recognition_root=node)
    env = execution_env_factory("MiniGrid-Unlock-v0")()
    env.unwrapped.max_steps = 3
    try:
        result = router.run_episode(env, 42, task_goal=node.goal)
        assert result["recognition_steps"] == 3
        assert result["task_reached_before_selection"] is True
        assert result["task_success"] is True
        assert result["steps"] == 3
    finally:
        env.close()


def test_loaded_checkpoint_restores_observer_and_confirmation_settings(tmp_path):
    import torch
    from src.task_detection.gru_identifier import GRUTaskIdentifier
    from src.task_detection.routing import load_router

    model = GRUTaskIdentifier(num_tasks=1)
    checkpoint = tmp_path / "upper_task.pt"
    torch.save(dict(model_state_dict=model.state_dict(), task_names=["unlock"],
                    obs_dim=147, hidden_size=64, num_tasks=1, seq_len=20,
                    routing=dict(observation_policy="common_unlock", min_observations=2,
                                 confirmation_steps=3)), checkpoint)
    node = SkillNode("root")
    node.status = NodeStatus.FROZEN
    node.policy = object()
    router = load_router(checkpoint, lambda name: node)
    assert router.recognition_root is node
    assert router.min_observations == 2
    assert router.confirmation_steps == 3


@pytest.mark.parametrize("predictions,minimum,confirmations,expected_step", [
    ([0] * 10, 3, 3, 4),
    ([0, 0, -1, 0, 0, 0], 1, 3, 5),
    ([0, 1, 0, 1, 1, 1], 1, 3, 5),
])
def test_router_waits_for_observations_and_consistent_predictions(predictions, minimum, confirmations, expected_step):
    class Predictions:
        num_tasks = 2

        def __call__(self, observations):
            return SimpleNamespace(task_id=predictions.pop(0), confidence=0.9)

    class Action:
        def act(self, obs, deterministic=True):
            return 0

    roots = {}
    for i in range(2):
        node = SkillNode(str(i), goal=NEVER, timeout=1)
        node.status = NodeStatus.FROZEN
        node.policy = Action()
        roots[i] = node
    router = TaskRouter(Predictions(), roots, 3, min_observations=minimum,
                        confirmation_steps=confirmations)
    env = execution_env_factory("MiniGrid-Unlock-v0")()
    try:
        result = router.run_episode(env, 42)
        assert result["recognition_steps"] == expected_step
        assert result["selected_root"] is not None
    finally:
        env.close()
